"""The promotion gate inside a real training job: cancellation and an unscorable champion."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import select

from driftwise.db.models import Job
from driftwise.services import jobs
from driftwise.services import models as model_service
from tests.conftest import create_trained_model

API = "/api/v1"


def _cancel_running_job(ctx: Any) -> None:
    with ctx.db.session() as s:
        jobs.cancel(s, s.scalars(select(Job.id).where(Job.status == "running")).one())


def _train(client: Any, auth: Any, run_jobs: Any, model_name: str) -> dict[str, Any]:
    job = client.post(
        f"{API}/jobs", json={"type": "train", "model_name": model_name}, headers=auth.editor
    ).json()
    run_jobs()
    return client.get(f"{API}/jobs/{job['id']}", headers=auth.viewer).json()


def _champion(client: Any, auth: Any, model_name: str) -> Any:
    return client.get(f"{API}/models/{model_name}", headers=auth.viewer).json()["champion"]


@pytest.fixture
def untrained(client: Any, auth: Any, model_name: str) -> str:
    body = {"name": model_name, "display_name": "M", "dataset": "iris", "train_now": False}
    assert client.post(f"{API}/models", json=body, headers=auth.editor).status_code == 201
    return model_name


def test_cancel_before_the_decision_is_applied_leaves_production_alone(
    client: Any,
    auth: Any,
    run_jobs: Any,
    ctx: Any,
    untrained: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from driftwise.core import promotion

    decide = promotion.decide

    def cancelled_meanwhile(*args: Any, **kwargs: Any) -> Any:
        _cancel_running_job(ctx)
        return decide(*args, **kwargs)

    monkeypatch.setattr(promotion, "decide", cancelled_meanwhile)
    job = _train(client, auth, run_jobs, untrained)
    assert job["status"] == "cancelled"
    assert _champion(client, auth, untrained) is None


def test_cancel_after_the_promotion_does_not_hide_it(
    client: Any,
    auth: Any,
    run_jobs: Any,
    ctx: Any,
    untrained: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production changed, so the job must report it instead of claiming it was cancelled."""
    promote = model_service.promote

    def cancelled_too_late(*args: Any, **kwargs: Any) -> Any:
        result = promote(*args, **kwargs)
        _cancel_running_job(ctx)
        return result

    monkeypatch.setattr(model_service, "promote", cancelled_too_late)
    job = _train(client, auth, run_jobs, untrained)
    assert _champion(client, auth, untrained)["version"] == 1
    assert job["status"] == "succeeded"
    assert job["result"]["promoted"] is True


def test_champion_that_cannot_be_scored_is_not_replaced(
    client: Any,
    auth: Any,
    run_jobs: Any,
    ctx: Any,
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A champion registered outside Driftwise: not loadable and without logged metrics."""
    create_trained_model(client, auth.editor, run_jobs, model_name)
    get_alias = ctx.registry.get_alias

    def without_metrics(name: str, alias: str) -> Any:
        info = get_alias(name, alias)
        return None if info is None else replace(info, metrics={})

    def refuse(*_: Any) -> Any:
        raise RuntimeError("not a skops model")

    monkeypatch.setattr(ctx.registry, "get_alias", without_metrics)
    monkeypatch.setattr(ctx.registry, "load_model", refuse)
    result = _train(client, auth, run_jobs, model_name)["result"]
    assert result["version"] == 2
    assert result["decision"]["reason"] == "metric_missing"
    assert result["promoted"] is False
    assert _champion(client, auth, model_name)["version"] == 1
