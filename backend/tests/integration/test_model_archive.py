"""Archiving models: hidden, idle and refused everywhere, with nothing lost."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from driftwise.db.base import utcnow
from driftwise.db.models import Event, MLModel
from driftwise.errors import ConflictError
from driftwise.services import jobs
from driftwise.services import models as model_service
from driftwise.worker import scheduler
from driftwise.worker.runner import Worker
from tests.conftest import create_trained_model

API = "/api/v1"
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture
def model(client: Any, auth: Any, run_jobs: Any, model_name: str) -> str:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    return model_name


def names(client: Any, auth: Any, query: str = "") -> list[str]:
    return [m["name"] for m in client.get(f"{API}/models{query}", headers=auth.viewer).json()]


def test_archive_hides_the_model_and_restore_brings_it_back(
    client: Any, auth: Any, session: Any, model: str
) -> None:
    url = f"{API}/models/{model}"
    before = client.get(url, headers=auth.viewer).json()
    kpi = client.get(f"{API}/overview", headers=auth.viewer).json()["kpis"]["models"]
    assert before["archived_at"] is None

    archived = client.post(f"{url}/archive", headers=auth.editor)
    assert archived.status_code == 200, archived.text
    stamp = archived.json()["archived_at"]
    assert stamp
    assert model not in names(client, auth)
    assert model in names(client, auth, "?archived=true")
    overview = client.get(f"{API}/overview", headers=auth.viewer).json()
    assert overview["kpis"]["models"] == kpi - 1
    assert model not in [m["name"] for m in overview["models"]]
    fleet = client.get(f"{API}/monitoring/summary", headers=auth.viewer).json()
    assert model not in [m["model_name"] for m in fleet]

    # History stays readable, and a second request changes nothing.
    assert client.get(url, headers=auth.viewer).json()["n_versions"] == 1
    assert client.get(f"{url}/versions", headers=auth.viewer).status_code == 200
    assert client.get(f"{API}/runs?model={model}", headers=auth.viewer).status_code == 200
    again = client.post(f"{url}/archive", headers=auth.editor).json()
    assert again["archived_at"] == stamp

    restored = client.post(f"{url}/restore", headers=auth.editor).json()
    assert restored["archived_at"] is None
    assert restored["champion"] == before["champion"]
    assert restored["policy"] == before["policy"]
    assert model in names(client, auth)
    assert model not in names(client, auth, "?archived=true")
    predicted = client.post(f"{url}/predict", json={"instances": [SETOSA]}, headers=auth.editor)
    assert predicted.status_code == 200
    types = [
        t
        for (t,) in session.query(Event.type)
        .filter(Event.model_name == model, Event.type.in_(["model.archived", "model.restored"]))
        .order_by(Event.id)
    ]
    assert types == ["model.archived", "model.restored"]


def test_an_archived_model_refuses_work(client: Any, auth: Any, model: str) -> None:
    url = f"{API}/models/{model}"
    client.post(f"{url}/archive", headers=auth.editor)
    for path, body in (
        (f"{url}/predict", {"instances": [SETOSA]}),
        (f"{url}/versions/1/promote", {}),
        (f"{url}/rollback", {"version": 1}),
        (f"{url}/drift/check", {}),
        (f"{API}/jobs", {"type": "train", "model_name": model, "params": {}}),
        (f"{API}/jobs", {"type": "simulate_traffic", "model_name": model, "params": {}}),
    ):
        response = client.post(path, json=body, headers=auth.editor)
        assert response.status_code == 409, (path, response.text)
        assert response.json()["error"]["code"] == "model_archived", path
    # The name stays taken.
    taken = client.post(
        f"{API}/models",
        json={"name": model, "display_name": "x", "dataset": "iris"},
        headers=auth.editor,
    )
    assert taken.status_code == 409


def test_a_model_with_unfinished_jobs_cannot_be_archived(
    client: Any, auth: Any, session: Any, model: str
) -> None:
    job = jobs.enqueue(session, "drift_check", model_name=model)
    response = client.post(f"{API}/models/{model}/archive", headers=auth.editor)
    assert response.status_code == 409
    error = response.json()["error"]
    assert (error["code"], error["details"]["job_id"]) == ("model_busy", job.id)
    jobs.cancel(session, job.id)
    assert client.post(f"{API}/models/{model}/archive", headers=auth.editor).status_code == 200


def test_the_scheduler_skips_archived_models(ctx: Any, session: Any, model: str) -> None:
    later = utcnow() + timedelta(days=2)
    row = model_service.get_model(session, model)
    model_service.set_archived(ctx, session, row, True, actor="t")
    created = scheduler.tick(session, now=later)
    assert model not in [jobs.get_job(session, i).model_name for i in created]
    for i in created:
        jobs.cancel(session, i)
    model_service.set_archived(ctx, session, row, False, actor="t")
    created = scheduler.tick(session, now=later)
    assert model in [jobs.get_job(session, i).model_name for i in created]
    for i in created:
        jobs.cancel(session, i)


def test_a_job_that_slipped_in_fails_instead_of_running(ctx: Any, session: Any, model: str) -> None:
    row = model_service.get_model(session, model)
    model_service.set_archived(ctx, session, row, True, actor="t")
    job = jobs.enqueue(session, "train", model_name=model)
    Worker(ctx, worker_id="w-archive", run_scheduler=False).run_once()
    session.expire_all()
    done = jobs.get_job(session, job.id)
    assert done.status == "failed"
    assert "is archived" in done.error


def test_promotion_checks_the_model_itself(ctx: Any, session: Any) -> None:
    """The CLI calls the service directly, without the API's check."""
    row = MLModel(name="x", display_name="X", dataset="iris", schema={}, archived_at=utcnow())
    with pytest.raises(ConflictError, match="archived"):
        model_service.promote(ctx, session, row, 1, actor="t")
