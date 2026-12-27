"""Shadow tests: the API, background scoring beside a live champion, labels and the gate.

The serving path must not notice a shadow test: a candidate that is slow or broken changes
neither the champion's answers nor how long they take. Fake candidates stand in for the slow and
broken cases (``ctx.shadow._load_model`` is replaced).
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import select

from driftwise.config import Settings
from driftwise.core.datasets import load_builtin
from driftwise.db.base import utcnow
from driftwise.db.models import Event, ShadowPrediction, ShadowTest
from driftwise.services import shadow as shadow_service
from driftwise.services import training
from tests.conftest import app_database, create_trained_model, make_settings

API = "/api/v1"
IRIS, _ = load_builtin("iris")
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
CLASSES = ("setosa", "versicolor", "virginica")


@pytest.fixture
def settings(tmp_path: Path, mlflow_store: dict[str, str]) -> Iterator[Settings]:
    """One scorer thread and a short queue, so overload is easy to cause."""
    with app_database(tmp_path) as url:
        yield make_settings(
            tmp_path,
            mlflow_store,
            database_url=url,
            shadow_workers=1,
            shadow_queue_size=2,
            shadow_refresh_seconds=0.05,
        )


def rows(start: int, n: int, step: int = 1) -> list[dict[str, float]]:
    frame = IRIS.iloc[start : start + n * step : step]
    return [{k: float(v) for k, v in r.items()} for r in frame[FEATURES].to_dict("records")]


def labels(start: int, n: int, step: int = 1) -> list[str]:
    return [CLASSES[int(c)] for c in IRIS["species"].iloc[start : start + n * step : step]]


class FakeModel:
    """A candidate that always predicts one class, after ``delay`` seconds, or fails."""

    classes_ = np.arange(3)

    def __init__(self, cls: int = 0, delay: float = 0.0, fail: bool = False) -> None:
        self.cls, self.delay, self.fail = cls, delay, fail

    def predict_proba(self, x: Any) -> np.ndarray:
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("candidate exploded")
        proba = np.zeros((len(x), 3))
        proba[:, self.cls] = 1.0
        return proba


@pytest.fixture
def two_versions(client: Any, auth: Any, run_jobs: Any, model_name: str) -> str:
    """v1 is the champion; v2 is another version (auto-promote off, so never the champion)."""
    create_trained_model(client, auth.editor, run_jobs, model_name)
    client.put(
        f"{API}/models/{model_name}/policy", json={"auto_promote": False}, headers=auth.editor
    )
    res = client.post(
        f"{API}/jobs",
        json={
            "type": "train",
            "model_name": model_name,
            "params": {"algorithm": "logistic_regression"},
        },
        headers=auth.editor,
    )
    assert res.status_code == 201, res.text
    run_jobs()
    return model_name


def start(client: Any, auth: Any, name: str, **body: Any) -> Any:
    return client.post(
        f"{API}/models/{name}/shadow-tests", json={"version": 2, **body}, headers=auth.editor
    )


def predict(client: Any, auth: Any, name: str, instances: list[dict[str, float]]) -> Any:
    res = client.post(
        f"{API}/models/{name}/predict", json={"instances": instances}, headers=auth.editor
    )
    assert res.status_code == 200, res.text
    return res.json()


def get(client: Any, auth: Any, name: str, test_id: int) -> dict[str, Any]:
    res = client.get(f"{API}/models/{name}/shadow-tests/{test_id}", headers=auth.viewer)
    assert res.status_code == 200, res.text
    return res.json()


# ------------------------------------------------------------------------------ lifecycle
def test_start_score_compare_and_stop(client: Any, auth: Any, ctx: Any, two_versions: str) -> None:
    name = two_versions
    res = start(client, auth, name, sample_rate=1.0)
    assert res.status_code == 201, res.text
    test = res.json()
    assert (test["status"], test["version"], test["champion_version"]) == ("running", 2, 1)
    assert (test["origin"], test["started_by"]) == ("manual", "editor@driftwise.dev")
    assert test["stats"]["samples"] == 0
    assert test["verdict"]["reason"] == "too_few_samples"

    answers = [predict(client, auth, name, rows(i * 10, 5, step=3)) for i in range(4)]
    assert ctx.shadow.wait_idle(15)
    test = get(client, auth, name, test["id"])
    assert (test["requests_sampled"], test["rows_scored"]) == (4, 20)
    assert (test["dropped"], test["errors"]) == (0, 0)
    stats = test["stats"]
    assert stats["samples"] == 20
    assert 0 <= stats["agreement_rate"] <= 1
    assert stats["champion_latency"]["p95_ms"] is not None
    assert stats["shadow_latency"]["mean_ms"] > 0
    assert stats["labeled"] == 0
    assert stats["champion_accuracy"] is None

    # Each stored row points at the champion's logged prediction.
    listed = client.get(
        f"{API}/models/{name}/shadow-tests/{test['id']}/rows?limit=100", headers=auth.viewer
    ).json()
    served = {p["id"]: p["prediction"] for a in answers for p in a["predictions"]}
    assert listed["total"] == 20
    assert {r["prediction_id"] for r in listed["items"]} == set(served)
    for item in listed["items"]:
        assert item["champion_prediction"] == served[item["prediction_id"]]
        assert item["agrees"] == (item["shadow_prediction"] == item["champion_prediction"])
        assert (item["champion_version"], item["shadow_version"]) == (1, 2)
    disagreements = client.get(
        f"{API}/models/{name}/shadow-tests/{test['id']}/rows?disagreements=true",
        headers=auth.viewer,
    ).json()
    assert disagreements["total"] == 20 - stats["agreements"]

    res = client.post(f"{API}/models/{name}/shadow-tests/{test['id']}/stop", headers=auth.editor)
    assert res.status_code == 200, res.text
    stopped = res.json()
    assert (stopped["status"], stopped["finish_reason"]) == ("stopped", "manual")
    assert stopped["finished_by"] == "editor@driftwise.dev"
    assert stopped["result"]["stats"]["samples"] == 20
    assert stopped["result"]["verdict"]["reason"] in ("too_few_samples",)

    # Nothing is sampled once the test is over.
    predict(client, auth, name, rows(0, 3))
    assert ctx.shadow.wait_idle(15)
    assert get(client, auth, name, test["id"])["rows_scored"] == 20

    with ctx.db.session() as s:
        logged = [e.type for e in s.scalars(select(Event).where(Event.model_name == name))]
    assert logged.count("shadow.started") == 1
    assert logged.count("shadow.stopped") == 1


def test_refusals(client: Any, auth: Any, two_versions: str) -> None:
    name = two_versions

    def code(res: Any) -> tuple[int, str]:
        return res.status_code, res.json()["error"]["code"]

    assert code(start(client, auth, name, version=1)) == (409, "shadow_is_champion")
    assert code(start(client, auth, name, version=99)) == (404, "not_found")
    assert start(client, auth, name, sample_rate=0).status_code == 422
    assert start(client, auth, name, sample_rate=1.5).status_code == 422
    past = (utcnow() - timedelta(hours=1)).isoformat()
    assert code(start(client, auth, name, ends_at=past)) == (422, "invalid_shadow_test")
    naive = (utcnow() + timedelta(hours=1)).replace(tzinfo=None).isoformat()
    assert start(client, auth, name, ends_at=naive).status_code == 422
    assert start(client, auth, name, sample_rate=0.5).status_code == 201
    first = client.get(f"{API}/models/{name}/shadow-tests", headers=auth.viewer).json()
    assert first["total"] == 1
    assert code(start(client, auth, name)) == (409, "shadow_running")
    test_id = first["items"][0]["id"]
    client.post(f"{API}/models/{name}/shadow-tests/{test_id}/stop", headers=auth.editor)
    stop_again = client.post(
        f"{API}/models/{name}/shadow-tests/{test_id}/stop", headers=auth.editor
    )
    assert code(stop_again) == (409, "shadow_not_running")
    assert client.get(f"{API}/models/{name}/shadow-tests/999", headers=auth.viewer).status_code == (
        404
    )
    viewer = client.post(
        f"{API}/models/{name}/shadow-tests", json={"version": 2}, headers=auth.viewer
    )
    assert viewer.status_code == 403


def test_a_model_with_no_versions(client: Any, auth: Any, model_name: str) -> None:
    client.post(
        f"{API}/models",
        json={"name": model_name, "display_name": "X", "dataset": "iris", "train_now": False},
        headers=auth.editor,
    )
    res = start(client, auth, model_name)
    assert res.status_code == 404  # no version 2 in the registry either


def test_list_filters_by_version_and_status(client: Any, auth: Any, two_versions: str) -> None:
    name = two_versions
    tid = start(client, auth, name).json()["id"]
    url = f"{API}/models/{name}/shadow-tests"
    assert client.get(f"{url}?version=2", headers=auth.viewer).json()["total"] == 1
    assert client.get(f"{url}?version=1", headers=auth.viewer).json()["total"] == 0
    assert client.get(f"{url}?status=running", headers=auth.viewer).json()["total"] == 1
    client.post(f"{url}/{tid}/stop", headers=auth.editor)
    assert client.get(f"{url}?status=running", headers=auth.viewer).json()["total"] == 0
    assert client.get(f"{url}?status=stopped", headers=auth.viewer).json()["total"] == 1


# ------------------------------------------------------------------------------ never in the way
def _timed(
    client: Any, auth: Any, name: str, instances: list[dict[str, float]]
) -> tuple[float, Any]:
    started = time.perf_counter()
    body = predict(client, auth, name, instances)
    return time.perf_counter() - started, body


def _answers(body: Any) -> list[tuple[str, dict[str, float]]]:
    return [(p["prediction"], p["probabilities"]) for p in body["predictions"]]


def test_a_slow_candidate_never_slows_the_champion(
    client: Any, auth: Any, ctx: Any, two_versions: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = two_versions
    batch = rows(0, 6, step=25)
    _, warm = _timed(client, auth, name, batch)  # load the champion before measuring
    baseline = max(_timed(client, auth, name, batch)[0] for _ in range(3))

    monkeypatch.setattr(ctx.shadow, "_load_model", lambda *_: FakeModel(delay=1.0))
    test_id = start(client, auth, name, sample_rate=1.0).json()["id"]
    timings = []
    for _ in range(8):
        elapsed, body = _timed(client, auth, name, batch)
        timings.append(elapsed)
        assert _answers(body) == _answers(warm)  # the champion's answer, unchanged
        assert body["model_version"] == 1
    # Eight requests against a 1-second candidate would take 8 s if anything waited for it.
    assert max(timings) < baseline + 0.5, (baseline, timings)
    assert sum(timings) < 4.0, timings

    assert ctx.shadow.wait_idle(20)
    test = get(client, auth, name, test_id)
    # One scorer thread and two queue places: most sampled requests are dropped and counted.
    assert test["dropped"] >= 4
    assert test["requests_sampled"] + test["dropped"] == 8
    assert test["rows_scored"] == 6 * test["requests_sampled"]
    assert test["errors"] == 0
    assert test["stats"]["shadow_latency"]["mean_ms"] >= 1000 / 6 * 0.9


def test_a_broken_candidate_is_counted_not_felt(
    client: Any, auth: Any, ctx: Any, two_versions: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = two_versions
    batch = rows(10, 4, step=30)
    before = predict(client, auth, name, batch)
    monkeypatch.setattr(ctx.shadow, "_load_model", lambda *_: FakeModel(fail=True))
    test_id = start(client, auth, name, sample_rate=1.0).json()["id"]
    for _ in range(2):
        assert _answers(predict(client, auth, name, batch)) == _answers(before)
    assert ctx.shadow.wait_idle(15)
    test = get(client, auth, name, test_id)
    assert (test["errors"], test["rows_scored"], test["requests_sampled"]) == (2, 0, 0)
    assert test["last_error"] == "RuntimeError: candidate exploded"
    with ctx.db.session() as s:
        assert s.scalars(select(ShadowPrediction)).first() is None


def test_a_candidate_that_cannot_be_loaded_is_counted(
    client: Any, auth: Any, ctx: Any, two_versions: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(*_: Any) -> Any:
        raise OSError("artifact store unreachable")

    name = two_versions
    monkeypatch.setattr(ctx.shadow, "_load_model", missing)
    test_id = start(client, auth, name, sample_rate=1.0).json()["id"]
    predict(client, auth, name, rows(0, 2))
    assert ctx.shadow.wait_idle(15)
    assert get(client, auth, name, test_id)["errors"] == 1


# ------------------------------------------------------------------------------ sampling
def test_sample_rate_and_request_budget(
    client: Any, auth: Any, ctx: Any, two_versions: str
) -> None:
    name = two_versions
    ctx.shadow.rng = random.Random(7)
    draws = random.Random(7)
    expected = sum(draws.random() < 0.5 for _ in range(30))
    test_id = start(client, auth, name, sample_rate=0.5).json()["id"]
    for i in range(30):
        predict(client, auth, name, rows(i * 5, 1))
        ctx.shadow.wait_idle(15)  # keep the queue empty: nothing is dropped
    test = get(client, auth, name, test_id)
    assert 0 < expected < 30
    assert (test["requests_sampled"], test["dropped"]) == (expected, 0)
    client.post(f"{API}/models/{name}/shadow-tests/{test_id}/stop", headers=auth.editor)

    budget = start(client, auth, name, sample_rate=1.0, max_requests=3).json()["id"]
    for i in range(6):
        predict(client, auth, name, rows(i, 2))
        ctx.shadow.wait_idle(15)
    done = get(client, auth, name, budget)
    assert done["requests_sampled"] == 3
    assert (done["status"], done["finish_reason"]) == ("completed", "budget")
    with ctx.db.session() as s:
        completed = s.scalars(select(Event).where(Event.type == "shadow.completed")).all()
    assert [e.payload["test_id"] for e in completed] == [budget]


def test_switched_off_stops_sampling_and_closes_the_api(
    client: Any, auth: Any, ctx: Any, two_versions: str
) -> None:
    name = two_versions
    test_id = start(client, auth, name, sample_rate=1.0).json()["id"]
    res = client.patch(f"{API}/system/features/shadow", json={"enabled": False}, headers=auth.admin)
    assert res.status_code == 200
    predict(client, auth, name, rows(0, 3))
    assert ctx.shadow.wait_idle(15)
    for res in (
        client.get(f"{API}/models/{name}/shadow-tests", headers=auth.viewer),
        client.get(f"{API}/models/{name}/shadow-tests/{test_id}", headers=auth.viewer),
        start(client, auth, name),
    ):
        assert (res.status_code, res.json()["error"]["code"]) == (403, "feature_disabled")
    client.patch(f"{API}/system/features/shadow", json={"enabled": True}, headers=auth.admin)
    assert get(client, auth, name, test_id)["rows_scored"] == 0  # nothing was sampled while off
    predict(client, auth, name, rows(0, 3))
    assert ctx.shadow.wait_idle(15)
    assert get(client, auth, name, test_id)["rows_scored"] == 3


# ------------------------------------------------------------------------------ labels
def test_labels_feed_the_accuracy_of_both_versions(
    client: Any, auth: Any, ctx: Any, two_versions: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = two_versions
    # The candidate calls everything "setosa": right on setosa rows, wrong on the others.
    monkeypatch.setattr(ctx.shadow, "_load_model", lambda *_: FakeModel(cls=0))
    test_id = start(client, auth, name, sample_rate=1.0).json()["id"]
    batch, truth = rows(0, 30, step=5), labels(0, 30, step=5)
    served = predict(client, auth, name, batch)["predictions"]
    assert ctx.shadow.wait_idle(15)
    assert get(client, auth, name, test_id)["stats"]["labeled"] == 0

    labelled = 20
    res = client.post(
        f"{API}/models/{name}/feedback",
        json={
            "items": [
                {"prediction_id": p["id"], "label": y}
                for p, y in zip(served[:labelled], truth[:labelled], strict=True)
            ]
        },
        headers=auth.editor,
    )
    assert res.status_code == 200, res.text
    stats = get(client, auth, name, test_id)["stats"]
    champion_right = sum(
        p["prediction"] == y for p, y in zip(served[:labelled], truth[:labelled], strict=True)
    )
    shadow_right = sum(y == "setosa" for y in truth[:labelled])
    assert stats["labeled"] == labelled
    assert stats["champion_correct"] == champion_right
    assert stats["shadow_correct"] == shadow_right
    assert stats["champion_accuracy"] == pytest.approx(champion_right / labelled)
    assert stats["shadow_accuracy"] == pytest.approx(shadow_right / labelled)
    assert stats["accuracy_delta"] == pytest.approx((shadow_right - champion_right) / labelled)
    assert stats["agreements"] == sum(p["prediction"] == "setosa" for p in served)

    # The policy can now judge accuracy too.
    client.put(
        f"{API}/models/{name}/policy",
        json={"shadow_min_samples": 10, "shadow_min_agreement": 0, "shadow_min_labeled": 10},
        headers=auth.editor,
    )
    verdict = get(client, auth, name, test_id)["verdict"]
    assert verdict["reason"] == "accuracy_dropped"
    assert [c["name"] for c in verdict["checks"]] == ["samples", "labels", "accuracy_delta"]


# ------------------------------------------------------------------------------ the gate
def _beat_the_champion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every candidate beat the champion on the gate's numbers."""
    weak = {"accuracy": 0.1, "log_loss": 9.0, "roc_auc_ovr": 0.5}
    monkeypatch.setattr(training, "_champion_metrics", lambda *_: (weak, "holdout"))


def _train(client: Any, auth: Any, run_jobs: Any, name: str) -> dict[str, Any]:
    job = client.post(
        f"{API}/jobs", json={"type": "train", "model_name": name}, headers=auth.editor
    ).json()
    run_jobs()
    done = client.get(f"{API}/jobs/{job['id']}", headers=auth.editor).json()
    assert done["status"] == "succeeded", done["logs"]
    return done["result"]


def _versions(client: Any, auth: Any, name: str) -> dict[int, dict[str, Any]]:
    listed = client.get(f"{API}/models/{name}/versions", headers=auth.viewer).json()
    return {v["version"]: v for v in listed}


def _require_shadow(client: Any, auth: Any, name: str, **extra: Any) -> None:
    res = client.put(
        f"{API}/models/{name}/policy",
        json={
            "require_shadow": True,
            "shadow_min_samples": 10,
            "shadow_min_agreement": 0.8,
            **extra,
        },
        headers=auth.editor,
    )
    assert res.status_code == 200, res.text
    assert res.json()["require_shadow"] is True


def test_gate_holds_a_winner_back_then_promotes_it_after_its_shadow_test(
    client: Any,
    auth: Any,
    ctx: Any,
    run_jobs: Any,
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = create_trained_model(client, auth.editor, run_jobs, model_name)
    _require_shadow(client, auth, name)
    _beat_the_champion(monkeypatch)
    result = _train(client, auth, run_jobs, name)
    decision = result["decision"]
    assert (decision["reason"], decision["promote"], result["promoted"]) == (
        "shadow_not_passed",
        False,
        False,
    )
    assert "no shadow test of this version has run yet" in decision["message"]
    assert decision["shadow"]["required"] is True
    versions = _versions(client, auth, name)
    assert "challenger" in versions[2]["aliases"]
    assert versions[2]["status"] != "rejected"

    test = get(client, auth, name, result["shadow_test_id"])
    assert (test["origin"], test["auto_promote"], test["version"]) == ("gate", True, 2)
    assert test["sample_rate"] == shadow_service.GATE_SAMPLE_RATE
    assert test["ends_at"] is not None

    ctx.shadow.rng.random = lambda: 0.0  # sample every request
    for i in range(3):  # 15 rows: enough evidence for min_samples=10
        predict(client, auth, name, rows(i * 50, 5, step=2))
        ctx.shadow.wait_idle(15)
    test = get(client, auth, name, test["id"])
    assert (test["status"], test["finish_reason"]) == ("completed", "evidence")
    assert test["result"]["verdict"]["passed"] is True  # same algorithm and seed: same answers
    assert test["result"]["promoted"] is True
    detail = client.get(f"{API}/models/{name}", headers=auth.viewer).json()
    assert detail["champion"]["version"] == 2
    with ctx.db.session() as s:
        promoted = s.scalars(
            select(Event).where(Event.model_name == name, Event.type == "model.promoted")
        ).all()
    assert promoted[-1].payload["reason"].startswith("auto: passed the promotion gate and the")


def test_gate_rejects_a_candidate_whose_shadow_test_fails(
    client: Any,
    auth: Any,
    ctx: Any,
    run_jobs: Any,
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = create_trained_model(client, auth.editor, run_jobs, model_name)
    _require_shadow(client, auth, name)
    _beat_the_champion(monkeypatch)
    result = _train(client, auth, run_jobs, name)
    monkeypatch.setattr(ctx.shadow, "_load_model", lambda *_: FakeModel(cls=2))
    ctx.shadow.rng.random = lambda: 0.0
    for _ in range(2):  # setosa rows: the champion says setosa, the candidate virginica
        predict(client, auth, name, rows(0, 6))
        ctx.shadow.wait_idle(15)
    test = get(client, auth, name, result["shadow_test_id"])
    assert (test["status"], test["result"]["verdict"]["reason"]) == ("completed", "low_agreement")
    versions = _versions(client, auth, name)
    assert versions[2]["status"] == "rejected"
    assert "champion" in versions[1]["aliases"]


def test_gate_with_shadow_testing_switched_off_keeps_the_candidate_waiting(
    client: Any,
    auth: Any,
    run_jobs: Any,
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = create_trained_model(client, auth.editor, run_jobs, model_name)
    _require_shadow(client, auth, name)
    client.patch(f"{API}/system/features/shadow", json={"enabled": False}, headers=auth.admin)
    _beat_the_champion(monkeypatch)
    result = _train(client, auth, run_jobs, name)
    assert result["decision"]["reason"] == "shadow_not_passed"
    assert "shadow testing is switched off" in result["decision"]["message"]
    assert result["shadow_test_id"] is None
    assert "challenger" in _versions(client, auth, name)[2]["aliases"]


def test_a_passed_manual_test_lets_a_retrained_version_through(
    client: Any,
    auth: Any,
    ctx: Any,
    run_jobs: Any,
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate reads the newest test of the version against the current champion."""
    from driftwise.core.shadow import ShadowRule

    name = create_trained_model(client, auth.editor, run_jobs, model_name)
    _require_shadow(client, auth, name)
    _beat_the_champion(monkeypatch)
    result = _train(client, auth, run_jobs, name)
    ctx.shadow.rng.random = lambda: 0.0
    for i in range(3):
        predict(client, auth, name, rows(i * 40, 5, step=3))
        ctx.shadow.wait_idle(15)
    with ctx.db.session() as s:
        test, verdict = shadow_service.gate_evidence(s, name, 2, 1, ShadowRule(min_samples=10))
        assert test is not None
        assert test.id == result["shadow_test_id"]
        assert verdict is not None
        assert verdict.passed
        assert shadow_service.gate_evidence(s, name, 2, 99, ShadowRule()) == (None, None)


# ------------------------------------------------------------------------------ endings
def test_promoting_or_archiving_ends_the_running_test(
    client: Any, auth: Any, ctx: Any, two_versions: str
) -> None:
    name = two_versions
    test_id = start(client, auth, name).json()["id"]
    res = client.post(f"{API}/models/{name}/versions/2/promote", json={}, headers=auth.editor)
    assert res.status_code == 200, res.text
    test = get(client, auth, name, test_id)
    assert (test["status"], test["finish_reason"]) == ("stopped", "promoted")

    other = start(client, auth, name, version=1).json()["id"]  # v1 is no longer the champion
    assert client.post(f"{API}/models/{name}/archive", headers=auth.editor).status_code == 200
    with ctx.db.session() as s:
        archived = s.get(ShadowTest, other)
        assert (archived.status, archived.finish_reason) == ("stopped", "archived")


def test_the_worker_closes_tests_that_ran_out_of_time(
    client: Any, auth: Any, ctx: Any, two_versions: str
) -> None:
    name = two_versions
    soon = (utcnow() + timedelta(minutes=5)).isoformat()
    test_id = start(client, auth, name, ends_at=soon).json()["id"]
    with ctx.db.session() as s:
        assert shadow_service.sweep(ctx, s) == 0
        assert shadow_service.sweep(ctx, s, now=utcnow() + timedelta(minutes=6)) == 1
    test = get(client, auth, name, test_id)
    assert (test["status"], test["finish_reason"]) == ("completed", "time")
