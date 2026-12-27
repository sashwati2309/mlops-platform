"""Live accuracy checks (X-10b): scheduler → check → event → alert → retrain, and the API."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from driftwise.db.base import utcnow
from driftwise.db.models import AccuracyCheck, AlertDelivery, Event, Job, MLModel, Prediction
from driftwise.services import accuracy, alerts, jobs, policies
from driftwise.worker import scheduler
from tests.conftest import create_trained_model
from tests.integration.test_alerts import Receiver

API = "/api/v1"
FEATURES = f"{API}/system/features"


@pytest.fixture
def receiver(monkeypatch: pytest.MonkeyPatch) -> Iterator[Receiver]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    r = Receiver()
    yield r
    r.server.shutdown()
    r.server.server_close()


@pytest.fixture
def trained(client: Any, auth: Any, run_jobs: Any, model_name: str) -> str:
    return create_trained_model(client, auth.editor, run_jobs, model_name)


def champion(client: Any, auth: Any, name: str) -> dict[str, Any]:
    body = client.get(f"{API}/models/{name}", headers=auth.viewer).json()
    assert body["champion"] is not None
    return body["champion"]


def label(
    ctx: Any,
    name: str,
    version: int,
    *,
    right: int,
    wrong: int,
    at: datetime | None = None,
    unlabelled: int = 0,
) -> None:
    """Store labelled predictions of one version: ``right`` correct, ``wrong`` incorrect."""
    when = at or utcnow() - timedelta(minutes=5)
    rows = (
        [("setosa", "setosa")] * right
        + [("setosa", "virginica")] * wrong
        + [("setosa", None)] * unlabelled
    )
    with ctx.db.session() as s:
        for i, (predicted, truth) in enumerate(rows):
            s.add(
                Prediction(
                    model_name=name,
                    model_version=version,
                    features={"sepal_length": 5.0},
                    prediction=predicted,
                    class_index=0,
                    created_at=when - timedelta(seconds=i),
                    label=truth,
                    label_at=when if truth else None,
                )
            )
        s.commit()


def set_policy(client: Any, auth: Any, name: str, **values: Any) -> dict[str, Any]:
    res = client.put(f"{API}/models/{name}/policy", json=values, headers=auth.editor)
    assert res.status_code == 200, res.text
    return res.json()


def switch(client: Any, auth: Any, on: bool) -> None:
    res = client.patch(f"{FEATURES}/accuracy_alerts", json={"enabled": on}, headers=auth.admin)
    assert res.status_code == 200, res.text


def events_of(ctx: Any, prefix: str) -> list[Event]:
    with ctx.db.session() as s:
        return list(
            s.scalars(select(Event).where(Event.type.startswith(prefix)).order_by(Event.id))
        )


# ----------------------------------------------------------------------------- end to end
def test_scheduled_check_alerts_a_webhook_and_retrains(
    client: Any, auth: Any, ctx: Any, run_jobs: Any, trained: str, receiver: Receiver
) -> None:
    """The whole path: scheduler → accuracy check → event → webhook → retrain → new version."""
    created = client.post(
        f"{API}/alert-channels",
        json={"name": "ops", "url": receiver.url, "event_types": ["accuracy."]},
        headers=auth.admin,
    )
    assert created.status_code == 201, created.text
    set_policy(client, auth, trained, accuracy_action="both", accuracy_min_labels=20,
               accuracy_floor=0.9, accuracy_drop=None)  # fmt: skip
    version = champion(client, auth, trained)["version"]
    label(ctx, trained, version, right=12, wrong=18)  # 40 % on 30 labels; too few for drift

    with ctx.db.session() as s:
        queued = scheduler.tick(s, settings=ctx.settings)
        types = sorted(s.get(Job, i).type for i in queued)
    assert types == ["accuracy_check", "drift_check"]
    run_jobs()  # both checks, then the retrain the accuracy check queued

    with ctx.db.session() as s:
        check = s.scalars(select(AccuracyCheck)).one()
        retrain = s.scalars(select(Job).where(Job.type == "retrain_pipeline")).one()
        assert (check.status, check.accuracy, check.threshold) == ("low", 0.4, 0.9)
        assert check.model_version == version
        assert check.n_labeled == 30
        assert retrain.trigger == "accuracy"
        assert retrain.params == {"accuracy_check_id": check.id}
        assert retrain.status == "succeeded", retrain.logs
        assert retrain.result["retrained"] is True
        assert retrain.result["reason"] == "accuracy"
        assert retrain.result["live_accuracy"] == 0.4
        assert "drift_share" not in retrain.result  # no drift check: accuracy is the reason
        # Like every training job, it checks its data first and is named on the version (X-08).
        assert retrain.data_checks is not None
        assert retrain.data_checks["job_id"] == retrain.id

    versions = client.get(f"{API}/models/{trained}/versions", headers=auth.viewer).json()
    assert versions[0]["version"] == version + 1
    assert versions[0]["trigger"] == "accuracy"
    graph = client.get(
        f"{API}/models/{trained}/lineage?version={version + 1}", headers=auth.viewer
    ).json()
    assert f"job:{retrain.id}" in {n["id"] for n in graph["nodes"]}

    assert [e.type for e in events_of(ctx, "accuracy.")] == ["accuracy.dropped"]
    triggered = events_of(ctx, "retrain.")
    assert triggered[-1].payload["reason"] == "accuracy"
    assert triggered[-1].payload["job_id"] == retrain.id

    alerts.Dispatcher(ctx).run_once()
    (body,) = receiver.bodies()  # the channel only wants accuracy.* events
    assert body["event"]["type"] == "accuracy.dropped"
    assert body["event"]["severity"] == "warning"
    assert body["event"]["payload"]["accuracy"] == 0.4
    assert body["event"]["payload"]["threshold"] == 0.9
    assert "40.0%" in body["event"]["message"]


def test_events_fire_on_changes_only_and_recover(
    client: Any, auth: Any, ctx: Any, trained: str
) -> None:
    set_policy(client, auth, trained, accuracy_min_labels=10, accuracy_floor=0.8,
               accuracy_drop=None)  # fmt: skip
    version = champion(client, auth, trained)["version"]
    now = utcnow()

    def check(at: datetime) -> accuracy.AccuracyCheckOutcome:
        with ctx.db.session() as s:
            model = s.scalars(select(MLModel).where(MLModel.name == trained)).one()
            return accuracy.run_check(ctx, s, model, window_hours=1, now=at)

    label(ctx, trained, version, right=5, wrong=5, at=now - timedelta(hours=6))
    first = check(now - timedelta(hours=6) + timedelta(minutes=1))
    assert (first.check.status, first.transition) == ("low", "dropped")
    label(ctx, trained, version, right=4, wrong=6, at=now - timedelta(hours=4))
    second = check(now - timedelta(hours=4) + timedelta(minutes=1))
    assert (second.check.status, second.transition) == ("low", None)  # still low: no new alert
    label(ctx, trained, version, right=3, wrong=0, at=now - timedelta(hours=3))
    third = check(now - timedelta(hours=3) + timedelta(minutes=1))
    assert (third.check.status, third.transition) == ("insufficient_labels", None)
    assert third.check.accuracy == 1.0
    label(ctx, trained, version, right=19, wrong=1, at=now - timedelta(hours=2))
    fourth = check(now - timedelta(hours=2) + timedelta(minutes=1))
    assert (fourth.check.status, fourth.transition) == ("ok", "recovered")
    assert fourth.retrain_job_id is None  # the default action only alerts

    found = events_of(ctx, "accuracy.")
    assert [(e.type, e.severity) for e in found] == [
        ("accuracy.dropped", "warning"),
        ("accuracy.recovered", "success"),
    ]
    assert found[0].payload["check_id"] == first.check.id
    with ctx.db.session() as s:  # replayed checks (explicit time) are history, not news
        assert s.scalars(select(AlertDelivery)).all() == []

    status = client.get(f"{API}/models/{trained}/accuracy?days=1", headers=auth.viewer).json()
    assert status["state"] == "ok"
    assert status["state_version"] == version
    assert status["state_since"].startswith(fourth.check.created_at.isoformat()[:16])
    assert [c["status"] for c in status["checks"]] == [
        "low",
        "low",
        "insufficient_labels",
        "ok",
    ]
    assert status["latest"]["id"] == fourth.check.id
    assert status["threshold"] == 0.8
    assert status["baseline"] == champion(client, auth, trained)["metrics"]["accuracy"]


def test_retrain_respects_active_jobs_and_the_cooldown(
    client: Any, auth: Any, ctx: Any, trained: str
) -> None:
    set_policy(
        client, auth, trained, accuracy_action="retrain", accuracy_min_labels=5, accuracy_floor=0.9
    )
    version = champion(client, auth, trained)["version"]
    label(ctx, trained, version, right=1, wrong=9)

    def check() -> accuracy.AccuracyCheckOutcome:
        with ctx.db.session() as s:
            model = s.scalars(select(MLModel).where(MLModel.name == trained)).one()
            return accuracy.run_check(ctx, s, model, actor="scheduler")

    first = check()
    assert first.check.status == "low"
    assert first.retrain_job_id is not None
    assert check().retrain_job_id is None  # the queued retrain blocks a second one
    with ctx.db.session() as s:
        jobs.finish(s, first.retrain_job_id, status="succeeded")
    assert check().retrain_job_id is None  # cooldown: a retrain succeeded within the window
    with ctx.db.session() as s:
        s.get(Job, first.retrain_job_id).created_at = utcnow() - timedelta(hours=25)
        s.commit()
    later = check()
    assert later.retrain_job_id is not None  # the window has passed

    # A retrain-only policy records the fall without paging anyone.
    (dropped,) = events_of(ctx, "accuracy.dropped")
    assert dropped.severity == "info"
    with ctx.db.session() as s:
        assert s.get(Job, later.retrain_job_id).created_by == "scheduler"


def test_only_the_champions_own_predictions_count(
    client: Any, auth: Any, ctx: Any, trained: str
) -> None:
    set_policy(client, auth, trained, accuracy_min_labels=10, accuracy_floor=0.8)
    version = champion(client, auth, trained)["version"]
    label(ctx, trained, version + 7, right=0, wrong=50)  # another version's mistakes
    label(ctx, trained, version, right=12, wrong=0, unlabelled=30)
    label(ctx, trained, version, right=0, wrong=40, at=utcnow() - timedelta(hours=30))  # too old
    with ctx.db.session() as s:
        model = s.scalars(select(MLModel).where(MLModel.name == trained)).one()
        outcome = accuracy.run_check(ctx, s, model)
    assert (outcome.check.status, outcome.check.n_labeled, outcome.check.accuracy) == (
        "ok",
        12,
        1.0,
    )


def test_a_model_without_champion_decides_nothing(ctx: Any, session: Any) -> None:
    model = MLModel(name="untrained-acc", display_name="U", dataset="iris", schema={})
    session.add(model)
    session.commit()
    outcome = accuracy.run_check(ctx, session, model)
    assert outcome.check.status == "no_champion"
    assert outcome.check.model_version is None
    assert outcome.transition is None
    assert outcome.as_result()["status"] == "no_champion"


# ----------------------------------------------------------------------------- scheduler
def test_scheduler_queues_accuracy_checks_without_duplicates(
    ctx: Any, session: Any, client: Any, auth: Any
) -> None:
    session.add(MLModel(name="acc-sched", display_name="S", dataset="iris", schema={}))
    session.add(MLModel(name="acc-off", display_name="O", dataset="iris", schema={}))
    session.commit()
    policies.update_policy(session, "acc-sched", {"enabled": False}, actor="t")  # no drift checks
    policies.update_policy(session, "acc-off", {"enabled": False, "accuracy_enabled": False},
                           actor="t")  # fmt: skip

    first = scheduler.tick(session, settings=ctx.settings)
    assert [jobs.get_job(session, i).type for i in first] == ["accuracy_check"]
    assert jobs.get_job(session, first[0]).model_name == "acc-sched"
    assert scheduler.tick(session, settings=ctx.settings) == []  # queued: no duplicate
    jobs.finish(session, first[0], status="succeeded")
    assert scheduler.tick(session, settings=ctx.settings) == []  # not due (interval 60 min)
    later = utcnow() + timedelta(minutes=61)
    retrain = jobs.enqueue(session, "retrain_pipeline", model_name="acc-sched")
    assert scheduler.tick(session, now=later, settings=ctx.settings) == []  # retrain active
    jobs.cancel(session, retrain.id)
    assert len(scheduler.tick(session, now=later, settings=ctx.settings)) == 1

    switch(client, auth, False)
    session.expire_all()
    assert scheduler.tick(session, now=later + timedelta(hours=2), settings=ctx.settings) == []


def test_a_check_queued_before_the_switch_went_off_fails(
    client: Any, auth: Any, ctx: Any, run_jobs: Any, trained: str
) -> None:
    res = client.post(
        f"{API}/jobs", json={"type": "accuracy_check", "model_name": trained}, headers=auth.editor
    )
    assert res.status_code == 201, res.text
    switch(client, auth, False)
    run_jobs()
    job = client.get(f"{API}/jobs/{res.json()['id']}", headers=auth.viewer).json()
    assert job["status"] == "failed"
    assert "switched off" in job["error"]
    with ctx.db.session() as s:
        assert s.scalars(select(AccuracyCheck)).all() == []


# ----------------------------------------------------------------------------- API
def test_manual_check_through_the_jobs_api(
    client: Any, auth: Any, run_jobs: Any, trained: str
) -> None:
    res = client.post(
        f"{API}/jobs",
        json={"type": "accuracy_check", "model_name": trained, "params": {"min_labels": 5}},
        headers=auth.editor,
    )
    assert res.status_code == 201, res.text
    assert res.json()["params"] == {"min_labels": 5}
    run_jobs()
    job = client.get(f"{API}/jobs/{res.json()['id']}", headers=auth.viewer).json()
    assert job["status"] == "succeeded", job["logs"]
    assert job["result"]["status"] == "insufficient_labels"
    assert job["result"]["n_labeled"] == 0
    bad = client.post(
        f"{API}/jobs",
        json={"type": "accuracy_check", "model_name": trained, "params": {"min_labels": 0}},
        headers=auth.editor,
    )
    assert bad.status_code == 422


def test_status_before_any_check(client: Any, auth: Any, trained: str) -> None:
    body = client.get(f"{API}/models/{trained}/accuracy", headers=auth.viewer).json()
    assert body["state"] == "unknown"
    assert body["latest"] is None
    assert body["checks"] == []
    assert body["enabled"] is True
    assert body["action"] == "alert"
    assert (body["floor"], body["drop"]) == (None, 0.05)
    baseline = champion(client, auth, trained)["metrics"]["accuracy"]
    assert body["baseline"] == baseline
    assert body["threshold"] == pytest.approx(round(baseline - 0.05, 6))
    assert client.get(f"{API}/models/nope/accuracy", headers=auth.viewer).status_code == 404
    res = client.get(f"{API}/models/{trained}/accuracy?days=0", headers=auth.viewer)
    assert res.status_code == 422


def test_policy_fields_validate_and_clear(client: Any, auth: Any, trained: str) -> None:
    url = f"{API}/models/{trained}/policy"
    policy = set_policy(client, auth, trained, accuracy_floor=0.75, accuracy_drop=None)
    assert (policy["accuracy_floor"], policy["accuracy_drop"]) == (0.75, None)
    res = client.put(url, json={"accuracy_floor": None}, headers=auth.editor)
    assert res.status_code == 422
    assert res.json()["error"]["details"]["fields"]["accuracy_floor"]
    for body in (
        {"accuracy_floor": 1.5},
        {"accuracy_drop": 0.6},
        {"accuracy_action": "page"},
        {"accuracy_min_labels": 0},
        {"accuracy_window_hours": 9999},
    ):
        assert client.put(url, json=body, headers=auth.editor).status_code == 422, body
    # Omitting a field keeps it; a null for an ordinary field keeps it too.
    policy = set_policy(client, auth, trained, window_hours=None, accuracy_window_hours=6)
    assert (policy["accuracy_floor"], policy["accuracy_window_hours"]) == (0.75, 6)


def test_switched_off_part_refuses_its_routes_and_settings(
    client: Any, auth: Any, trained: str
) -> None:
    switch(client, auth, False)
    res = client.get(f"{API}/models/{trained}/accuracy", headers=auth.viewer)
    assert (res.status_code, res.json()["error"]["code"]) == (403, "feature_disabled")
    res = client.post(
        f"{API}/jobs", json={"type": "accuracy_check", "model_name": trained}, headers=auth.editor
    )
    assert (res.status_code, res.json()["error"]["code"]) == (403, "feature_disabled")
    url = f"{API}/models/{trained}/policy"
    res = client.put(url, json={"accuracy_floor": 0.7}, headers=auth.editor)
    assert (res.status_code, res.json()["error"]["code"]) == (403, "feature_disabled")
    # The rest of the policy stays editable, also when a form sends the unchanged values.
    current = client.get(url, headers=auth.viewer).json()
    unchanged = {k: current[k] for k in policies.ACCURACY_FIELDS}
    res = client.put(url, json={**unchanged, "window_hours": 12}, headers=auth.editor)
    assert res.status_code == 200, res.text
    assert res.json()["window_hours"] == 12
    switch(client, auth, True)
    assert client.get(f"{API}/models/{trained}/accuracy", headers=auth.viewer).status_code == 200
