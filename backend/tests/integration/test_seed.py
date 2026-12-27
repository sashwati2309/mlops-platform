"""Demo seed: rich, coherent and idempotent (P2-17)."""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import select

from driftwise.db.base import utcnow
from driftwise.db.models import Job, Policy
from driftwise.services import jobs as jobs_service
from driftwise.services import seed
from driftwise.worker import scheduler

API = "/api/v1"


def test_seed_demo_is_rich_and_idempotent(client: Any, auth: Any, ctx: Any, run_jobs: Any) -> None:
    started = time.perf_counter()
    summary = seed.seed_demo(ctx)
    assert time.perf_counter() - started < 120
    assert sorted(summary["users_created"]) == ["editor@driftwise.dev", "viewer@driftwise.dev"]
    stats = {m["model"]: m for m in summary["models"]}
    assert set(stats) == {"iris-classifier", "breast-cancer-screening"}
    assert all(m["predictions"] > 3000 and m["reports"] >= 13 for m in stats.values())

    viewer = auth.login("viewer@driftwise.dev", ctx.settings.bootstrap_password)
    iris = client.get(f"{API}/models/iris-classifier", headers=viewer).json()
    assert iris["drift_status"] == "drifting"
    assert iris["champion"]["version"] == 3
    versions = client.get(f"{API}/models/iris-classifier/versions", headers=viewer).json()
    assert [v["status"] for v in versions] == ["champion", "rejected", "archived"]
    assert versions[0]["trigger"] == "drift"
    assert versions[0]["n_production_rows"] > 0
    assert versions[2]["created_at"] < versions[0]["created_at"]

    cancer = client.get(f"{API}/models/breast-cancer-screening", headers=viewer).json()
    assert cancer["drift_status"] in ("warning", "healthy")
    statuses = [
        v["status"]
        for v in client.get(f"{API}/models/breast-cancer-screening/versions", headers=viewer).json()
    ]
    assert "rejected" in statuses
    assert "champion" in statuses

    perf = client.get(f"{API}/models/iris-classifier/performance?days=14", headers=viewer).json()
    accuracies = [p["accuracy"] for p in perf if p["accuracy"] is not None]
    assert min(accuracies) < 0.75 < max(accuracies)  # visible dip under drift
    traffic = client.get(
        f"{API}/models/iris-classifier/traffic?hours=384&bucket_minutes=1440", headers=viewer
    ).json()
    assert sum(p["count"] for p in traffic) == stats["iris-classifier"]["predictions"]
    timeline = client.get(
        f"{API}/models/iris-classifier/drift/timeline?days=30", headers=viewer
    ).json()
    assert len(timeline) >= 14
    quality = client.get(f"{API}/models/iris-classifier/accuracy?days=30", headers=viewer).json()
    assert len(quality["checks"]) >= 13
    assert {"low", "ok"} <= {c["status"] for c in quality["checks"]}  # the dip, then recovery
    assert all(c["job_id"] for c in quality["checks"])
    events = client.get(f"{API}/events?limit=500", headers=viewer).json()
    types = {e["type"] for e in events["items"]}
    assert {
        "model.created",
        "model.trained",
        "model.promoted",
        "model.rejected",
        "drift.detected",
        "retrain.triggered",
        "policy.updated",
        "dataset.uploaded",
    } <= types
    jobs = client.get(f"{API}/jobs?limit=500", headers=viewer).json()
    assert {j["type"] for j in jobs["items"]} == {
        "train",
        "drift_check",
        "retrain_pipeline",
        "accuracy_check",
    }
    datasets = client.get(f"{API}/datasets", headers=viewer).json()
    assert {d["kind"] for d in datasets} == {"reference", "training"}
    overview = client.get(f"{API}/overview", headers=viewer).json()
    assert overview["kpis"]["models"] == 2
    assert overview["kpis"]["drift_alerts_7d"] >= 1

    with ctx.db.session() as db:
        seeded_policies = db.scalars(select(Policy)).all()
        assert {pol.model_name for pol in seeded_policies} == set(stats)
        # Scheduling resumes after seeding, with the back-dated "last updated" time kept.
        assert all(pol.enabled and pol.accuracy_enabled for pol in seeded_policies)
        assert all(pol.updated_at < utcnow() - timedelta(days=10) for pol in seeded_policies)

    _assert_timeline_is_consistent(client, viewer)

    again = seed.seed_demo(ctx)
    assert again["models"] == []
    assert sorted(again["skipped"]) == ["breast-cancer-screening", "iris-classifier"]
    assert client.get(f"{API}/jobs?limit=1", headers=viewer).json()["total"] == jobs["total"]

    # R-16: the seed ends with a scheduled check, so start-up does not retrain at once ...
    with ctx.db.session() as db:
        assert scheduler.tick(db, now=utcnow() + timedelta(minutes=5)) == []
        # ... and the first scheduled check comes one interval later (iris: every 60 min)
        due = scheduler.tick(db, now=utcnow() + timedelta(minutes=61))
        assert sorted((db.get(Job, i).model_name, db.get(Job, i).type) for i in due) == [
            ("iris-classifier", "accuracy_check"),
            ("iris-classifier", "drift_check"),
        ]
        for job_id in due:  # keep the tutorial step below about the manual check
            db.get(Job, job_id).status = "cancelled"
        db.commit()
    # ... while the tutorial's manual "Run drift check" still queues the auto-retrain.
    editor = auth.login("editor@driftwise.dev", ctx.settings.bootstrap_password)
    check = client.post(f"{API}/models/iris-classifier/drift/check", json={}, headers=editor)
    assert check.status_code in (200, 201), check.text
    with ctx.db.session() as db:  # run only the drift check, not the retrain it queues
        from driftwise.worker.runner import Worker

        worker = Worker(ctx, worker_id="seed-test", run_scheduler=False)
        job = db.get(Job, check.json()["id"])
        assert jobs_service.claim(db, job.id, worker.worker_id)
        worker.execute(jobs_service.get_job(db, job.id))
        db.expire_all()
        finished = jobs_service.get_job(db, job.id)
        result = finished.result
    assert finished.status == "succeeded", (finished.error, finished.logs)
    assert result["dataset_drift"] is True
    assert result["retrain_job_id"] is not None


def _assert_timeline_is_consistent(client: Any, headers: dict[str, str]) -> None:
    """R-35: one actor, nothing in the future, users and uploads on the story's timeline."""
    from datetime import datetime

    now = utcnow()
    events = client.get(f"{API}/events?limit=500", headers=headers).json()["items"]

    def ts(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    assert all(ts(e["created_at"]) <= now for e in events)
    seeded = [
        e for e in events if e["model_name"] in ("iris-classifier", "breast-cancer-screening")
    ]
    assert {e["actor"] for e in seeded} == {"seed"}
    users_created = [e for e in events if e["type"] == "user.created"]
    assert len(users_created) == 3
    assert all(ts(e["created_at"]) < now - timedelta(days=13) for e in users_created)
    sample = [e for e in seeded if e["type"] == "dataset.uploaded"]
    assert sample
    assert all(now - timedelta(minutes=10) < ts(e["created_at"]) < now for e in sample)
    titles = {e["title"] for e in seeded if e["type"] == "policy.updated"}
    assert titles == {
        "Automation policy updated for Iris classifier",
        "Automation policy updated for Breast cancer screening",
    }
    # the drift story's steps follow one another, and the promotion matches the version tag
    iris = sorted(
        (e for e in seeded if e["model_name"] == "iris-classifier"), key=lambda e: e["id"]
    )
    triggered = next(e for e in iris if e["type"] == "retrain.triggered")
    trained = next(
        e for e in iris if e["type"] == "model.trained" and e["payload"]["trigger"] == "drift"
    )
    promoted = next(
        e
        for e in iris
        if e["type"] == "model.promoted"
        and e["payload"]["version"] == trained["payload"]["version"]
    )
    assert ts(triggered["created_at"]) < ts(trained["created_at"]) < ts(promoted["created_at"])
    version = client.get(
        f"{API}/models/iris-classifier/versions/{promoted['payload']['version']}", headers=headers
    ).json()
    assert ts(version["promoted_at"]) == ts(promoted["created_at"])
    labels = client.get(
        f"{API}/models/iris-classifier/predictions?labeled=true&limit=500", headers=headers
    ).json()["items"]
    assert all(ts(p["created_at"]) <= ts(p["label_at"]) <= now for p in labels)


def test_seed_job_handler(ctx: Any, session: Any, run_jobs: Any, monkeypatch: Any) -> None:
    from driftwise.services import jobs

    tiny = (
        seed.DemoModel(
            name="tiny-wine",
            display_name="Tiny wine",
            description="",
            dataset="wine",
            trainings=(seed.Training(1, 9, "logistic_regression"),),
            daily_traffic=150,
            policy={"min_samples": 20},
        ),
    )
    monkeypatch.setattr(seed, "DEMO_MODELS", tiny)
    monkeypatch.setattr(seed.seed_demo, "__defaults__", None)
    monkeypatch.setattr(seed, "seed_demo", _wrapped(seed.seed_demo, tiny))
    job = jobs.enqueue(session, "seed_demo", model_name=None, trigger="seed")
    run_jobs()
    session.expire_all()
    done = jobs.get_job(session, job.id)
    assert done.status == "succeeded", done.logs
    assert done.result["models"][0]["model"] == "tiny-wine"
    assert "seeding tiny-wine" in done.logs


def _wrapped(fn: Any, models: Any) -> Any:
    def call(ctx: Any, **kw: Any) -> Any:
        return fn(ctx, models=models, **kw)

    return call


def test_scheduler_waits_until_a_model_is_seeded(ctx: Any, monkeypatch: Any) -> None:
    """The worker must not queue a real drift check while the history is being written."""
    spec = seed.DemoModel(
        name="tiny-wine",
        display_name="Tiny wine",
        description="",
        dataset="wine",
        trainings=(seed.Training(1, 9, "logistic_regression"),),
        daily_traffic=150,
        policy={"min_samples": 20},
    )
    queued_mid_seed: list[int] = []

    def tick_then_fail(*_args: Any, **_kwargs: Any) -> None:
        with ctx.db.session() as db:
            queued_mid_seed.extend(scheduler.tick(db))
        raise RuntimeError("seed interrupted")

    monkeypatch.setattr(seed.dataset_service, "load_reference", tick_then_fail)
    with pytest.raises(RuntimeError, match="seed interrupted"):
        seed.seed_demo(ctx, models=(spec,))
    assert queued_mid_seed == []
    with ctx.db.session() as db:
        policy = db.scalar(select(Policy).where(Policy.model_name == "tiny-wine"))
        assert policy is not None
        assert policy.enabled  # resumed even though seeding failed
        assert db.scalars(select(Job).where(Job.model_name == "tiny-wine")).all() == []


def test_seeding_early_in_the_day_does_not_trigger_an_immediate_check(ctx: Any) -> None:
    """R-16: at 02:00 the day has too little traffic for its end-of-day check; the seed still
    ends with a scheduled check, so the scheduler waits one full interval after seeding."""
    from datetime import UTC, datetime

    now = datetime(2026, 12, 20, 2, 0, tzinfo=UTC)
    spec = seed.DemoModel(
        name="tiny-iris",
        display_name="Tiny iris",
        description="",
        dataset="iris",
        trainings=(seed.Training(2, 9, "random_forest"),),
        daily_traffic=300,
        policy={"min_samples": 100, "drift_check_interval_minutes": 60},
    )
    seed.seed_demo(ctx, now=now, models=(spec,))
    with ctx.db.session() as db:
        checks = db.scalars(
            select(Job).where(Job.model_name == "tiny-iris", Job.type == "drift_check")
        ).all()
        latest = max(checks, key=lambda j: j.created_at)
        assert now - timedelta(minutes=5) < latest.created_at < now
        assert latest.result["skipped"] is False  # a real 24 h window check, not a stub
        assert scheduler.tick(db, now=now + timedelta(minutes=30)) == []
        due = scheduler.tick(db, now=now + timedelta(minutes=61))
        assert sorted(db.get(Job, i).type for i in due) == ["accuracy_check", "drift_check"]
