"""Demo seed: rich, coherent and idempotent (P2-17)."""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import select

from driftwise.db.base import utcnow
from driftwise.db.models import Job, Policy
from driftwise.services import seed
from driftwise.worker import scheduler

API = "/api/v1"


def test_seed_demo_is_rich_and_idempotent(client: Any, auth: Any, ctx: Any) -> None:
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
    assert {j["type"] for j in jobs["items"]} == {"train", "drift_check", "retrain_pipeline"}
    datasets = client.get(f"{API}/datasets", headers=viewer).json()
    assert {d["kind"] for d in datasets} == {"reference", "training"}
    overview = client.get(f"{API}/overview", headers=viewer).json()
    assert overview["kpis"]["models"] == 2
    assert overview["kpis"]["drift_alerts_7d"] >= 1

    with ctx.db.session() as db:
        seeded_policies = db.scalars(select(Policy)).all()
        assert {pol.model_name for pol in seeded_policies} == set(stats)
        # Scheduling resumes after seeding, with the back-dated "last updated" time kept.
        assert all(pol.enabled for pol in seeded_policies)
        assert all(pol.updated_at < utcnow() - timedelta(days=10) for pol in seeded_policies)

    again = seed.seed_demo(ctx)
    assert again["models"] == []
    assert sorted(again["skipped"]) == ["breast-cancer-screening", "iris-classifier"]
    assert client.get(f"{API}/jobs?limit=1", headers=viewer).json()["total"] == jobs["total"]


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
