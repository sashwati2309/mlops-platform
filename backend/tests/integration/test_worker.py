"""Worker loop, handlers, log capture, cancellation, failures and the scheduler."""

from __future__ import annotations

import threading
import time
from datetime import timedelta
from typing import Any

import pytest

from driftwise.db.base import utcnow
from driftwise.db.models import Event, Job, WorkerHeartbeat
from driftwise.services import jobs, policies
from driftwise.worker import runner, scheduler
from driftwise.worker.context import JobCancelled, JobContext
from driftwise.worker.handlers import HANDLERS
from driftwise.worker.runner import Worker, WorkerThread
from tests.conftest import create_trained_model


def make_worker(ctx: Any, **kw: Any) -> Worker:
    return Worker(ctx, worker_id="w-test", run_scheduler=False, log_flush_interval=0.05, **kw)


def test_failed_job_records_error_and_event(
    ctx: Any, session: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """R-12: viewers see a one-line error in the job log; the traceback goes to the server log."""
    job = jobs.enqueue(session, "train", model_name="does-not-exist")
    worker = make_worker(ctx)
    with caplog.at_level("ERROR", logger="driftwise_worker.errors"):
        assert worker.run_once()
    session.expire_all()
    failed = jobs.get_job(session, job.id)
    assert failed.status == "failed"
    assert "not found" in failed.error
    assert "Error: NotFoundError: Model 'does-not-exist' not found" in failed.logs
    assert "Traceback" not in failed.logs
    assert "site-packages" not in failed.logs
    server = [r for r in caplog.records if r.name == "driftwise_worker.errors"]
    assert server
    assert server[0].exc_info is not None  # full traceback kept server-side
    event = session.query(Event).filter_by(type="job.failed").one()
    assert event.severity == "error"
    assert event.payload["job_id"] == job.id
    assert worker.run_once() is False


def test_handler_without_model_name_fails(ctx: Any, session: Any) -> None:
    job = jobs.enqueue(session, "drift_check", model_name=None)
    make_worker(ctx).run_once()
    session.expire_all()
    assert "needs a model_name" in jobs.get_job(session, job.id).error


def test_unknown_handler_fails_cleanly(ctx: Any, session: Any) -> None:
    job = jobs.enqueue(session, "train", model_name="m")
    assert jobs.claim(session, job.id, "w-test")
    claimed = jobs.get_job(session, job.id)
    claimed.type = "mystery"
    assert make_worker(ctx).execute(claimed) == "failed"
    session.expire_all()
    assert "No handler" in jobs.get_job(session, job.id).error


def test_cancel_running_job_between_steps(
    ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_handler(job_ctx: JobContext) -> dict[str, Any]:
        job_ctx.logger.info("step 1 done")
        started.set()
        release.wait(10)
        job_ctx.progress(0.5)  # raises JobCancelled once cancel was requested
        return {"never": True}

    monkeypatch.setitem(HANDLERS, "train", slow_handler)
    job = jobs.enqueue(session, "train", model_name="m")
    worker = make_worker(ctx)
    thread = threading.Thread(target=worker.run_once)
    thread.start()
    assert started.wait(10)
    with ctx.db.session() as s:
        assert jobs.cancel(s, job.id).cancel_requested
    release.set()
    thread.join(10)
    session.expire_all()
    done = jobs.get_job(session, job.id)
    assert done.status == "cancelled"
    assert "step 1 done" in done.logs
    assert "cancelled" in done.logs


def test_cancel_before_start(ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(HANDLERS, "train", lambda _ctx: {"ok": True})
    job = jobs.enqueue(session, "train", model_name="m")
    jobs.claim(session, job.id, "w-test")
    session.get(Job, job.id).cancel_requested = True
    session.commit()
    assert make_worker(ctx).execute(jobs.get_job(session, job.id)) == "cancelled"


def test_logs_stream_while_running(ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def chatty(job_ctx: JobContext) -> dict[str, Any]:
        job_ctx.logger.info("hello from the job")
        deadline = time.monotonic() + 30  # for the background flusher, while the job still runs
        while True:
            with ctx.db.session() as s:
                logs = jobs.get_job(s, job_ctx.job_id).logs
            if "hello from the job" in logs or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        seen.append(logs)
        job_ctx.check_cancelled()
        return {"done": True}

    monkeypatch.setitem(HANDLERS, "train", chatty)
    job = jobs.enqueue(session, "train", model_name="m")
    make_worker(ctx).run_once()
    assert "hello from the job" in seen[0]
    session.expire_all()
    done = jobs.get_job(session, job.id)
    assert done.status == "succeeded"
    assert done.result == {"done": True}
    assert "succeeded in" in done.logs


def test_job_context_raises_when_cancelled(ctx: Any, session: Any) -> None:
    job = jobs.enqueue(session, "train", model_name="m")
    jobs.claim(session, job.id, "w")
    job_ctx = JobContext(ctx, jobs.get_job(session, job.id))
    job_ctx.check_cancelled()
    jobs.cancel(session, job.id)
    with pytest.raises(JobCancelled):
        job_ctx.check_cancelled()
    job_ctx.log_exception(RuntimeError("no handler attached"))  # no-op without a log handler


def test_worker_thread_runs_jobs_and_heartbeats(
    ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(HANDLERS, "drift_check", lambda _ctx: {"ok": True})
    stale = Job(
        type="train", status="running", worker_id="ghost", started_at=utcnow() - timedelta(hours=1)
    )
    session.add(stale)
    session.commit()
    thread = WorkerThread(ctx, worker_id="w-thread", run_scheduler=False, log_flush_interval=0.05)
    thread.start()
    try:
        job = jobs.enqueue(session, "drift_check", model_name="m")
        deadline = time.time() + 15
        while time.time() < deadline:
            session.expire_all()
            if jobs.get_job(session, job.id).status == "succeeded":
                break
            time.sleep(0.05)
        assert jobs.get_job(session, job.id).status == "succeeded"
        assert session.get(WorkerHeartbeat, "w-thread") is not None
        assert jobs.get_job(session, stale.id).status == "failed"  # orphan recovered
    finally:
        thread.stop()
    session.expire_all()
    assert session.get(WorkerHeartbeat, "w-thread") is None  # deregistered on stop


def test_heartbeat_stays_fresh_during_a_long_job(
    ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy worker must not look dead (health check) or lose its job (orphan recovery)."""
    monkeypatch.setattr(runner, "HEARTBEAT_SECONDS", 0.05, raising=False)

    def long_job(job_ctx: JobContext) -> dict[str, Any]:
        with ctx.db.session() as s:
            first = s.get(WorkerHeartbeat, "w-test").last_seen_at
        deadline = time.time() + 10
        while time.time() < deadline:
            with ctx.db.session() as s:
                beat = s.get(WorkerHeartbeat, "w-test")
            if beat.last_seen_at > first:
                return {"refreshed": True, "current_job_id": beat.current_job_id}
            time.sleep(0.02)
        return {"refreshed": False}

    monkeypatch.setitem(HANDLERS, "train", long_job)
    job = jobs.enqueue(session, "train", model_name="m")
    make_worker(ctx).run_once()
    session.expire_all()
    assert jobs.get_job(session, job.id).result == {"refreshed": True, "current_job_id": job.id}


def test_job_of_a_killed_worker_is_recovered_while_running(
    ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker killed seconds ago still has a recent heartbeat when its replacement starts.

    Its job must be failed once that heartbeat expires; until then it blocks the scheduler.
    """
    monkeypatch.setattr(runner, "RECOVER_SECONDS", 0.05, raising=False)
    monkeypatch.setattr(runner, "ORPHAN_AFTER", timedelta(seconds=1), raising=False)
    monkeypatch.setitem(HANDLERS, "train", lambda _ctx: {"ok": True})
    thread = WorkerThread(ctx, worker_id="w-new", run_scheduler=False, log_flush_interval=0.05)
    thread.start()
    try:

        def wait_for(job_id: int, status: str) -> str:
            deadline = time.time() + 15
            while time.time() < deadline:
                session.expire_all()
                if jobs.get_job(session, job_id).status == status:
                    break
                time.sleep(0.05)
            return jobs.get_job(session, job_id).status

        first = jobs.enqueue(session, "train", model_name="m")
        assert wait_for(first.id, "succeeded") == "succeeded"  # past its start-up recovery
        now = utcnow()
        orphan = Job(
            type="drift_check", model_name="m", status="running", worker_id="killed", started_at=now
        )
        session.add_all([WorkerHeartbeat(worker_id="killed", last_seen_at=now), orphan])
        session.commit()
        assert jobs.find_active(session, "m", scheduler.BLOCKING_TYPES) is not None
        assert wait_for(orphan.id, "failed") == "failed"
        assert jobs.find_active(session, "m", scheduler.BLOCKING_TYPES) is None
    finally:
        thread.stop()


def test_in_process_worker_via_app_lifespan(
    tmp_path: Any, mlflow_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from driftwise.api.app import create_app
    from tests.conftest import make_settings

    monkeypatch.setitem(HANDLERS, "drift_check", lambda _ctx: {"ok": True})
    settings = make_settings(tmp_path, mlflow_store, run_worker_in_process=True)
    app = create_app(settings)
    with TestClient(app) as client:
        ctx = app.state.ctx
        with ctx.db.session() as s:
            job_id = jobs.enqueue(s, "drift_check", model_name="m").id
        deadline = time.time() + 15
        status = "queued"
        while time.time() < deadline and status != "succeeded":
            with ctx.db.session() as s:
                status = jobs.get_job(s, job_id).status
            time.sleep(0.05)
        assert status == "succeeded"
        assert client.get("/healthz").status_code == 200


def test_scheduler_enqueues_due_checks_without_duplicates(
    ctx: Any, session: Any, run_jobs: Any
) -> None:
    from driftwise.db.models import MLModel

    session.add(MLModel(name="sched", display_name="S", dataset="iris", schema={}))
    session.add(MLModel(name="off", display_name="O", dataset="iris", schema={}))
    session.commit()
    policies.get_policy(session, "sched")
    policies.update_policy(session, "off", {"enabled": False}, actor="t")
    policies.get_policy(session, "ghost")  # policy for a model that no longer exists
    # Drift checks only: accuracy checks have their own test (test_accuracy.py).
    drift_only = ctx.settings.model_copy(update={"features": "accuracy_alerts=off"})

    def tick(**kw: Any) -> list[int]:
        return scheduler.tick(session, settings=drift_only, **kw)

    first = tick()
    assert len(first) == 1
    assert tick() == []  # queued check blocks a duplicate
    jobs.finish(session, first[0], status="succeeded")
    assert tick() == []  # not due yet (interval 60 min)
    later = utcnow() + timedelta(minutes=61)
    second = tick(now=later)
    assert len(second) == 1
    retrain = jobs.enqueue(session, "retrain_pipeline", model_name="sched")
    jobs.cancel(session, second[0])
    assert tick(now=later + timedelta(minutes=61)) == []  # retrain active
    jobs.cancel(session, retrain.id)
    created = jobs.get_job(session, first[0])
    assert created.trigger == "schedule"
    assert created.created_by == "scheduler"


def test_worker_tick_respects_interval(ctx: Any) -> None:
    worker = Worker(ctx, worker_id="w", run_scheduler=True)
    assert worker.maybe_tick() == []  # no policies yet
    assert Worker(ctx, worker_id="w2", run_scheduler=False).maybe_tick(force=True) == []


def test_drift_cleared_and_skip_paths(
    client: Any, auth: Any, run_jobs: Any, ctx: Any, model_name: str
) -> None:
    """Service-level drift checks over explicit windows: detected → cleared, once each."""
    from driftwise.services import models as model_service
    from driftwise.services import monitoring, simulation

    create_trained_model(client, auth.editor, run_jobs, model_name)
    t0 = utcnow() - timedelta(hours=5)
    with ctx.db.session() as s:
        model = model_service.get_model(s, model_name)
        policies.update_policy(s, model_name, {"auto_retrain": False}, actor="t")
        simulation.simulate(
            ctx,
            s,
            model,
            n=200,
            drift=0.9,
            seed=1,
            created_at=t0,
            drift_features=["petal_length", "petal_width"],
        )
        simulation.simulate(
            ctx, s, model, n=200, drift=0.0, seed=2, created_at=t0 + timedelta(hours=2)
        )
        detected = monitoring.run_drift_check(
            ctx, s, model, window_start=t0, now=t0 + timedelta(hours=1), min_samples=50
        )
        cleared = monitoring.run_drift_check(
            ctx,
            s,
            model,
            window_start=t0 + timedelta(hours=1),
            now=t0 + timedelta(hours=3),
            min_samples=50,
        )
        assert detected.report is not None
        assert detected.report.dataset_drift is True
        assert cleared.report is not None
        assert cleared.report.dataset_drift is False
        kinds = [
            e.type
            for e in s.query(Event).filter(
                Event.model_name == model_name, Event.type.like("drift.%")
            )
        ]
        assert sorted(kinds) == ["drift.cleared", "drift.detected"]
        with pytest.raises(Exception, match="between 0 and 1"):
            simulation.simulate(ctx, s, model, n=10, drift=2.0)
        with pytest.raises(Exception, match="Unknown drift features"):
            simulation.simulate(ctx, s, model, n=10, drift=0.5, drift_features=["nope"])


def test_job_logs_hide_install_paths(
    ctx: Any, session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sysconfig

    from driftwise.worker import handlers
    from driftwise.worker.context import sanitize

    site = sysconfig.get_paths()["purelib"]

    def explode(job: Any) -> dict[str, Any]:
        raise ValueError(f"broken file {site}/sklearn/x.py")

    monkeypatch.setitem(handlers.HANDLERS, "train", explode)
    job = jobs.enqueue(session, "train", model_name="m")
    make_worker(ctx).run_once()
    session.expire_all()
    failed = jobs.get_job(session, job.id)
    assert site not in failed.logs
    assert site not in failed.error
    assert "<python>/sklearn/x.py" in failed.error
    assert sanitize("plain text") == "plain text"
