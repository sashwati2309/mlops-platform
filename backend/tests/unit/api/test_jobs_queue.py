"""Job queue: enqueue, atomic claim (race), cancel, logs, orphan recovery."""

from __future__ import annotations

import threading
from datetime import timedelta
from typing import Any

import pytest

from driftwise.db.base import utcnow
from driftwise.db.models import Event, Job, WorkerHeartbeat
from driftwise.errors import ConflictError, NotFoundError, ValidationFailedError
from driftwise.services import jobs


def test_enqueue_validates_type_and_trigger(session: Any) -> None:
    with pytest.raises(ValidationFailedError):
        jobs.enqueue(session, "dance", model_name="m")
    with pytest.raises(ValidationFailedError):
        jobs.enqueue(session, "train", model_name="m", trigger="whim")
    job = jobs.enqueue(session, "train", model_name="m", params={"a": 1}, created_by="me")
    assert job.status == "queued"
    assert job.params == {"a": 1}
    assert jobs.duration_s(job) is None


def test_two_workers_never_claim_the_same_job(ctx: Any) -> None:
    with ctx.db.session() as s:
        ids = [jobs.enqueue(s, "drift_check", model_name="m").id for _ in range(20)]
    claimed: dict[str, list[int]] = {"a": [], "b": [], "c": []}
    barrier = threading.Barrier(3)

    def work(worker: str) -> None:
        barrier.wait()
        while True:
            with ctx.db.session() as s:
                job = jobs.claim_next(s, worker)
            if job is None:
                return
            claimed[worker].append(job.id)

    threads = [threading.Thread(target=work, args=(w,)) for w in claimed]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    everything = [i for got in claimed.values() for i in got]
    assert sorted(everything) == sorted(ids)
    assert len(everything) == len(set(everything))


def test_claim_is_conditional(session: Any) -> None:
    job = jobs.enqueue(session, "train", model_name="m")
    assert jobs.claim(session, job.id, "w1")
    assert not jobs.claim(session, job.id, "w2")
    refreshed = jobs.get_job(session, job.id)
    assert refreshed.status == "running"
    assert refreshed.worker_id == "w1"
    assert refreshed.started_at is not None
    assert jobs.claim_next(session, "w2") is None


def test_cancel_queued_and_running(session: Any) -> None:
    queued = jobs.enqueue(session, "train", model_name="m")
    assert jobs.cancel(session, queued.id).status == "cancelled"
    running = jobs.enqueue(session, "train", model_name="m")
    jobs.claim(session, running.id, "w")
    after = jobs.cancel(session, running.id)
    assert after.status == "running"
    assert after.cancel_requested
    assert jobs.is_cancel_requested(session, running.id)
    assert jobs.set_progress(session, running.id, 1.7) is True
    assert jobs.get_job(session, running.id).progress == 1.0
    jobs.finish(session, running.id, status="cancelled")
    with pytest.raises(ConflictError):
        jobs.cancel(session, running.id)
    with pytest.raises(NotFoundError):
        jobs.cancel(session, 9999)


def test_cancel_loses_against_a_job_that_just_finished(ctx: Any, session: Any) -> None:
    """The job was read as running, then its worker finished it: 409, and no stray cancel flag."""
    job = jobs.enqueue(session, "train", model_name="m")
    jobs.claim(session, job.id, "w")
    assert jobs.get_job(session, job.id).status == "running"
    with ctx.db.session() as worker_session:
        jobs.finish(worker_session, job.id, status="succeeded")
    with pytest.raises(ConflictError, match="already succeeded"):
        jobs.cancel(session, job.id)
    with ctx.db.session() as fresh:
        assert jobs.get_job(fresh, job.id).cancel_requested is False


def test_finish_and_logs(session: Any) -> None:
    job = jobs.enqueue(session, "train", model_name="m")
    jobs.claim(session, job.id, "w")
    jobs.append_logs(session, job.id, "line 1\n")
    jobs.append_logs(session, job.id, "")
    jobs.append_logs(session, 12345, "ignored")
    done = jobs.finish(session, job.id, status="succeeded", result={"ok": True})
    assert done.progress == 1.0
    assert done.logs == "line 1\n"
    assert done.result == {"ok": True}
    assert jobs.duration_s(done) is not None
    with pytest.raises(ValueError, match="terminal"):
        jobs.finish(session, job.id, status="running")
    assert jobs.set_progress(session, 12345, 0.5) is False


def test_logs_are_trimmed(session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "MAX_LOG_CHARS", 50)
    job = jobs.enqueue(session, "train", model_name="m")
    jobs.append_logs(session, job.id, "a" * 40)
    jobs.append_logs(session, job.id, "b" * 40)
    logs = jobs.get_job(session, job.id).logs
    assert logs.startswith("…[earlier output truncated]")
    assert logs.endswith("b" * 40)


def test_list_and_find_active(session: Any) -> None:
    a = jobs.enqueue(session, "train", model_name="x")
    jobs.enqueue(session, "drift_check", model_name="y")
    jobs.claim(session, a.id, "w")
    items, total = jobs.list_jobs(session, status="running,queued")
    assert total == 2
    items, total = jobs.list_jobs(session, model="x", type="train")
    assert [j.id for j in items] == [a.id]
    assert jobs.find_active(session, "y", ("drift_check",)) is not None
    assert jobs.find_active(session, "y", ("train",)) is None


def test_recover_orphans(session: Any) -> None:
    old = utcnow() - timedelta(minutes=10)
    session.add(WorkerHeartbeat(worker_id="alive", last_seen_at=utcnow()))
    session.add(Job(type="train", status="running", worker_id="dead", started_at=old))
    session.add(Job(type="train", status="running", worker_id="alive", started_at=old))
    session.commit()
    assert jobs.recover_orphans(session, stale_after=timedelta(minutes=2)) == 1
    # The crash is reported like any other failure (alert channels listen for it), and only once.
    assert jobs.recover_orphans(session, stale_after=timedelta(minutes=2)) == 0
    events = session.query(Event).filter_by(type="job.failed").all()
    assert [(e.severity, e.message) for e in events] == [
        ("error", "Worker stopped while running this job")
    ]
    statuses = sorted(j.status for j in session.query(Job).all())
    assert statuses == ["failed", "running"]
