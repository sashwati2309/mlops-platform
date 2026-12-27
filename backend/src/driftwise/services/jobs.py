"""Database-backed job queue (ADR 0003).

Jobs are rows in ``jobs``. Producers :func:`enqueue` them; workers :func:`claim` them with a
conditional ``UPDATE ... WHERE status = 'queued'`` whose row count tells the caller whether it won
the race — this is atomic on both SQLite and Postgres without ``SELECT ... FOR UPDATE``.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import JOB_TRIGGERS, JOB_TYPES, Job, WorkerHeartbeat
from driftwise.errors import ConflictError, NotFoundError, ValidationFailedError
from driftwise.services import events

ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")
#: Largest log text kept per job; older lines are trimmed from the top.
MAX_LOG_CHARS = 200_000


def enqueue(
    session: Session,
    type: str,
    *,
    model_name: str | None,
    params: dict[str, Any] | None = None,
    trigger: str = "manual",
    created_by: str | None = None,
    commit: bool = True,
) -> Job:
    """Queue a job and return it."""
    if type not in JOB_TYPES:
        raise ValidationFailedError(
            f"Unknown job type '{type}'", code="invalid_job_type", details={"allowed": JOB_TYPES}
        )
    if trigger not in JOB_TRIGGERS:
        raise ValidationFailedError(f"Unknown trigger '{trigger}'", code="invalid_trigger")
    job = Job(
        type=type,
        model_name=model_name,
        params=params or {},
        trigger=trigger,
        status="queued",
        created_by=created_by,
        logs="",
        progress=0.0,
    )
    session.add(job)
    if commit:
        session.commit()
    else:
        session.flush()
    return job


def get_job(session: Session, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise NotFoundError(f"Job {job_id} not found")
    return job


def list_jobs(
    session: Session,
    *,
    model: str | None = None,
    status: str | None = None,
    type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Job], int]:
    query = select(Job)
    if model:
        query = query.where(Job.model_name == model)
    if status:
        query = query.where(Job.status.in_(status.split(",")))
    if type:
        query = query.where(Job.type.in_(type.split(",")))
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Job.created_at.desc(), Job.id.desc()).limit(limit).offset(offset)
    ).all()
    return list(rows), int(total)


def find_active(session: Session, model_name: str | None, types: tuple[str, ...]) -> Job | None:
    """A queued or running job of one of ``types`` for ``model_name`` (oldest first)."""
    return session.scalar(
        select(Job)
        .where(
            Job.model_name == model_name,
            Job.type.in_(types),
            Job.status.in_(ACTIVE_STATUSES),
        )
        .order_by(Job.id)
        .limit(1)
    )


def cancel(session: Session, job_id: int) -> Job:
    """Cancel a queued job immediately; flag a running job for cooperative cancellation."""
    job = get_job(session, job_id)
    values: dict[str, Any] = {"cancel_requested": True}
    if job.status == "queued":
        values |= {"status": "cancelled", "finished_at": utcnow()}
    elif job.status != "running":
        raise ConflictError(f"Job {job_id} is already {job.status}", code="job_finished")
    result = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == job.status)
        .values(**values)
        .execution_options(synchronize_session=False)
    )
    session.commit()
    session.refresh(job)
    if result.rowcount == 0:  # type: ignore[attr-defined]  # claimed or finished in the meantime
        return cancel(session, job_id)
    return job


def claim(session: Session, job_id: int, worker_id: str) -> bool:
    """Atomically move a queued job to ``running``. True only for the worker that won."""
    result = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == "queued")
        .values(status="running", started_at=utcnow(), worker_id=worker_id, progress=0.0)
        .execution_options(synchronize_session=False)
    )
    session.commit()
    session.expire_all()  # cached Job objects must re-read the claimed row
    return bool(result.rowcount)  # type: ignore[attr-defined]


def claim_next(session: Session, worker_id: str, *, batch: int = 5) -> Job | None:
    """Claim the oldest queued job, trying a few candidates if other workers win races."""
    candidates = session.scalars(
        select(Job.id).where(Job.status == "queued").order_by(Job.created_at, Job.id).limit(batch)
    ).all()
    session.rollback()  # end the read so the UPDATE starts a fresh write transaction
    for job_id in candidates:
        if claim(session, job_id, worker_id):
            return get_job(session, job_id)
    return None


def finish(
    session: Session,
    job_id: int,
    *,
    status: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> Job:
    """Mark a job terminal."""
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"not a terminal status: {status}")
    job = get_job(session, job_id)
    job.status = status
    job.result = result
    job.error = error
    job.finished_at = utcnow()
    if status == "succeeded":
        job.progress = 1.0
    session.commit()
    return job


def append_logs(session: Session, job_id: int, text: str) -> None:
    """Append text to a job's log, trimming the oldest output beyond ``MAX_LOG_CHARS``."""
    if not text:
        return
    job = session.get(Job, job_id)
    if job is None:
        return
    combined = (job.logs or "") + text
    if len(combined) > MAX_LOG_CHARS:
        combined = "…[earlier output truncated]\n" + combined[-MAX_LOG_CHARS:]
    job.logs = combined
    session.commit()


def set_progress(session: Session, job_id: int, progress: float) -> bool:
    """Store progress (0..1) and return whether cancellation was requested."""
    job = session.get(Job, job_id)
    if job is None:
        return False
    job.progress = max(0.0, min(1.0, float(progress)))
    session.commit()
    return bool(job.cancel_requested)


def set_partial_result(session: Session, job_id: int, result: dict[str, Any]) -> None:
    """Show what a running job has found so far; :func:`finish` replaces it."""
    session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == "running")
        .values(result=result)
        .execution_options(synchronize_session=False)
    )
    session.commit()


def is_cancel_requested(session: Session, job_id: int) -> bool:
    return bool(session.scalar(select(Job.cancel_requested).where(Job.id == job_id)))


def duration_s(job: Job) -> float | None:
    if job.started_at is None:
        return None
    end = job.finished_at or utcnow()
    return round((end - job.started_at).total_seconds(), 3)


def recover_orphans(
    session: Session, *, stale_after: timedelta, now: datetime | None = None
) -> int:
    """Fail ``running`` jobs whose worker stopped heart-beating (e.g. the process was killed)."""
    now = now or utcnow()
    cutoff = now - stale_after
    live_workers = set(
        session.scalars(
            select(WorkerHeartbeat.worker_id).where(WorkerHeartbeat.last_seen_at >= cutoff)
        ).all()
    )
    orphans = [
        job
        for job in session.scalars(select(Job).where(Job.status == "running")).all()
        if job.worker_id not in live_workers and (job.started_at is None or job.started_at < cutoff)
    ]
    failed = 0
    for job in orphans:
        # Conditional, so that of several workers looking at once only one reports the failure.
        error = "Worker stopped while running this job"
        logs = (job.logs or "") + "\n[driftwise] worker lost; job marked failed\n"
        won = session.execute(
            update(Job)
            .where(Job.id == job.id, Job.status == "running")
            .values(status="failed", error=error, finished_at=now, logs=logs)
        )
        if won.rowcount:  # type: ignore[attr-defined]
            emit_failed(session, job, error)
            failed += 1
        session.commit()
    return failed


def emit_failed(session: Session, job: Job, error: str | None) -> None:
    """Record ``job.failed`` in the caller's transaction (alert channels listen for it)."""
    events.emit(
        session,
        "job.failed",
        f"{job.type.replace('_', ' ').capitalize()} job #{job.id} failed",
        message=(error or "")[:500],
        severity="error",
        model_name=job.model_name,
        payload={"job_id": job.id, "type": job.type},
        actor=job.created_by,
        commit=False,
    )
