"""The worker loop: heartbeat, claim, execute, record — plus the policy scheduler.

Run it as its own process (``driftwise worker``) or as a daemon thread inside the API
(``RUN_WORKER_IN_PROCESS=true`` / ``driftwise dev``). Several workers can run at once: claims are
atomic, so a job is never executed twice. Run the scheduler in one worker only
(``driftwise worker --no-scheduler`` for the others).
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from driftwise.db.base import utcnow
from driftwise.db.models import WorkerHeartbeat
from driftwise.errors import DriftwiseError
from driftwise.services import alerts, events
from driftwise.services import jobs as job_service
from driftwise.worker import scheduler
from driftwise.worker.context import JobCancelled, JobContext, JobLogHandler, sanitize
from driftwise.worker.handlers import HANDLERS

if TYPE_CHECKING:
    from driftwise.db.models import Job
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

#: How often a worker refreshes its heartbeat while a job blocks its loop.
HEARTBEAT_SECONDS = 10.0
#: How often a worker looks for jobs of dead workers, and how long a silent worker counts as alive.
RECOVER_SECONDS = 60.0
ORPHAN_AFTER = timedelta(minutes=2)


def default_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


class Worker:
    """Polls the queue and runs jobs one at a time."""

    def __init__(
        self,
        ctx: AppContext,
        *,
        worker_id: str | None = None,
        run_scheduler: bool = True,
        poll_seconds: float | None = None,
        log_flush_interval: float = 1.0,
    ) -> None:
        self.ctx = ctx
        self.worker_id = worker_id or default_worker_id()
        self.run_scheduler = run_scheduler
        self.poll_seconds = poll_seconds or ctx.settings.worker_poll_seconds
        self.log_flush_interval = log_flush_interval
        self._stop = threading.Event()
        self._last_tick = 0.0
        self._last_recover: float | None = None
        self._started_at = utcnow()
        self.jobs_run = 0

    # ------------------------------------------------------------------ lifecycle
    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def heartbeat(self, current_job_id: int | None = None) -> None:
        try:
            with self.ctx.db.session() as session:
                beat = session.get(WorkerHeartbeat, self.worker_id)
                if beat is None:
                    beat = WorkerHeartbeat(
                        worker_id=self.worker_id,
                        hostname=socket.gethostname(),
                        pid=os.getpid(),
                        started_at=self._started_at,
                    )
                    session.add(beat)
                beat.last_seen_at = utcnow()
                beat.current_job_id = current_job_id
                session.commit()
        except Exception as exc:  # pragma: no cover - transient DB errors must not kill the loop
            logger.warning("Heartbeat failed: %s", exc)

    def _deregister(self) -> None:
        try:
            with self.ctx.db.session() as session:
                beat = session.get(WorkerHeartbeat, self.worker_id)
                if beat is not None:
                    session.delete(beat)
                    session.commit()
        except Exception:  # pragma: no cover
            logger.debug("Could not remove heartbeat row", exc_info=True)

    def recover(self) -> int:
        """Fail jobs left ``running`` by workers that died."""
        with self.ctx.db.session() as session:
            count = job_service.recover_orphans(session, stale_after=ORPHAN_AFTER)
        if count:
            logger.warning("Marked %d orphaned job(s) as failed", count)
        return count

    def maybe_recover(self) -> int:
        """Run :meth:`recover` at most every ``RECOVER_SECONDS``.

        Once at start-up is not enough: a worker killed seconds ago still has a recent heartbeat
        when its replacement starts, and its job would stay ``running`` and block the scheduler.
        """
        now = time.monotonic()
        if self._last_recover is not None and now - self._last_recover < RECOVER_SECONDS:
            return 0
        self._last_recover = now
        return self.recover()

    @contextmanager
    def _keep_alive(self, job_id: int) -> Iterator[None]:
        """Refresh the heartbeat in the background while a job blocks the loop.

        Otherwise a long job makes a healthy worker look dead: the health check reports it down
        and another worker's :meth:`recover` fails its job.
        """
        done = threading.Event()

        def beat() -> None:
            while not done.wait(HEARTBEAT_SECONDS):
                self.heartbeat(job_id)

        thread = threading.Thread(target=beat, name=f"job-{job_id}-heartbeat", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(timeout=5)

    def run_forever(self) -> None:
        """Loop until :meth:`stop` is called."""
        logger.info(
            "Worker %s started (poll %.1fs, scheduler %s)",
            self.worker_id,
            self.poll_seconds,
            "on" if self.run_scheduler else "off",
        )
        self.heartbeat()
        # A thread of its own: a training can block this loop for minutes, and alerts are urgent.
        alerting = threading.Thread(
            target=alerts.Dispatcher(self.ctx).run_forever,
            args=(self._stop, self.poll_seconds),
            name="driftwise-alerts",
            daemon=True,
        )
        alerting.start()
        while not self._stop.is_set():
            try:
                self.maybe_recover()
                self.maybe_tick()
                ran = self.run_once()
            except Exception:  # pragma: no cover - never let the loop die
                logger.exception("Worker loop error")
                ran = False
            if not ran:
                self.heartbeat()
                self._stop.wait(self.poll_seconds)
        alerting.join(timeout=alerts.TIMEOUT_S + 1)
        self._deregister()
        logger.info("Worker %s stopped after %d job(s)", self.worker_id, self.jobs_run)

    def maybe_tick(self, *, force: bool = False) -> list[int]:
        if not self.run_scheduler:
            return []
        now = time.monotonic()
        if not force and now - self._last_tick < self.ctx.settings.scheduler_tick_seconds:
            return []
        self._last_tick = now
        with self.ctx.db.session() as session:
            return scheduler.tick(session)

    # ------------------------------------------------------------------ execution
    def run_once(self) -> bool:
        """Claim and run one job. Returns False when the queue was empty."""
        with self.ctx.db.session() as session:
            job = job_service.claim_next(session, self.worker_id)
        if job is None:
            return False
        self.execute(job)
        return True

    def run_until_empty(self, max_jobs: int = 100) -> int:
        """Drain the queue synchronously (used by tests and the CLI)."""
        count = 0
        while count < max_jobs and self.run_once():
            count += 1
        return count

    def execute(self, job: Job) -> str:
        """Run a claimed job and store its terminal state. Returns that status."""
        self.heartbeat(job.id)
        handler = HANDLERS.get(job.type)
        log_handler = JobLogHandler(self.ctx, job.id, flush_interval=self.log_flush_interval)
        driftwise_logger = logging.getLogger("driftwise")
        previous_level = driftwise_logger.level
        if driftwise_logger.getEffectiveLevel() > logging.INFO:
            driftwise_logger.setLevel(logging.INFO)
        driftwise_logger.addHandler(log_handler)
        log_handler.start()
        context = JobContext(self.ctx, job, log_handler)
        status = "failed"
        result: dict[str, Any] | None = None
        error: str | None = None
        started = time.perf_counter()
        try:
            context.logger.info(
                "Job %s (%s) started for %s [trigger=%s, params=%s]",
                job.id,
                job.type,
                job.model_name or "-",
                job.trigger,
                job.params,
            )
            if handler is None:
                raise DriftwiseError(f"No handler for job type '{job.type}'")
            context.check_cancelled()
            with self._keep_alive(job.id):
                result = handler(context)
            status = "succeeded"
            context.logger.info("Job %s succeeded in %.1fs", job.id, time.perf_counter() - started)
        except JobCancelled as exc:
            status = "cancelled"
            error = str(exc)
            context.logger.warning("Job %s cancelled", job.id)
        except Exception as exc:
            status = "failed"
            error = sanitize(
                f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, DriftwiseError)
                else (exc.message)
            )
            context.logger.error("Job %s failed: %s", job.id, error)
            context.log_exception(exc)  # traceback: server log only
        finally:
            driftwise_logger.removeHandler(log_handler)
            driftwise_logger.setLevel(previous_level)
            log_handler.stop()
        with self.ctx.db.session() as session:
            job_service.finish(session, job.id, status=status, result=result, error=error)
            if status == "failed":
                events.emit(
                    session,
                    "job.failed",
                    f"{job.type.replace('_', ' ').capitalize()} job #{job.id} failed",
                    message=(error or "")[:500],
                    severity="error",
                    model_name=job.model_name,
                    payload={"job_id": job.id, "type": job.type},
                    actor=job.created_by,
                )
        self.jobs_run += 1
        self.heartbeat()
        return status


class WorkerThread:
    """Runs a :class:`Worker` in a daemon thread (in-process mode)."""

    def __init__(self, ctx: AppContext, **kwargs: Any) -> None:
        self.worker = Worker(ctx, **kwargs)
        self.thread = threading.Thread(
            target=self.worker.run_forever, name="driftwise-worker", daemon=True
        )

    def start(self) -> None:
        self.thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        self.worker.stop()
        self.thread.join(timeout=timeout)
