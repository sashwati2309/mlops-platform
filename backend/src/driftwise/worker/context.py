"""Per-job execution context: logging capture, progress and cooperative cancellation."""

from __future__ import annotations

import copy
import logging
import re
import sys
import sysconfig
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from driftwise.services import jobs as job_service

if TYPE_CHECKING:
    from driftwise.db.models import Job
    from driftwise.services.context import AppContext

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
#: Not under ``driftwise`` (whose records job logs capture): full tracebacks go to the server log.
_server_logger = logging.getLogger("driftwise_worker.errors")


def _install_prefixes() -> list[str]:
    paths = {sysconfig.get_paths().get(k) for k in ("purelib", "platlib", "stdlib", "platstdlib")}
    paths |= {sys.prefix, sys.base_prefix, sys.exec_prefix}
    return sorted((p for p in paths if p and len(p) > 1), key=len, reverse=True)


_PREFIXES = _install_prefixes()
_PREFIX_RE = re.compile("|".join(re.escape(p) for p in _PREFIXES)) if _PREFIXES else None


def sanitize(text: str) -> str:
    """Replace absolute Python install paths (site-packages, the interpreter) with ``<python>``."""
    return _PREFIX_RE.sub("<python>", text) if _PREFIX_RE is not None else text


class JobCancelled(Exception):  # noqa: N818 - reads naturally at raise sites
    """Raised inside a handler when the job was cancelled by a user."""


class JobLogHandler(logging.Handler):
    """Collects log records emitted by one thread and flushes them into ``jobs.logs``.

    Records are buffered in memory and written by a background flusher (every
    ``flush_interval`` seconds) so handlers never block on the database while they hold a
    transaction, and users can follow logs live in the console.
    """

    def __init__(self, ctx: AppContext, job_id: int, *, flush_interval: float = 1.0) -> None:
        super().__init__(level=logging.INFO)
        self._ctx = ctx
        self._job_id = job_id
        self._thread_id = threading.get_ident()
        self._buffer: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._interval = flush_interval
        self._flusher = threading.Thread(target=self._loop, name=f"job-{job_id}-logs", daemon=True)
        self.setFormatter(logging.Formatter(LOG_FORMAT, "%H:%M:%S"))

    def start(self) -> None:
        self._flusher.start()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread_id:
            return
        # Job logs are visible to every viewer: keep the message, drop any traceback (it names
        # absolute install paths and internals). Server logs still get the full record, since
        # only this copy is stripped.
        visible = copy.copy(record)
        visible.exc_info = visible.exc_text = visible.stack_info = None
        try:
            line = sanitize(self.format(visible))
        except Exception:  # pragma: no cover - formatting must never break a job
            line = sanitize(record.getMessage())
        with self._lock:
            self._buffer.append(line + "\n")

    def write(self, text: str) -> None:
        with self._lock:
            self._buffer.append(text if text.endswith("\n") else text + "\n")

    def flush_now(self) -> None:
        with self._lock:
            pending, self._buffer = "".join(self._buffer), []
        if not pending:
            return
        try:
            with self._ctx.db.session() as session:
                job_service.append_logs(session, self._job_id, pending)
        except Exception:  # pragma: no cover - keep the text for the next attempt
            with self._lock:
                self._buffer.insert(0, pending)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self.flush_now()

    def stop(self) -> None:
        self._stop.set()
        if self._flusher.is_alive():
            self._flusher.join(timeout=5)
        self.flush_now()


class JobContext:
    """Everything a job handler needs."""

    def __init__(self, ctx: AppContext, job: Job, log_handler: JobLogHandler | None = None) -> None:
        self.app = ctx
        self.job_id = job.id
        self.type = job.type
        self.model_name = job.model_name
        self.params: dict[str, Any] = dict(job.params or {})
        self.trigger = job.trigger
        self.created_by = job.created_by or "system"
        self.logger = logging.getLogger(f"driftwise.job.{job.type}")
        self._log_handler = log_handler

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self.app.db.session() as session:
            yield session

    def progress(self, value: float) -> None:
        """Record progress and stop early if a cancel was requested."""
        with self.session() as session:
            cancelled = job_service.set_progress(session, self.job_id, value)
        if cancelled:
            raise JobCancelled(f"Job {self.job_id} was cancelled")

    def check_cancelled(self) -> None:
        with self.session() as session:
            if job_service.is_cancel_requested(session, self.job_id):
                raise JobCancelled(f"Job {self.job_id} was cancelled")

    def log_exception(self, exc: BaseException) -> None:
        """Record a failure: a one-line, path-free summary in the job log, and the full traceback
        in the server log only (``driftwise.worker`` logger, outside the job log)."""
        _server_logger.error(
            "Job %s (%s) failed",
            self.job_id,
            self.type,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        if self._log_handler is not None:
            self._log_handler.write(f"Error: {sanitize(f'{type(exc).__name__}: {exc}')}")
