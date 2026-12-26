"""Named mutual exclusion across every process that shares the application database.

The API and the workers are separate processes, so a ``threading.Lock`` cannot keep a manual
promotion out of a training job's promotion decision. :func:`exclusive` can, without extra
infrastructure and without leaving a stale lock behind when a process is killed:

* **Postgres**: a transaction-level advisory lock on a connection of its own; the server releases
  it when that connection ends for any reason.
* **SQLite**: ``BEGIN IMMEDIATE`` on a small lock database next to the application database. The
  operating system releases it with the process. (Locking the application database itself would
  block the holder's own writes, which use another connection.)

The lock is not re-entrant; use :meth:`driftwise.services.context.AppContext.model_lock`, which is.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, text

from driftwise.config import sqlite_path

#: How long a SQLite waiter polls before giving up with ``database is locked``. Holders keep the
#: lock for a few MLflow calls at most, plus re-scoring one champion.
SQLITE_TIMEOUT_S = 300.0


def _digest(name: str) -> bytes:
    return hashlib.sha256(f"driftwise:{name}".encode()).digest()


@contextmanager
def exclusive(url: str, engine: Engine, name: str) -> Iterator[None]:
    """Hold the lock ``name`` for the duration of the block, waiting for it if necessary."""
    if engine.dialect.name == "postgresql":
        key = int.from_bytes(_digest(name)[:8], "big", signed=True)
        with engine.begin() as connection:
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": key})
            yield
        return
    path = sqlite_path(url)
    if path is None:  # in-memory: no other process can share it
        yield
        return
    folder = path.parent / f"{path.name}.locks"
    folder.mkdir(parents=True, exist_ok=True)
    lock_file = sqlite3.connect(
        folder / f"{_digest(name).hex()[:32]}.db", timeout=SQLITE_TIMEOUT_S, isolation_level=None
    )
    try:
        lock_file.execute("BEGIN IMMEDIATE")
        yield
    finally:
        lock_file.close()  # ends the transaction and with it the lock
