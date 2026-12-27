"""A tiny in-process cache for answers that many consoles ask for at the same moment."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any


class SnapshotCache:
    """Shares one computed value per key between callers for a short time.

    A value is kept for ``ttl_seconds``, or ten times as long as it took to compute if that is
    longer. So however many callers poll, computing takes at most a tenth of the time. Only one
    value is computed at once; the other callers wait for it instead of repeating the work.
    """

    def __init__(self, ttl_seconds: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str | None, tuple[float, Any]] = {}

    def get(self, key: str | None, compute: Callable[[], Any]) -> Any:
        with self._lock:
            started = self._clock()
            expires, value = self._entries.get(key, (started, None))
            if started < expires:
                return value
            value = compute()
            now = self._clock()
            self._entries[key] = (now + max(self.ttl_seconds, 10 * (now - started)), value)
            return value
