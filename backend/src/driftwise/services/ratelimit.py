"""Dependency-free, in-memory rate limiting for login attempts.

:class:`AttemptLimiter` counts *failed* attempts per key (``"<email>|<client ip>"`` for logins) in a
sliding window. Once a key reaches ``max_attempts`` failures inside ``window_seconds`` it is locked
until the oldest of those failures leaves the window; callers answer ``429`` with ``Retry-After``.
A successful login clears the key.

Checking a password takes a while (bcrypt), so :meth:`AttemptLimiter.attempt` also counts attempts
that are still running: at most as many run at once as may still fail, and the rest wait for a
result. Otherwise a burst of parallel guesses would all be checked before the first failure counts.

Design notes:

* The state lives in the API process. With several uvicorn workers each worker counts on its own,
  so the effective limit is ``max_attempts x workers`` — still enough to stop online guessing. Put a
  shared limiter (e.g. at the reverse proxy) in front for stricter guarantees.
* The number of tracked keys is bounded (least recently used keys are dropped first), so an
  attacker spraying random e-mails cannot exhaust memory.
* Keys combine e-mail and client IP, so one attacker cannot lock a user out from every address.
  Behind a reverse proxy, make uvicorn trust the proxy's ``X-Forwarded-For`` header
  (``FORWARDED_ALLOW_IPS``); otherwise every request appears to come from the proxy.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class LockedOutError(Exception):
    """The key has too many recent failures; try again in ``retry_after`` seconds."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(f"locked for {retry_after}s")
        self.retry_after = retry_after


class AttemptLimiter:
    """Sliding-window counter of failed attempts with a temporary lock-out."""

    def __init__(
        self,
        *,
        max_attempts: int,
        window_seconds: float,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if max_keys < 1:
            raise ValueError("max_keys must be at least 1")
        self.max_attempts = max_attempts
        self.window_seconds = float(window_seconds)
        self.max_keys = max_keys
        self._clock = clock
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()
        self._running: Counter[str] = Counter()  # attempts whose outcome is not known yet
        self._lock = threading.Condition()

    @property
    def enabled(self) -> bool:
        return self.max_attempts > 0

    def _prune(self, key: str, now: float) -> deque[float] | None:
        failures = self._failures.get(key)
        if failures is None:
            return None
        horizon = now - self.window_seconds
        while failures and failures[0] <= horizon:
            failures.popleft()
        if not failures:
            del self._failures[key]
            return None
        return failures

    def retry_after(self, key: str) -> int | None:
        """Seconds until ``key`` may try again, or ``None`` when it is not locked."""
        if not self.enabled:
            return None
        with self._lock:
            return self._retry_after(key)

    def _retry_after(self, key: str) -> int | None:
        now = self._clock()
        failures = self._prune(key, now)
        if failures is None or len(failures) < self.max_attempts:
            return None
        # Locked until enough failures age out of the window to drop below the limit.
        unlock_at = failures[len(failures) - self.max_attempts] + self.window_seconds
        return max(1, math.ceil(unlock_at - now))

    @contextmanager
    def attempt(self, key: str, *, failure: type[Exception]) -> Iterator[None]:
        """Run one attempt: raising ``failure`` inside the block counts, success clears the key.

        Raises :class:`LockedOutError` without running the block when the key is locked. Any other
        exception leaves the count unchanged.
        """
        if not self.enabled:
            yield
            return
        with self._lock:
            while (retry_after := self._retry_after(key)) is None:
                if len(self._failures.get(key, ())) + self._running[key] < self.max_attempts:
                    break
                self._lock.wait()
            else:
                raise LockedOutError(retry_after)
            self._running[key] += 1
        try:
            yield
        except failure:
            self.record_failure(key)
            raise
        else:
            self.reset(key)
        finally:
            with self._lock:
                self._running[key] -= 1
                if not self._running[key]:
                    del self._running[key]
                self._lock.notify_all()

    def record_failure(self, key: str) -> None:
        """Count one failed attempt for ``key``."""
        if not self.enabled:
            return
        with self._lock:
            now = self._clock()
            failures = self._prune(key, now)
            if failures is None:
                failures = deque()
                self._failures[key] = failures
            failures.append(now)
            # Never keep more timestamps than needed to decide the lock.
            while len(failures) > self.max_attempts:
                failures.popleft()
            self._failures.move_to_end(key)
            while len(self._failures) > self.max_keys:
                self._failures.popitem(last=False)

    def reset(self, key: str) -> None:
        """Forget the failures of ``key`` (after a successful login)."""
        with self._lock:
            self._failures.pop(key, None)

    def __len__(self) -> int:
        return len(self._failures)


def login_key(email: str, client_ip: str | None) -> str:
    """Limiter key for a login attempt: normalised e-mail plus client address."""
    return f"{email.strip().lower()}|{client_ip or 'unknown'}"


def password_key(email: str, client_ip: str | None) -> str:
    """Limiter key for wrong ``current_password`` answers on ``POST /auth/password``.

    Separate from :func:`login_key` so a typo while changing a password does not count against
    signing in, yet a stolen session cannot guess the current password without limit.
    """
    return "password|" + login_key(email, client_ip)
