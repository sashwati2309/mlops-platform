"""In-memory login attempt limiter (P6-01)."""

from __future__ import annotations

import pytest

from driftwise.services.ratelimit import AttemptLimiter, login_key


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(
    max_attempts: int = 3, window: float = 60.0, **kw: object
) -> tuple[AttemptLimiter, FakeClock]:
    clock = FakeClock()
    return AttemptLimiter(
        max_attempts=max_attempts, window_seconds=window, clock=clock, **kw
    ), clock  # type: ignore[arg-type]


def test_locks_after_max_failures_and_reports_retry_after() -> None:
    limiter, clock = make()
    for _ in range(2):
        limiter.record_failure("k")
        assert limiter.retry_after("k") is None
    limiter.record_failure("k")
    assert limiter.retry_after("k") == 60
    clock.now += 45.5
    assert limiter.retry_after("k") == 15  # rounded up
    clock.now += 14.5
    assert limiter.retry_after("k") is None  # oldest failure left the window


def test_sliding_window_forgets_old_failures() -> None:
    limiter, clock = make()
    limiter.record_failure("k")
    clock.now += 50
    limiter.record_failure("k")
    clock.now += 20  # first failure is now outside the 60 s window
    limiter.record_failure("k")
    assert limiter.retry_after("k") is None
    limiter.record_failure("k")
    assert limiter.retry_after("k") == 40  # unlocks when the failure at t=50 ages out


def test_reset_and_independent_keys() -> None:
    limiter, _ = make(max_attempts=1)
    limiter.record_failure("a")
    assert limiter.retry_after("a") is not None
    assert limiter.retry_after("b") is None
    limiter.reset("a")
    assert limiter.retry_after("a") is None


def test_disabled_limiter_never_locks() -> None:
    limiter, _ = make(max_attempts=0)
    for _ in range(100):
        limiter.record_failure("k")
    assert limiter.retry_after("k") is None
    assert len(limiter) == 0


def test_tracked_keys_are_bounded() -> None:
    limiter, _ = make(max_attempts=2, max_keys=3)
    for i in range(10):
        limiter.record_failure(f"spray-{i}")
    assert len(limiter) == 3
    limiter.record_failure("victim")
    limiter.record_failure("victim")
    assert limiter.retry_after("victim") is not None


def test_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="window"):
        AttemptLimiter(max_attempts=1, window_seconds=0)
    with pytest.raises(ValueError, match="max_keys"):
        AttemptLimiter(max_attempts=1, window_seconds=1, max_keys=0)


def test_login_key_normalises_email() -> None:
    assert login_key(" Admin@Example.COM ", "10.0.0.1") == "admin@example.com|10.0.0.1"
    assert login_key("a@b.c", None) == "a@b.c|unknown"
