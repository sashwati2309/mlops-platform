"""The snapshot cache: sharing, expiry and its limit on the work."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from driftwise.services.cache import SnapshotCache


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


def test_values_are_kept_per_key_until_they_expire() -> None:
    clock = Clock()
    cache = SnapshotCache(1.0, clock=clock)
    assert cache.get("a", lambda: 1) == 1
    assert cache.get("a", lambda: 2) == 1
    assert cache.get(None, lambda: 3) == 3
    clock.now += 1.0
    assert cache.get("a", lambda: 2) == 2


def test_a_slow_value_is_kept_ten_times_as_long_as_it_took() -> None:
    clock = Clock()
    cache = SnapshotCache(1.0, clock=clock)

    def slow() -> int:
        clock.now += 0.5
        return 1

    cache.get("a", slow)
    clock.now += 4.9
    assert cache.get("a", lambda: 2) == 1
    clock.now += 0.1
    assert cache.get("a", lambda: 2) == 2


def test_an_error_is_not_kept() -> None:
    cache = SnapshotCache(60.0)
    with pytest.raises(ZeroDivisionError):
        cache.get("a", lambda: 1 // 0)
    assert cache.get("a", lambda: 1) == 1


def test_parallel_callers_compute_once() -> None:
    cache = SnapshotCache(60.0)
    calls: list[int] = []
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: cache.get("a", lambda: calls.append(1)), range(32)))
    assert len(calls) == 1
