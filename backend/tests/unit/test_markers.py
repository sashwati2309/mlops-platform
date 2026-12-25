"""``-m integration`` and ``-m "not integration"`` must split the suite by directory."""

from __future__ import annotations

from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]


def test_integration_marker_follows_the_directory(request: pytest.FixtureRequest) -> None:
    items = request.session.items
    assert items, "no collected items to check"
    for item in items:
        in_integration = (TESTS / "integration") in item.path.resolve().parents
        marked = item.get_closest_marker("integration") is not None
        assert marked == in_integration, item.nodeid
