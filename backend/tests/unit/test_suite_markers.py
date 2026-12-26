"""Guard: the ``integration`` marker must follow the directory a test lives in.

``pytest -m integration`` and ``pytest -m "not integration"`` are only useful when together they
run every test exactly once. The marker is set by ``tests/integration/conftest.py``; this test
fails if a module ever slips through (or if a unit test gets the marker).
"""

from __future__ import annotations

from pathlib import Path

import pytest

INTEGRATION_DIR = Path(__file__).parents[1] / "integration"


def test_integration_marker_follows_the_directory(request: pytest.FixtureRequest) -> None:
    mismatched = [
        item.nodeid
        for item in request.session.items
        if item.path.is_relative_to(INTEGRATION_DIR)
        != (item.get_closest_marker("integration") is not None)
    ]
    assert mismatched == []
