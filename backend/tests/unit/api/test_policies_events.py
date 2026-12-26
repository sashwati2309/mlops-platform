"""Policies (validation, partial update) and the event log."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from driftwise.db.base import utcnow
from driftwise.errors import NotFoundError, ValidationFailedError
from driftwise.services import events, policies


def test_get_policy_creates_defaults(session: Any) -> None:
    policy = policies.get_policy(session, "m")
    assert policy.enabled
    assert policy.promotion_metric == "accuracy"
    assert policies.find_policy(session, "m").id == policy.id
    with pytest.raises(NotFoundError):
        policies.find_policy(session, "other")


def test_update_policy_validates_ranges(session: Any) -> None:
    with pytest.raises(ValidationFailedError) as info:
        policies.update_policy(
            session,
            "m",
            {"window_hours": 0, "psi_threshold": 99, "promotion_metric": "vibes", "bogus": 1},
            actor="a",
        )
    fields = info.value.details["fields"]
    assert set(fields) == {"window_hours", "psi_threshold", "promotion_metric", "bogus"}


def test_update_policy_emits_event_with_diff(session: Any) -> None:
    policy = policies.update_policy(
        session, "m", {"window_hours": 6, "auto_retrain": False, "enabled": None}, actor="dana"
    )
    assert policy.window_hours == 6
    assert policy.updated_by == "dana"
    items, total = events.list_events(session, type="policy.updated")
    assert total == 1
    assert items[0].payload["changes"]["window_hours"] == {"from": 24, "to": 6}
    policies.update_policy(session, "m", {"window_hours": 6}, actor="dana")
    assert events.list_events(session, type="policy.updated")[1] == 1  # no-op: no new event
    assert [p.model_name for p in policies.list_enabled(session)] == ["m"]


def test_event_filters_and_pagination(session: Any) -> None:
    now = utcnow()
    for i in range(5):
        events.emit(
            session,
            "drift.detected",
            f"d{i}",
            model_name="a",
            severity="warning",
            created_at=now - timedelta(minutes=i),
        )
    events.emit(session, "model.trained", "t", model_name="b")
    items, total = events.list_events(session, model="a", limit=2, offset=1)
    assert total == 5
    assert [e.title for e in items] == ["d1", "d2"]
    assert events.list_events(session, type="drift.")[1] == 5
    assert events.list_events(session, severity="info", model="b")[1] == 1
    since = now - timedelta(minutes=1, seconds=30)
    assert events.list_events(session, model="a", since=since)[1] == 2
