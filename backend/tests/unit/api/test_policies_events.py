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


def test_shadow_requirement_is_off_by_default_and_feeds_the_gate(session: Any) -> None:
    from driftwise.core.shadow import ShadowRule

    policy = policies.get_policy(session, "m")
    assert policy.require_shadow is False
    assert policies.promotion_policy(policy).shadow is None
    assert policies.shadow_rule(policy) == ShadowRule(200, 0.9, 0, 0.0)
    policy = policies.update_policy(
        session,
        "m",
        {
            "require_shadow": True,
            "shadow_min_samples": 50,
            "shadow_min_agreement": 0.0,
            "shadow_min_labeled": 20,
            "shadow_min_accuracy_delta": -0.02,
        },
        actor="a",
    )
    assert policies.promotion_policy(policy).shadow == ShadowRule(50, 0.0, 20, -0.02)


def test_shadow_fields_are_range_checked(session: Any) -> None:
    with pytest.raises(ValidationFailedError) as info:
        policies.update_policy(
            session,
            "m",
            {
                "shadow_min_samples": 5,
                "shadow_min_agreement": 1.2,
                "shadow_min_labeled": -1,
                "shadow_min_accuracy_delta": 1.5,
            },
            actor="a",
        )
    assert set(info.value.details["fields"]) == {
        "shadow_min_samples",
        "shadow_min_agreement",
        "shadow_min_labeled",
        "shadow_min_accuracy_delta",
    }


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


def test_accuracy_rule_defaults_and_validation(session: Any) -> None:
    policy = policies.get_policy(session, "m")
    assert policy.accuracy_enabled
    assert (policy.accuracy_floor, policy.accuracy_drop) == (None, 0.05)
    assert (policy.accuracy_window_hours, policy.accuracy_min_labels) == (24, 30)
    assert policy.accuracy_action == "alert"
    with pytest.raises(ValidationFailedError) as info:
        policies.update_policy(
            session,
            "m",
            {"accuracy_floor": 1.5, "accuracy_drop": 0.9, "accuracy_window_hours": 0,
             "accuracy_min_labels": 0, "accuracy_action": "page"},
            actor="a",
        )  # fmt: skip
    assert set(info.value.details["fields"]) == {
        "accuracy_floor",
        "accuracy_drop",
        "accuracy_window_hours",
        "accuracy_min_labels",
        "accuracy_action",
    }


def test_accuracy_floor_and_drop_can_be_cleared_but_not_both(session: Any) -> None:
    policy = policies.update_policy(session, "m", {"accuracy_floor": 0.8}, actor="a")
    assert policy.accuracy_floor == 0.8
    policy = policies.update_policy(session, "m", {"accuracy_drop": None}, actor="a")
    assert policy.accuracy_drop is None  # explicit null clears this field ...
    policy = policies.update_policy(session, "m", {"window_hours": None}, actor="a")
    assert policy.window_hours == 24  # ... while other fields ignore it
    with pytest.raises(ValidationFailedError) as info:
        policies.update_policy(session, "m", {"accuracy_floor": None}, actor="a")
    assert "floor" in info.value.details["fields"]["accuracy_floor"]
    with pytest.raises(ValidationFailedError) as info:
        policies.update_policy(
            session, "m", {"accuracy_floor": None, "accuracy_drop": None}, actor="a"
        )
    assert set(info.value.details["fields"]) == {"accuracy_floor"}
    # Swapping in one update is fine.
    policy = policies.update_policy(
        session, "m", {"accuracy_floor": None, "accuracy_drop": 0.1}, actor="a"
    )
    assert (policy.accuracy_floor, policy.accuracy_drop) == (None, 0.1)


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
