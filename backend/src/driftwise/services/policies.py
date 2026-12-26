"""Per-model automation policies (drift checks, auto-retrain, promotion gate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from driftwise.core.metrics import METRICS
from driftwise.core.promotion import (
    DEFAULT_GUARDRAIL_METRICS,
    DEFAULT_GUARDRAIL_TOLERANCE,
    Guardrail,
    PromotionPolicy,
)
from driftwise.db.models import MLModel, Policy
from driftwise.errors import NotFoundError, ValidationFailedError
from driftwise.services import events

#: Metrics the promotion gate (and its guardrails) can compare. Their direction comes from
#: :data:`driftwise.core.metrics.METRIC_DIRECTIONS`, the single source of truth.
PROMOTION_METRICS = METRICS


@dataclass(frozen=True)
class Range:
    low: float
    high: float


#: Inclusive ranges for numeric policy fields (validated here so the CLI and the API agree).
RANGES: dict[str, Range] = {
    "drift_check_interval_minutes": Range(1, 7 * 24 * 60),
    "window_hours": Range(1, 24 * 90),
    "min_samples": Range(2, 1_000_000),
    "drift_share_threshold": Range(0.01, 1.0),
    "ks_pvalue_threshold": Range(0.0001, 0.5),
    "psi_threshold": Range(0.01, 10.0),
    "promotion_min_delta": Range(0.0, 0.5),
    "guardrail_tolerance": Range(0.0, 1.0),
}

EDITABLE_FIELDS = (
    "enabled",
    "drift_check_interval_minutes",
    "window_hours",
    "min_samples",
    "drift_share_threshold",
    "ks_pvalue_threshold",
    "psi_threshold",
    "auto_retrain",
    "auto_promote",
    "promotion_metric",
    "promotion_min_delta",
    "guardrail_metrics",
    "guardrail_tolerance",
    "include_feedback",
)


def default_policy(model_name: str, actor: str | None = None) -> Policy:
    return Policy(
        model_name=model_name,
        enabled=True,
        drift_check_interval_minutes=60,
        window_hours=24,
        min_samples=50,
        drift_share_threshold=0.5,
        ks_pvalue_threshold=0.05,
        psi_threshold=0.2,
        auto_retrain=True,
        auto_promote=True,
        promotion_metric="accuracy",
        promotion_min_delta=0.005,
        guardrail_metrics=list(DEFAULT_GUARDRAIL_METRICS),
        guardrail_tolerance=DEFAULT_GUARDRAIL_TOLERANCE,
        include_feedback=True,
        updated_by=actor,
    )


def promotion_policy(policy: Policy) -> PromotionPolicy:
    """The core gate for a stored policy: primary metric, required delta and guardrails."""
    return PromotionPolicy.for_metric(
        policy.promotion_metric,
        min_delta=policy.promotion_min_delta,
        guardrails=tuple(
            Guardrail.for_metric(metric, policy.guardrail_tolerance)
            for metric in policy.guardrail_metrics or ()
        ),
    )


def get_policy(session: Session, model_name: str) -> Policy:
    """Return the model's policy, creating the default one if it is missing."""
    policy = session.scalar(select(Policy).where(Policy.model_name == model_name))
    if policy is None:
        policy = default_policy(model_name)
        session.add(policy)
        try:
            session.commit()
        except IntegrityError:  # another request or the scheduler created it just now
            session.rollback()
            return find_policy(session, model_name)
    return policy


def find_policy(session: Session, model_name: str) -> Policy:
    policy = session.scalar(select(Policy).where(Policy.model_name == model_name))
    if policy is None:
        raise NotFoundError(f"No policy for model '{model_name}'")
    return policy


def validate_changes(changes: dict[str, Any]) -> None:
    """Raise ``ValidationFailedError`` listing every out-of-range field."""
    problems: dict[str, str] = {}
    for key, value in changes.items():
        if key not in EDITABLE_FIELDS:
            problems[key] = "not an editable policy field"
            continue
        if key in RANGES and value is not None:
            bounds = RANGES[key]
            if not bounds.low <= float(value) <= bounds.high:
                problems[key] = f"must be between {bounds.low:g} and {bounds.high:g}"
        if key == "promotion_metric" and value not in PROMOTION_METRICS:
            problems[key] = f"must be one of {', '.join(PROMOTION_METRICS)}"
        if key == "guardrail_metrics":
            if not isinstance(value, list | tuple) or any(
                m not in PROMOTION_METRICS for m in value
            ):
                problems[key] = f"must be a list drawn from {', '.join(PROMOTION_METRICS)}"
            elif len(set(value)) != len(value):
                problems[key] = "must not repeat a metric"
    if problems:
        raise ValidationFailedError(
            "Invalid policy settings", code="invalid_policy", details={"fields": problems}
        )


def update_policy(
    session: Session, model_name: str, changes: dict[str, Any], *, actor: str | None
) -> Policy:
    """Apply a partial update (``None`` values are ignored) and emit ``policy.updated``."""
    changes = {k: v for k, v in changes.items() if v is not None}
    validate_changes(changes)
    policy = get_policy(session, model_name)
    diff: dict[str, Any] = {}
    for key, value in changes.items():
        if key == "guardrail_metrics":
            value = list(value)
        if getattr(policy, key) != value:
            diff[key] = {"from": getattr(policy, key), "to": value}
            setattr(policy, key, value)
    policy.updated_by = actor
    if diff:
        display = session.scalar(select(MLModel.display_name).where(MLModel.name == model_name))
        events.emit(
            session,
            "policy.updated",
            f"Automation policy updated for {display or model_name}",
            message=", ".join(sorted(diff)),
            model_name=model_name,
            payload={"changes": diff},
            actor=actor,
            commit=False,
        )
    session.commit()
    return policy


def list_enabled(session: Session) -> list[Policy]:
    return list(session.scalars(select(Policy).where(Policy.enabled.is_(True))).all())
