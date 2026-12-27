"""Per-model automation policies (drift checks, auto-retrain, promotion gate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from driftwise.core.data_checks import DATA_CHECK_POLICIES
from driftwise.core.metrics import METRICS
from driftwise.core.promotion import (
    DEFAULT_GUARDRAIL_METRICS,
    DEFAULT_GUARDRAIL_TOLERANCE,
    Guardrail,
    PromotionPolicy,
)
from driftwise.core.quality import ACTIONS as ACCURACY_ACTIONS
from driftwise.core.shadow import ShadowRule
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
    "accuracy_floor": Range(0.0, 1.0),
    "accuracy_drop": Range(0.0, 0.5),
    "accuracy_window_hours": Range(1, 24 * 90),
    "accuracy_min_labels": Range(1, 1_000_000),
    "shadow_min_samples": Range(10, 1_000_000),
    "shadow_min_agreement": Range(0.0, 1.0),
    "shadow_min_labeled": Range(0, 1_000_000),
    "shadow_min_accuracy_delta": Range(-1.0, 1.0),
}

#: Settings of the optional part ``accuracy_alerts``: changing them needs the part switched on.
ACCURACY_FIELDS = (
    "accuracy_enabled",
    "accuracy_floor",
    "accuracy_drop",
    "accuracy_window_hours",
    "accuracy_min_labels",
    "accuracy_action",
)
#: Fields that an explicit ``null`` clears (every other ``null`` means "keep").
NULLABLE_FIELDS = ("accuracy_floor", "accuracy_drop")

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
    *ACCURACY_FIELDS,
    "data_check_policy",
    "require_shadow",
    "shadow_min_samples",
    "shadow_min_agreement",
    "shadow_min_labeled",
    "shadow_min_accuracy_delta",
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
        accuracy_enabled=True,
        accuracy_floor=None,
        accuracy_drop=0.05,
        accuracy_window_hours=24,
        accuracy_min_labels=30,
        accuracy_action="alert",
        data_check_policy="warn",
        require_shadow=False,
        shadow_min_samples=200,
        shadow_min_agreement=0.9,
        shadow_min_labeled=0,
        shadow_min_accuracy_delta=0.0,
        updated_by=actor,
    )


def shadow_rule(policy: Policy) -> ShadowRule:
    """What a shadow test of this model must show (used by the gate and the comparison panel)."""
    return ShadowRule(
        min_samples=int(policy.shadow_min_samples),
        min_agreement=float(policy.shadow_min_agreement),
        min_labeled=int(policy.shadow_min_labeled),
        min_accuracy_delta=float(policy.shadow_min_accuracy_delta),
    )


def promotion_policy(policy: Policy) -> PromotionPolicy:
    """The core gate for a stored policy: primary metric, required delta, guardrails and, when
    the policy asks for it, a passed shadow test."""
    return PromotionPolicy.for_metric(
        policy.promotion_metric,
        min_delta=policy.promotion_min_delta,
        guardrails=tuple(
            Guardrail.for_metric(metric, policy.guardrail_tolerance)
            for metric in policy.guardrail_metrics or ()
        ),
        shadow=shadow_rule(policy) if policy.require_shadow else None,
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


def validate_changes(changes: dict[str, Any], current: Policy | None = None) -> None:
    """Raise ``ValidationFailedError`` listing every out-of-range field.

    ``current`` is the stored policy, for rules about the result of a partial update.
    """
    problems: dict[str, str] = {}
    for key, value in changes.items():
        if key not in EDITABLE_FIELDS:
            problems[key] = "not an editable policy field"
            continue
        if key in RANGES and value is not None:
            bounds = RANGES[key]
            if not bounds.low <= float(value) <= bounds.high:
                problems[key] = f"must be between {bounds.low:g} and {bounds.high:g}"
        if key == "data_check_policy" and value not in DATA_CHECK_POLICIES:
            problems[key] = f"must be one of {', '.join(DATA_CHECK_POLICIES)}"
        if key == "promotion_metric" and value not in PROMOTION_METRICS:
            problems[key] = f"must be one of {', '.join(PROMOTION_METRICS)}"
        if key == "guardrail_metrics":
            if not isinstance(value, list | tuple) or any(
                m not in PROMOTION_METRICS for m in value
            ):
                problems[key] = f"must be a list drawn from {', '.join(PROMOTION_METRICS)}"
            elif len(set(value)) != len(value):
                problems[key] = "must not repeat a metric"
        if key == "accuracy_action" and value not in ACCURACY_ACTIONS:
            problems[key] = f"must be one of {', '.join(ACCURACY_ACTIONS)}"
    if current is not None and not problems:
        merged = {f: changes.get(f, getattr(current, f)) for f in ACCURACY_FIELDS}
        if merged["accuracy_floor"] is None and merged["accuracy_drop"] is None:
            message = "set an absolute floor, an allowed drop or both"
            problems["accuracy_floor" if "accuracy_floor" in changes else "accuracy_drop"] = message
    if problems:
        raise ValidationFailedError(
            "Invalid policy settings", code="invalid_policy", details={"fields": problems}
        )


def update_policy(
    session: Session, model_name: str, changes: dict[str, Any], *, actor: str | None
) -> Policy:
    """Apply a partial update and emit ``policy.updated``.

    ``None`` keeps a field as it is, except for :data:`NULLABLE_FIELDS`, which it clears.
    """
    changes = {k: v for k, v in changes.items() if v is not None or k in NULLABLE_FIELDS}
    policy = get_policy(session, model_name)
    validate_changes(changes, policy)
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
