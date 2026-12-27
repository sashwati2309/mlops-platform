"""Live accuracy checks: alert or retrain when the champion's answers get worse (X-10b).

A check counts the labelled predictions of the **current champion** in the policy's window (by
prediction time) and judges them with :mod:`driftwise.core.quality`. It stores an
:class:`~driftwise.db.models.AccuracyCheck`, emits ``accuracy.dropped`` /
``accuracy.recovered`` only when the model's state changes (the alert channels pick those up),
and, when the policy's action includes a retrain, queues a ``retrain_pipeline`` job with the
trigger ``accuracy`` unless one is active or a retrain finished within the window.

Only the champion's own predictions count, so a newly promoted champion starts with a clean
slate instead of inheriting the mistakes of the version it replaced.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from driftwise.core import quality
from driftwise.db.base import utcnow
from driftwise.db.models import AccuracyCheck, Job, MLModel, Policy, Prediction
from driftwise.errors import ValidationFailedError
from driftwise.services import events, jobs, policies

if TYPE_CHECKING:
    from driftwise.core.registry import ModelVersionInfo
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

FEATURE = "accuracy_alerts"
#: Jobs during which a new accuracy retrain would be wasted work.
RETRAIN_BLOCKERS = ("retrain_pipeline", "train")
#: Retrains that count for the cooldown.
RETRAIN_TRIGGERS = ("drift", "accuracy")


@dataclass(frozen=True)
class AccuracyCheckOutcome:
    """What a check found and did."""

    check: AccuracyCheck
    transition: str | None = None
    retrain_job_id: int | None = None

    def as_result(self) -> dict[str, Any]:
        c = self.check
        return {
            "check_id": c.id,
            "status": c.status,
            "model_version": c.model_version,
            "accuracy": c.accuracy,
            "threshold": c.threshold,
            "baseline": c.baseline,
            "n_labeled": c.n_labeled,
            "transition": self.transition,
            "retrain_job_id": self.retrain_job_id,
        }


def rule_of(policy: Policy, *, min_labels: int | None = None) -> quality.AccuracyRule:
    return quality.AccuracyRule(
        floor=policy.accuracy_floor,
        drop=policy.accuracy_drop,
        min_labels=int(min_labels or policy.accuracy_min_labels),
    )


def champion_of(ctx: AppContext, model_name: str) -> ModelVersionInfo | None:
    """The champion version from the registry, or ``None`` (never trained, or unreachable)."""
    from driftwise.core.registry import CHAMPION

    try:
        return ctx.registry.get_alias(model_name, CHAMPION)
    except Exception:  # an unreachable registry must not fail the check
        logger.warning("Could not read the champion of %s", model_name, exc_info=True)
        return None


def baseline_of(champion: ModelVersionInfo | None) -> float | None:
    value = champion.metrics.get("accuracy") if champion is not None else None
    return float(value) if value is not None and value == value else None  # NaN → None


def count_labels(
    session: Session, model_name: str, version: int, *, start: datetime, end: datetime
) -> tuple[int, int]:
    """``(labelled, right)`` predictions of one version made in ``[start, end]``."""
    correct = func.sum(case((Prediction.label == Prediction.prediction, 1), else_=0))
    total, right = session.execute(
        select(func.count(), correct).where(
            Prediction.model_name == model_name,
            Prediction.model_version == version,
            Prediction.label.is_not(None),
            Prediction.created_at >= start,
            Prediction.created_at <= end,
        )
    ).one()
    return int(total or 0), int(right or 0)


def last_decisive(
    session: Session, model_name: str, *, before_id: int | None = None
) -> AccuracyCheck | None:
    """The newest check that decided the state (``ok`` or ``low``)."""
    query = select(AccuracyCheck).where(
        AccuracyCheck.model_name == model_name, AccuracyCheck.status.in_(quality.DECISIVE)
    )
    if before_id is not None:
        query = query.where(AccuracyCheck.id < before_id)
    return session.scalar(query.order_by(AccuracyCheck.id.desc()).limit(1))


def run_check(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    window_hours: int | None = None,
    min_labels: int | None = None,
    job_id: int | None = None,
    actor: str | None = None,
    allow_retrain: bool = True,
    now: datetime | None = None,
) -> AccuracyCheckOutcome:
    """Check ``model``'s live accuracy now and persist the outcome.

    ``now`` replays a check at an earlier time (demo history): its events are recorded but not
    sent to alert channels.
    """
    policy = policies.get_policy(session, model.name)
    hours = int(window_hours or policy.accuracy_window_hours)
    end = now or utcnow()
    start = end - timedelta(hours=hours)
    rule = rule_of(policy, min_labels=min_labels)

    champion = champion_of(ctx, model.name)
    if champion is None:
        decision = quality.AccuracyDecision("no_champion", 0, 0, None, None, rule.threshold(None))
    else:
        n_labeled, n_correct = count_labels(
            session, model.name, champion.version, start=start, end=end
        )
        decision = quality.decide(
            rule, n_labeled=n_labeled, n_correct=n_correct, baseline=baseline_of(champion)
        )
    check = AccuracyCheck(
        model_name=model.name,
        model_version=champion.version if champion is not None else None,
        job_id=job_id,
        window_start=start,
        window_end=end,
        n_labeled=decision.n_labeled,
        n_correct=decision.n_correct,
        accuracy=decision.accuracy,
        baseline=decision.baseline,
        threshold=decision.threshold,
        status=decision.status,
        created_at=end,
    )
    session.add(check)
    session.flush()
    previous = last_decisive(session, model.name, before_id=check.id)
    change = quality.transition(previous.status if previous else None, decision.status)
    alert, retrain = quality.actions(policy.accuracy_action)
    if change is not None:
        _emit_change(session, model, check, change, hours, alert=alert, actor=actor, replay=now)
    session.commit()
    logger.info(
        "Accuracy check for %s v%s: %s (%s of %d labelled, threshold %s)",
        model.name,
        check.model_version,
        check.status,
        _pct(check.accuracy),
        check.n_labeled,
        _pct(check.threshold),
    )
    retrain_job_id = None
    if check.status == "low" and retrain and allow_retrain:
        retrain_job_id = queue_retrain(session, model, check, policy, actor=actor, now=now)
    return AccuracyCheckOutcome(check, change, retrain_job_id)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _why(check: AccuracyCheck, hours: int) -> str:
    return (
        f"{_pct(check.accuracy)} of {check.n_labeled} labelled predictions of "
        f"v{check.model_version} in the last {hours} h were right"
    )


def _emit_change(
    session: Session,
    model: MLModel,
    check: AccuracyCheck,
    change: str,
    hours: int,
    *,
    alert: bool,
    actor: str | None,
    replay: datetime | None,
) -> None:
    payload = {
        "check_id": check.id,
        "model_version": check.model_version,
        "accuracy": check.accuracy,
        "threshold": check.threshold,
        "baseline": check.baseline,
        "n_labeled": check.n_labeled,
        "window_hours": hours,
    }
    if change == "dropped":
        events.emit(
            session,
            "accuracy.dropped",
            f"Live accuracy fell on {model.display_name}",
            message=f"{_why(check, hours)}, below the threshold of {_pct(check.threshold)}",
            # "warning" reaches channels with the default minimum; a retrain-only policy is
            # recorded without paging anyone.
            severity="warning" if alert else "info",
            model_name=model.name,
            payload=payload,
            actor=actor or "system",
            created_at=replay,
            commit=False,
        )
    else:
        events.emit(
            session,
            "accuracy.recovered",
            f"Live accuracy recovered on {model.display_name}",
            message=f"{_why(check, hours)}, at or above the threshold of {_pct(check.threshold)}",
            severity="success",
            model_name=model.name,
            payload=payload,
            actor=actor or "system",
            created_at=replay,
            commit=False,
        )


def queue_retrain(
    session: Session,
    model: MLModel,
    check: AccuracyCheck,
    policy: Policy,
    *,
    actor: str | None,
    now: datetime | None = None,
) -> int | None:
    """Queue a ``retrain_pipeline`` with the trigger ``accuracy``, unless that would repeat work.

    Skipped while a training or retrain is queued or running, and when a drift or accuracy
    retrain succeeded within the accuracy window (the cooldown): labels of the window were mostly
    given before that retrain, so retraining again would learn nothing new.
    """
    existing = jobs.find_active(session, model.name, RETRAIN_BLOCKERS)
    if existing is not None:
        logger.info("Accuracy is low on %s but job %s is training already", model.name, existing.id)
        return None
    cutoff = (now or utcnow()) - timedelta(hours=policy.accuracy_window_hours)
    recent = session.scalar(
        select(Job.id)
        .where(
            Job.model_name == model.name,
            Job.type == "retrain_pipeline",
            Job.trigger.in_(RETRAIN_TRIGGERS),
            Job.status == "succeeded",
            Job.created_at >= cutoff,
        )
        .limit(1)
    )
    if recent is not None:
        logger.info(
            "Accuracy is low on %s but retrain job %s ran in the last %d h; skipping",
            model.name,
            recent,
            policy.accuracy_window_hours,
        )
        return None
    job = jobs.enqueue(
        session,
        "retrain_pipeline",
        model_name=model.name,
        params={"accuracy_check_id": check.id},
        trigger="accuracy",
        created_by=actor or "system",
        commit=False,
    )
    events.emit(
        session,
        "retrain.triggered",
        f"Retraining triggered for {model.display_name}",
        message=f"Live accuracy {_pct(check.accuracy)} fell below {_pct(check.threshold)}",
        severity="info",
        model_name=model.name,
        payload={"job_id": job.id, "check_id": check.id, "reason": "accuracy"},
        actor=actor or "system",
        created_at=now,
        commit=False,
    )
    session.commit()
    return job.id


# ------------------------------------------------------------------------------ queries
def check_dict(check: AccuracyCheck) -> dict[str, Any]:
    return {
        "id": check.id,
        "model_name": check.model_name,
        "model_version": check.model_version,
        "job_id": check.job_id,
        "created_at": check.created_at,
        "window_start": check.window_start,
        "window_end": check.window_end,
        "n_labeled": check.n_labeled,
        "n_correct": check.n_correct,
        "accuracy": check.accuracy,
        "baseline": check.baseline,
        "threshold": check.threshold,
        "status": check.status,
    }


def list_checks(
    session: Session, model_name: str, *, days: int = 14, now: datetime | None = None
) -> list[AccuracyCheck]:
    """Checks of the last ``days`` days, oldest first."""
    if not 1 <= days <= 365:
        raise ValidationFailedError("days must be between 1 and 365", code="invalid_range")
    since = (now or utcnow()) - timedelta(days=days)
    return list(
        session.scalars(
            select(AccuracyCheck)
            .where(AccuracyCheck.model_name == model_name, AccuracyCheck.created_at >= since)
            .order_by(AccuracyCheck.created_at, AccuracyCheck.id)
        ).all()
    )


def status(ctx: AppContext, session: Session, model: MLModel, *, days: int = 14) -> dict[str, Any]:
    """The model's accuracy state, its rule as it applies now, and recent checks."""
    policy = policies.get_policy(session, model.name)
    checks = list_checks(session, model.name, days=days)
    latest = session.scalar(
        select(AccuracyCheck)
        .where(AccuracyCheck.model_name == model.name)
        .order_by(AccuracyCheck.id.desc())
        .limit(1)
    )
    decisive = last_decisive(session, model.name)
    champion = champion_of(ctx, model.name)
    baseline = baseline_of(champion)
    return {
        "model_name": model.name,
        "state": decisive.status if decisive else "unknown",
        "state_since": _state_since(session, decisive),
        "state_version": decisive.model_version if decisive else None,
        "enabled": policy.accuracy_enabled,
        "action": policy.accuracy_action,
        "floor": policy.accuracy_floor,
        "drop": policy.accuracy_drop,
        "window_hours": policy.accuracy_window_hours,
        "min_labels": policy.accuracy_min_labels,
        "champion_version": champion.version if champion else None,
        "baseline": baseline,
        "threshold": rule_of(policy).threshold(baseline),
        "latest": check_dict(latest) if latest else None,
        "checks": [check_dict(c) for c in checks],
    }


def _state_since(session: Session, decisive: AccuracyCheck | None) -> datetime | None:
    """When the current state began: the first check of the run that ``decisive`` ends."""
    if decisive is None:
        return None
    other = [s for s in quality.DECISIVE if s != decisive.status]
    turn = session.scalar(
        select(func.max(AccuracyCheck.id)).where(
            AccuracyCheck.model_name == decisive.model_name,
            AccuracyCheck.status.in_(other),
            AccuracyCheck.id < decisive.id,
        )
    )
    first = session.scalar(
        select(AccuracyCheck.created_at)
        .where(
            AccuracyCheck.model_name == decisive.model_name,
            AccuracyCheck.status == decisive.status,
            AccuracyCheck.id > (turn or 0),
        )
        .order_by(AccuracyCheck.id)
        .limit(1)
    )
    return first or decisive.created_at
