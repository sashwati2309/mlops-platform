"""Drift monitoring: compare a window of production traffic with the model's reference data.

A drift check stores a :class:`~driftwise.db.models.DriftReport`, emits ``drift.detected`` /
``drift.cleared`` only when the model's drift state changes, and — when the model's policy has
``auto_retrain`` on — queues a ``retrain_pipeline`` job unless one is already queued or running.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import DriftReport, Job, MLModel
from driftwise.errors import NotFoundError, ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services import events, jobs, policies
from driftwise.services import models as model_service
from driftwise.services import predictions as prediction_service

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DriftCheckOutcome:
    """What a drift check did. ``report`` is None when the window had too few samples."""

    report: DriftReport | None
    n_current: int
    skipped_reason: str | None = None
    retrain_job_id: int | None = None

    def as_result(self) -> dict[str, Any]:
        if self.report is None:
            return {
                "report_id": None,
                "skipped": True,
                "reason": self.skipped_reason,
                "n_current": self.n_current,
                "dataset_drift": None,
                "drift_share": None,
            }
        return {
            "report_id": self.report.id,
            "skipped": False,
            "dataset_drift": self.report.dataset_drift,
            "drift_share": self.report.drift_share,
            "n_drifted": self.report.n_drifted,
            "n_features": self.report.n_features,
            "n_current": self.report.n_current,
            "retrain_job_id": self.retrain_job_id,
        }


def previous_report(
    session: Session, model_name: str, before_id: int | None = None
) -> DriftReport | None:
    query = select(DriftReport).where(DriftReport.model_name == model_name)
    if before_id is not None:
        query = query.where(DriftReport.id < before_id)
    return session.scalar(query.order_by(DriftReport.id.desc()).limit(1))


def run_drift_check(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    window_hours: int | None = None,
    min_samples: int | None = None,
    job_id: int | None = None,
    actor: str | None = None,
    allow_auto_retrain: bool = True,
    now: datetime | None = None,
    window_start: datetime | None = None,
    simulated: bool = False,
) -> DriftCheckOutcome:
    """Run one drift check for ``model`` and persist the outcome.

    ``simulated`` marks a check over made-up traffic (the demo story): the report and its events
    say so, so nobody takes them for real drift.
    """
    from driftwise.core.drift import DriftThresholds, compute_drift

    policy = policies.get_policy(session, model.name)
    hours = int(window_hours or policy.window_hours)
    needed = max(2, int(min_samples or policy.min_samples))
    end = now or utcnow()
    start = window_start or end - timedelta(hours=hours)
    schema = model_service.schema_of(model)

    current, current_predictions = prediction_service.window_frame(
        session, model.name, start=start, end=end
    )
    if len(current) < needed:
        logger.info(
            "Skipping drift check for %s: %d predictions in the last %dh (need %d)",
            model.name,
            len(current),
            hours,
            needed,
        )
        return DriftCheckOutcome(None, len(current), skipped_reason="insufficient_samples")

    reference = dataset_service.load_reference(ctx, session, model)
    reference_labels: list[int] | None = None
    if schema.target in reference.columns:
        try:
            reference_labels = [
                int(i) for i in schema.encode_labels(reference[schema.target].tolist())
            ]
        except Exception:  # pragma: no cover - reference was validated on creation
            reference_labels = None
    thresholds = DriftThresholds(
        ks_pvalue=policy.ks_pvalue_threshold,
        psi=policy.psi_threshold,
        drift_share=policy.drift_share_threshold,
    )
    logger.info(
        "Comparing %d reference rows with %d production rows for %s",
        len(reference),
        len(current),
        model.name,
    )
    result = compute_drift(
        reference,
        current,
        schema,
        thresholds,
        reference_predictions=reference_labels,
        current_predictions=current_predictions,
    )
    payload = result.to_dict()
    payload["thresholds"] = {
        "ks_pvalue": thresholds.ks_pvalue,
        "psi": thresholds.psi,
        "psi_min_for_ks": thresholds.psi_min_for_ks,
        "drift_share": thresholds.drift_share,
    }
    if simulated:
        payload["simulated"] = True
    champion_version = ctx.serving.cached_version(model.name)
    if champion_version is None:
        try:
            from driftwise.core.registry import CHAMPION

            champion = ctx.registry.get_alias(model.name, CHAMPION)
            champion_version = champion.version if champion else None
        except Exception:  # registry unavailable or model never trained
            champion_version = None
    report = DriftReport(
        model_name=model.name,
        model_version=champion_version,
        job_id=job_id,
        window_start=start,
        window_end=end,
        n_reference=result.n_reference,
        n_current=result.n_current,
        dataset_drift=bool(result.dataset_drift),
        drift_share=float(result.drift_share),
        n_drifted=int(result.n_drifted),
        n_features=int(result.n_features),
        result=payload,
        created_at=end,
    )
    session.add(report)
    session.flush()
    _emit_state_change(session, model, report, actor=actor, replay=now, simulated=simulated)
    session.commit()
    logger.info(
        "Drift check for %s: dataset_drift=%s drift_share=%.2f (%d/%d features)",
        model.name,
        report.dataset_drift,
        report.drift_share,
        report.n_drifted,
        report.n_features,
    )

    retrain_job_id = None
    if report.dataset_drift and policy.auto_retrain and allow_auto_retrain:
        retrain_job_id = queue_retrain(
            session,
            model,
            report,
            actor=actor,
            created_at=end,
            replay=now is not None,
            simulated=simulated,
        )
    return DriftCheckOutcome(report, len(current), retrain_job_id=retrain_job_id)


def _drifted_features(report: DriftReport) -> list[str]:
    return [f["feature"] for f in (report.result or {}).get("features", []) if f.get("drifted")]


def _emit_state_change(
    session: Session,
    model: MLModel,
    report: DriftReport,
    *,
    actor: str | None,
    replay: datetime | None = None,
    simulated: bool = False,
) -> None:
    """``drift.detected`` / ``drift.cleared`` when the state changes.

    Only a replayed check (``replay``, the demo history) passes its time on: an event with an
    explicit time is not sent to alert channels.
    """
    previous = previous_report(session, model.name, before_id=report.id)
    was_drifting = bool(previous and previous.dataset_drift)
    mark = " (simulated)" if simulated else ""
    extra = {"simulated": True} if simulated else {}
    if report.dataset_drift and not was_drifting:
        features = _drifted_features(report)
        events.emit(
            session,
            "drift.detected",
            f"Data drift detected on {model.display_name}{mark}",
            message=f"{report.n_drifted} of {report.n_features} features drifted "
            f"({report.drift_share:.0%}): {', '.join(features[:5])}",
            severity="warning",
            model_name=model.name,
            payload={
                "report_id": report.id,
                "drift_share": report.drift_share,
                "features": features,
                **extra,
            },
            actor=actor or "system",
            created_at=replay,
            commit=False,
        )
    elif was_drifting and not report.dataset_drift:
        events.emit(
            session,
            "drift.cleared",
            f"Drift cleared on {model.display_name}{mark}",
            message=f"Drift share back to {report.drift_share:.0%}",
            severity="success",
            model_name=model.name,
            payload={"report_id": report.id, "drift_share": report.drift_share, **extra},
            actor=actor or "system",
            created_at=replay,
            commit=False,
        )


def queue_retrain(
    session: Session,
    model: MLModel,
    report: DriftReport,
    *,
    actor: str | None,
    created_at: datetime | None = None,
    replay: bool = False,
    simulated: bool = False,
) -> int | None:
    """Queue a drift-triggered ``retrain_pipeline`` unless one is queued, running or recent.

    "Recent" means a drift-triggered retrain succeeded within the policy window: the reference data
    does not change after a retrain, so a persisting shift would otherwise retrain on every check.
    """
    existing = jobs.find_active(session, model.name, ("retrain_pipeline",))
    if existing is not None:
        logger.info("Retrain for %s already queued (job %s)", model.name, existing.id)
        return None
    policy = policies.get_policy(session, model.name)
    cutoff = (created_at or utcnow()) - timedelta(hours=policy.window_hours)
    recent = session.scalar(
        select(Job.id)
        .where(
            Job.model_name == model.name,
            Job.type == "retrain_pipeline",
            Job.trigger == "drift",
            Job.status == "succeeded",
            Job.created_at >= cutoff,
        )
        .limit(1)
    )
    if recent is not None:
        logger.info(
            "Drift persists on %s but a drift retrain (job %s) ran in the last %dh; skipping",
            model.name,
            recent,
            policy.window_hours,
        )
        return None
    job = jobs.enqueue(
        session,
        "retrain_pipeline",
        model_name=model.name,
        params={"drift_report_id": report.id},
        trigger="drift",
        created_by=actor or "system",
        commit=False,
    )
    events.emit(
        session,
        "retrain.triggered",
        f"Retraining triggered for {model.display_name}"
        + (" (simulated drift)" if simulated else ""),
        message=f"Drift share {report.drift_share:.0%} crossed the policy threshold",
        severity="info",
        model_name=model.name,
        payload={"job_id": job.id, "report_id": report.id}
        | ({"simulated": True} if simulated else {}),
        actor=actor or "system",
        created_at=created_at if replay else None,
        commit=False,
    )
    session.commit()
    return job.id


# ------------------------------------------------------------------------------ queries
def get_report(session: Session, report_id: int) -> DriftReport:
    report = session.get(DriftReport, report_id)
    if report is None:
        raise NotFoundError(f"Drift report {report_id} not found")
    return report


def list_reports(session: Session, model_name: str, *, limit: int = 50) -> list[DriftReport]:
    return list(
        session.scalars(
            select(DriftReport)
            .where(DriftReport.model_name == model_name)
            .order_by(DriftReport.created_at.desc(), DriftReport.id.desc())
            .limit(limit)
        ).all()
    )


def report_summary(report: DriftReport) -> dict[str, Any]:
    return {
        "id": report.id,
        "model_name": report.model_name,
        "model_version": report.model_version,
        "job_id": report.job_id,
        "created_at": report.created_at,
        "window_start": report.window_start,
        "window_end": report.window_end,
        "n_reference": report.n_reference,
        "n_current": report.n_current,
        "dataset_drift": report.dataset_drift,
        "drift_share": report.drift_share,
        "n_drifted": report.n_drifted,
        "n_features": report.n_features,
    }


def report_detail(report: DriftReport) -> dict[str, Any]:
    result = report.result or {}
    return report_summary(report) | {
        "features": result.get("features", []),
        "prediction_drift": result.get("prediction_drift"),
        "thresholds": result.get("thresholds", {}),
        "simulated": bool(result.get("simulated", False)),
    }


def timeline(
    session: Session, model_name: str, *, days: int = 30, now: datetime | None = None
) -> list[dict[str, Any]]:
    if not 1 <= days <= 365:
        raise ValidationFailedError("days must be between 1 and 365", code="invalid_range")
    since = (now or utcnow()) - timedelta(days=days)
    # Plain column tuples: no ORM identity map or change tracking for hundreds of reports.
    rows = session.execute(
        select(
            DriftReport.id,
            DriftReport.created_at,
            DriftReport.drift_share,
            DriftReport.dataset_drift,
            DriftReport.result,
        )
        .where(DriftReport.model_name == model_name, DriftReport.created_at >= since)
        .order_by(DriftReport.created_at, DriftReport.id)
    ).all()
    return [
        {
            "report_id": report_id,
            "created_at": created_at,
            "drift_share": drift_share,
            "dataset_drift": dataset_drift,
            "features": {
                f["feature"]: float(f.get("psi") or 0.0) for f in (result or {}).get("features", [])
            },
        }
        for report_id, created_at, drift_share, dataset_drift, result in rows
    ]


def fleet_summary(session: Session) -> list[dict[str, Any]]:
    models = model_service.list_model_rows(session)
    latest = model_service.latest_reports(session)
    out = []
    for model in models:
        state = model_service.drift_state(latest.get(model.name))
        out.append(
            {
                "model_name": model.name,
                "display_name": model.display_name,
                "drift_status": state.status,
                "drift_share": state.drift_share,
                "last_check_at": state.last_check_at,
                "n_drifted": state.n_drifted,
                "n_features": state.n_features,
            }
        )
    return out
