"""Fleet overview (SPEC §7.3): KPIs, model summaries, recent activity and traffic."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Event, Job, MLModel, Prediction
from driftwise.services import events as event_service
from driftwise.services import models as model_service
from driftwise.services import predictions as prediction_service

if TYPE_CHECKING:
    from driftwise.services.context import AppContext


def kpis(session: Session, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or utcnow()
    day_ago = now - timedelta(hours=24)
    week_ago = now - timedelta(days=7)

    latencies = [
        float(v)
        for v in session.scalars(
            select(Prediction.latency_ms).where(Prediction.created_at >= day_ago)
        )
    ]
    avg, p95 = prediction_service.latency_stats(latencies)
    correct = func.sum(case((Prediction.label == Prediction.prediction, 1), else_=0))
    n_labeled, n_correct = session.execute(
        select(func.count(), correct).where(
            Prediction.label.is_not(None), Prediction.created_at >= week_ago
        )
    ).one()
    return {
        "models": int(session.scalar(select(func.count()).select_from(MLModel)) or 0),
        "predictions_24h": len(latencies),
        "avg_latency_ms_24h": avg,
        "p95_latency_ms_24h": p95,
        "drift_alerts_7d": int(
            session.scalar(
                select(func.count())
                .select_from(Event)
                .where(Event.type == "drift.detected", Event.created_at >= week_ago)
            )
            or 0
        ),
        "jobs_running": int(
            session.scalar(select(func.count()).select_from(Job).where(Job.status == "running"))
            or 0
        ),
        "live_accuracy_7d": round(float(n_correct or 0) / n_labeled, 4) if n_labeled else None,
        "labeled_24h": int(
            session.scalar(
                select(func.count())
                .select_from(Prediction)
                .where(Prediction.label_at.is_not(None), Prediction.label_at >= day_ago)
            )
            or 0
        ),
    }


def overview(ctx: AppContext, session: Session) -> dict[str, Any]:
    now = utcnow()
    recent, _ = event_service.list_events(session, limit=10)
    return {
        "kpis": kpis(session, now=now),
        "models": model_service.summarize_many(
            ctx, session, model_service.list_model_rows(session)
        ),
        "recent_events": recent,
        "traffic": prediction_service.traffic(
            session, model_name=None, hours=24, bucket_minutes=60, now=now, class_counts=False
        ),
    }
