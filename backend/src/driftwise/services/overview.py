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


def latency_kpis(session: Session, *, start: datetime, end: datetime) -> tuple[int, float, float]:
    """``(count, mean ms, p95 ms)`` of predictions in ``[start, end]`` (zeros when empty).

    Postgres aggregates in the database (``percentile_cont(0.95) WITHIN GROUP``, the same linear
    interpolation as ``numpy.percentile``); SQLite has no percentile function, so there the
    latencies are fetched and aggregated with numpy (fine at the scale of a dev database).
    """
    window = (Prediction.created_at >= start, Prediction.created_at <= end)
    if session.get_bind().dialect.name == "postgresql":
        count, avg, p95 = session.execute(
            select(
                func.count(),
                func.avg(Prediction.latency_ms),
                func.percentile_cont(0.95).within_group(Prediction.latency_ms),
            ).where(*window)
        ).one()
        if not count:
            return 0, 0.0, 0.0
        return int(count), round(float(avg), 4), round(float(p95), 4)
    latencies = [
        float(v or 0.0) for v in session.scalars(select(Prediction.latency_ms).where(*window))
    ]
    avg_ms, p95_ms = prediction_service.latency_stats(latencies)
    return len(latencies), avg_ms, p95_ms


def kpis(session: Session, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or utcnow()
    day_ago, now = prediction_service.rolling_window(now, 24)
    week_ago = now - timedelta(days=7)

    count, avg, p95 = latency_kpis(session, start=day_ago, end=now)
    correct = func.sum(case((Prediction.label == Prediction.prediction, 1), else_=0))
    n_labeled, n_correct = session.execute(
        select(func.count(), correct).where(
            Prediction.label.is_not(None), Prediction.created_at >= week_ago
        )
    ).one()
    return {
        "models": int(
            session.scalar(
                select(func.count()).select_from(MLModel).where(MLModel.archived_at.is_(None))
            )
            or 0
        ),
        "predictions_24h": count,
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
