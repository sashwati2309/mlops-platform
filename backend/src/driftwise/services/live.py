"""What happens right now: the snapshot behind the Live page and the system map (ADR 0007).

Every query is bounded by a short time window or a row limit and runs on an existing index, so the
cost does not grow with the size of the prediction log. Failed predictions are not stored, so there
is no error share here: Prometheus (``/metrics``) counts failed requests per process.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from driftwise.db.base import epoch_seconds, utcnow
from driftwise.db.models import Event, Job, Prediction
from driftwise.services.models import get_model

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

#: The traffic series: this many seconds back, in buckets of this many seconds.
WINDOW_SECONDS = 300
BUCKET_SECONDS = 5
#: "Predictions per second" is the mean of the last minute.
RATE_SECONDS = 60
#: Labelled answers: the newest ones of the last day.
LABEL_HOURS = 24
LABEL_LIMIT = 1000
FEED_LIMIT = 12
EVENT_LIMIT = 8
JOB_LIMIT = 10


def _percentiles(latencies: np.ndarray) -> tuple[float | None, float | None]:
    if latencies.size == 0:
        return None, None
    p50, p95 = np.percentile(latencies, [50, 95])
    return round(float(p50), 4), round(float(p95), 4)


def _traffic(session: Session, model: str | None, now: datetime) -> dict[str, Any]:
    end = int(now.timestamp())
    # Whole buckets only: a bucket that is still filling would look like a sudden drop.
    series_end = end - end % BUCKET_SECONDS
    series_start = series_end - WINDOW_SECONDS
    query = select(epoch_seconds(Prediction.created_at), Prediction.latency_ms).where(
        Prediction.created_at >= now - timedelta(seconds=WINDOW_SECONDS + BUCKET_SECONDS),
        Prediction.created_at <= now,
    )
    if model:
        query = query.where(Prediction.model_name == model)
    rows = np.array([(s, ms or 0.0) for s, ms in session.execute(query)], dtype=np.float64)
    seconds, latencies = rows.reshape(-1, 2).T

    buckets = (seconds - series_start) // BUCKET_SECONDS
    series = []
    for i in range(WINDOW_SECONDS // BUCKET_SECONDS):
        group = latencies[buckets == i]
        p50, p95 = _percentiles(group)
        series.append(
            {
                "ts": datetime.fromtimestamp(series_start + i * BUCKET_SECONDS, tz=now.tzinfo),
                "per_second": round(group.size / BUCKET_SECONDS, 3),
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
            }
        )
    recent = seconds > end - WINDOW_SECONDS
    p50, p95 = _percentiles(latencies[recent])
    return {
        "per_second": round(int((seconds > end - RATE_SECONDS).sum()) / RATE_SECONDS, 3),
        "count": int(recent.sum()),
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "window_seconds": WINDOW_SECONDS,
        "bucket_seconds": BUCKET_SECONDS,
        "series": series,
    }


def _labels(session: Session, model: str | None, now: datetime) -> dict[str, Any]:
    query = (
        select(Prediction.prediction, Prediction.label)
        .where(Prediction.label_at >= now - timedelta(hours=LABEL_HOURS))
        .order_by(Prediction.label_at.desc())
        .limit(LABEL_LIMIT)
    )
    if model:
        # The expression keeps SQLite off the index on model_name, with which it would read every
        # row of the model instead of the labels of the last day.
        query = query.where(Prediction.model_name.concat("") == model)
    answers = session.execute(query).all()
    correct = sum(prediction == label for prediction, label in answers)
    return {
        "count": len(answers),
        "correct": correct,
        "share": round(correct / len(answers), 4) if answers else None,
        "window_hours": LABEL_HOURS,
        "limit": LABEL_LIMIT,
    }


def _feed(session: Session, model: str | None) -> list[dict[str, Any]]:
    query = (
        select(
            Prediction.id,
            Prediction.model_name,
            Prediction.model_version,
            Prediction.prediction,
            Prediction.probabilities,
            Prediction.latency_ms,
            Prediction.source,
            Prediction.created_at,
            Prediction.label,
        )
        .order_by(Prediction.created_at.desc())
        .limit(FEED_LIMIT)
    )
    if model:
        query = query.where(Prediction.model_name == model)
    feed = []
    for row in session.execute(query).mappings():
        item = dict(row)
        probabilities = item.pop("probabilities") or {}
        item["confidence"] = probabilities.get(item["prediction"])
        item["correct"] = None if item["label"] is None else item["label"] == item["prediction"]
        feed.append(item)
    return feed


def _events(session: Session, model: str | None) -> list[dict[str, Any]]:
    query = select(*Event.__table__.columns).order_by(Event.created_at.desc(), Event.id.desc())
    if model:
        query = query.where(Event.model_name == model)
    return [dict(row) for row in session.execute(query.limit(EVENT_LIMIT)).mappings()]


def _jobs(session: Session, model: str | None) -> list[dict[str, Any]]:
    query = (
        select(
            Job.id,
            Job.type,
            Job.model_name,
            Job.status,
            Job.trigger,
            Job.progress,
            Job.created_at,
            Job.started_at,
        )
        .where(Job.status.in_(("queued", "running")))
        .order_by(Job.status.desc(), Job.created_at, Job.id)  # running before queued
        .limit(JOB_LIMIT)
    )
    if model:
        query = query.where(Job.model_name == model)
    return [dict(row) for row in session.execute(query).mappings()]


def build(session: Session, model: str | None = None, *, now: datetime | None = None) -> Any:
    now = now or utcnow()
    return {
        "ts": now,
        "traffic": _traffic(session, model, now),
        "labels": _labels(session, model, now),
        "predictions": _feed(session, model),
        "events": _events(session, model),
        "jobs": _jobs(session, model),
    }


def snapshot(ctx: AppContext, session: Session, model: str | None = None) -> dict[str, Any]:
    """The current snapshot, shared for a second between everyone who watches."""
    if model:
        get_model(session, model)  # 404 for unknown names, which also bounds the cache
    result: dict[str, Any] = ctx.live_cache.get(model or None, lambda: build(session, model))
    return result
