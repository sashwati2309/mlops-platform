"""Prediction log queries, ground-truth feedback and time-series aggregation.

Aggregations (traffic buckets, latency percentiles, daily live accuracy) are computed in Python over
the raw rows of the requested window. That keeps the SQL portable between SQLite and Postgres and
is fast for the volumes a single Driftwise deployment logs (tens of thousands of rows per day).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import MLModel, Prediction
from driftwise.errors import NotFoundError, ValidationFailedError

if TYPE_CHECKING:
    from driftwise.core.schema import DatasetSchema


# ------------------------------------------------------------------------------ queries
def list_predictions(
    session: Session,
    model_name: str,
    *,
    labeled: bool | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Prediction], int]:
    query = select(Prediction).where(Prediction.model_name == model_name)
    if labeled is True:
        query = query.where(Prediction.label.is_not(None))
    elif labeled is False:
        query = query.where(Prediction.label.is_(None))
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Prediction.created_at.desc(), Prediction.id).limit(limit).offset(offset)
    ).all()
    return list(rows), int(total)


def prediction_dict(row: Prediction) -> dict[str, Any]:
    return {
        "id": row.id,
        "model_name": row.model_name,
        "model_version": row.model_version,
        "features": row.features,
        "prediction": row.prediction,
        "class_index": row.class_index,
        "probabilities": row.probabilities,
        "latency_ms": row.latency_ms,
        "source": row.source,
        "created_at": row.created_at,
        "label": row.label,
        "label_at": row.label_at,
        "correct": None if row.label is None else row.label == row.prediction,
    }


def window_frame(
    session: Session, model_name: str, *, start: datetime, end: datetime | None = None
) -> tuple[pd.DataFrame, list[int]]:
    """Feature frame and predicted class indices of predictions made in ``[start, end]``."""
    query = select(Prediction.features, Prediction.class_index).where(
        Prediction.model_name == model_name, Prediction.created_at >= start
    )
    if end is not None:
        query = query.where(Prediction.created_at <= end)
    rows = session.execute(query.order_by(Prediction.created_at)).all()
    frame = pd.DataFrame([features for features, _ in rows])
    return frame, [int(idx) for _, idx in rows]


def labeled_feedback_frame(session: Session, model: MLModel, schema: DatasetSchema) -> pd.DataFrame:
    """Labelled predictions of a model as ``[features..., target, created_at]``, oldest first."""
    rows = session.execute(
        select(Prediction.features, Prediction.label, Prediction.created_at)
        .where(Prediction.model_name == model.name, Prediction.label.is_not(None))
        .order_by(Prediction.created_at)
    ).all()
    if not rows:
        return pd.DataFrame(columns=[*schema.feature_names, schema.target, "created_at"])
    records = []
    for features, label, created_at in rows:
        record = {name: features.get(name) for name in schema.feature_names}
        record[schema.target] = label
        record["created_at"] = created_at
        records.append(record)
    return pd.DataFrame.from_records(records)


# ----------------------------------------------------------------------------- feedback
def normalize_label(schema: DatasetSchema, label: str | int) -> str:
    """Accept a class name or a class index (int or digit string); return the class name."""
    from driftwise.core.schema import SchemaError

    value: str | int = label
    if isinstance(label, str):
        stripped = label.strip()
        if stripped in schema.class_names:
            return stripped
        value = int(stripped) if stripped.lstrip("-").isdigit() else stripped
    if isinstance(value, bool):
        value = int(value)
    try:
        index = int(schema.encode_labels([value])[0])
    except (SchemaError, ValueError, IndexError) as exc:
        raise ValidationFailedError(
            f"Unknown label {label!r}",
            code="invalid_label",
            details={"label": str(label), "allowed": list(schema.class_names)},
        ) from exc
    return schema.class_names[index]


def label_prediction(
    session: Session, prediction_id: str, label: str | int, schema_for: Any
) -> Prediction:
    """Attach ground truth to one prediction. ``schema_for(model_name)`` resolves the schema."""
    row = session.get(Prediction, prediction_id)
    if row is None:
        raise NotFoundError(f"Prediction {prediction_id} not found")
    row.label = normalize_label(schema_for(row.model_name), label)
    row.label_at = utcnow()
    session.commit()
    return row


def bulk_feedback(
    session: Session,
    model_name: str,
    schema: DatasetSchema,
    items: Sequence[tuple[str, str | int]],
    *,
    labeled_at: datetime | None = None,
) -> int:
    """Label many predictions of one model; unknown ids are reported as a 404 listing them."""
    if not items:
        return 0
    ids = [pid for pid, _ in items]
    rows = {
        row.id: row
        for row in session.scalars(
            select(Prediction).where(Prediction.id.in_(ids), Prediction.model_name == model_name)
        )
    }
    missing = [pid for pid in ids if pid not in rows]
    if missing:
        raise NotFoundError(
            f"{len(missing)} prediction(s) not found for model '{model_name}'",
            details={"missing_ids": missing[:50]},
        )
    stamp = labeled_at or utcnow()
    for pid, label in items:
        rows[pid].label = normalize_label(schema, label)
        rows[pid].label_at = stamp
    session.commit()
    return len(items)


# --------------------------------------------------------------------------- aggregates
def _floor(ts: datetime, bucket: timedelta) -> datetime:
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    seconds = int((ts - epoch).total_seconds())
    step = int(bucket.total_seconds())
    return epoch + timedelta(seconds=seconds - seconds % step)


def _p95(values: Iterable[float]) -> float:
    data = list(values)
    return round(float(np.percentile(data, 95)), 4) if data else 0.0


def latency_stats(values: Sequence[float]) -> tuple[float, float]:
    """``(mean, p95)`` in ms, both 0.0 for an empty window."""
    if not values:
        return 0.0, 0.0
    return round(float(np.mean(values)), 4), _p95(values)


def traffic(
    session: Session,
    *,
    model_name: str | None,
    hours: int = 24,
    bucket_minutes: int = 60,
    now: datetime | None = None,
    class_counts: bool = True,
) -> list[dict[str, Any]]:
    """Request counts and latency per time bucket, oldest first, with empty buckets filled in."""
    if not 1 <= hours <= 24 * 90:
        raise ValidationFailedError("hours must be between 1 and 2160", code="invalid_range")
    if not 1 <= bucket_minutes <= 24 * 60:
        raise ValidationFailedError(
            "bucket_minutes must be between 1 and 1440", code="invalid_range"
        )
    if hours * 60 / bucket_minutes > 2000:
        raise ValidationFailedError("Too many buckets; widen bucket_minutes", code="invalid_range")
    end = now or utcnow()
    bucket = timedelta(minutes=bucket_minutes)
    start = _floor(end - timedelta(hours=hours), bucket) + bucket
    query = select(Prediction.created_at, Prediction.latency_ms, Prediction.prediction).where(
        Prediction.created_at >= start, Prediction.created_at <= end
    )
    if model_name:
        query = query.where(Prediction.model_name == model_name)
    latencies: dict[datetime, list[float]] = defaultdict(list)
    classes: dict[datetime, Counter[str]] = defaultdict(Counter)
    for created_at, latency, prediction in session.execute(query):
        key = _floor(created_at, bucket)
        latencies[key].append(float(latency or 0.0))
        classes[key][prediction] += 1

    series = []
    cursor = start
    while cursor <= end:
        values = latencies.get(cursor, [])
        avg, p95 = latency_stats(values)
        point: dict[str, Any] = {
            "ts": cursor,
            "count": len(values),
            "avg_latency_ms": avg,
            "p95_latency_ms": p95,
        }
        if class_counts:
            point["class_counts"] = dict(classes.get(cursor, {}))
        series.append(point)
        cursor += bucket
    return series


def performance(
    session: Session, model_name: str, *, days: int = 14, now: datetime | None = None
) -> list[dict[str, Any]]:
    """Daily live accuracy (by prediction time) from labelled predictions, oldest day first."""
    if not 1 <= days <= 365:
        raise ValidationFailedError("days must be between 1 and 365", code="invalid_range")
    end = now or utcnow()
    first_day = _floor(end, timedelta(days=1)) - timedelta(days=days - 1)
    rows = session.execute(
        select(Prediction.created_at, Prediction.label, Prediction.prediction).where(
            Prediction.model_name == model_name,
            Prediction.label.is_not(None),
            Prediction.created_at >= first_day,
        )
    )
    totals: Counter[datetime] = Counter()
    correct: Counter[datetime] = Counter()
    for created_at, label, prediction in rows:
        day = _floor(created_at, timedelta(days=1))
        totals[day] += 1
        correct[day] += int(label == prediction)
    series = []
    for i in range(days):
        day = first_day + timedelta(days=i)
        n = totals.get(day, 0)
        series.append(
            {
                "ts": day,
                "accuracy": round(correct[day] / n, 4) if n else None,
                "n_labeled": n,
            }
        )
    return series
