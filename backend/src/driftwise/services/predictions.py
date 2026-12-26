"""Prediction log queries, ground-truth feedback and time-series aggregation.

Time buckets are computed in SQL as whole epoch seconds (:class:`~driftwise.db.base.epoch_seconds`,
portable between SQLite and Postgres). Daily accuracy is a ``GROUP BY`` in the database; traffic
needs latency percentiles, so it fetches ``(second, latency, class)`` tuples — plain numbers, no
per-row ``datetime`` objects — and aggregates them with numpy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from driftwise.db.base import epoch_seconds, utcnow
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
    """Return the class name for a label given as a class name or, where the schema allows it,
    a class index (see :meth:`DatasetSchema.encode_labels`). Booleans are never labels."""
    from driftwise.core.schema import SchemaError

    try:
        if isinstance(label, bool):
            raise SchemaError("booleans are not class labels")
        return schema.label_names([label])[0]
    except SchemaError as exc:
        raise ValidationFailedError(
            f"Unknown label {label!r}",
            code="invalid_label",
            details={"label": str(label), "allowed": list(schema.class_names)},
        ) from exc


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
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _floor(ts: datetime, bucket: timedelta) -> datetime:
    seconds = int((ts - _EPOCH).total_seconds())
    step = int(bucket.total_seconds())
    return _EPOCH + timedelta(seconds=seconds - seconds % step)


def _epoch(ts: datetime) -> int:
    return int((ts - _EPOCH).total_seconds())


def _p95(values: Iterable[float]) -> float:
    data = list(values)
    return round(float(np.percentile(data, 95)), 4) if data else 0.0


def latency_stats(values: Sequence[float]) -> tuple[float, float]:
    """``(mean, p95)`` in ms, both 0.0 for an empty window."""
    if len(values) == 0:
        return 0.0, 0.0
    return round(float(np.mean(values)), 4), _p95(values)


def rolling_window(now: datetime, hours: int = 24) -> tuple[datetime, datetime]:
    """``(start, end)`` of the rolling window behind every "last N hours" figure.

    KPIs (``predictions_24h``) and traffic series both count predictions with
    ``start <= created_at <= end``, so a chart's buckets always add up to the KPI next to it.
    """
    return now - timedelta(hours=hours), now


def _bucket_latencies(
    seconds: np.ndarray, latencies: np.ndarray, step: int
) -> dict[int, tuple[int, float | None, float | None]]:
    """``{bucket_start: (count, mean, p95)}`` for rows grouped into ``step``-second buckets."""
    if seconds.size == 0:
        return {}
    keys = seconds - seconds % step
    order = np.argsort(keys, kind="stable")
    keys, latencies = keys[order], latencies[order]
    starts, first, counts = np.unique(keys, return_index=True, return_counts=True)
    out: dict[int, tuple[int, float | None, float | None]] = {}
    for start, index, count in zip(starts, first, counts, strict=True):
        group = latencies[index : index + count]
        out[int(start)] = (
            int(count),
            round(float(group.mean()), 4),
            round(float(np.percentile(group, 95)), 4),
        )
    return out


def traffic(
    session: Session,
    *,
    model_name: str | None,
    hours: int = 24,
    bucket_minutes: int = 60,
    now: datetime | None = None,
    class_counts: bool = True,
) -> list[dict[str, Any]]:
    """Request counts and latency per time bucket, oldest first, with empty buckets filled in.

    The series covers exactly the rolling window ``[now - hours, now]`` (:func:`rolling_window`):
    the first bucket is the one containing ``now - hours`` and only counts predictions from that
    instant on, the last one is the current, still-filling bucket. So ``sum(count)`` equals the
    matching "last N hours" KPI. Empty buckets report ``count: 0`` and ``null`` latencies (there
    is no latency to show, and ``0`` would read as an improvement on a chart).
    """
    if not 1 <= hours <= 24 * 90:
        raise ValidationFailedError("hours must be between 1 and 2160", code="invalid_range")
    if not 1 <= bucket_minutes <= 24 * 60:
        raise ValidationFailedError(
            "bucket_minutes must be between 1 and 1440", code="invalid_range"
        )
    if hours * 60 / bucket_minutes > 2000:
        raise ValidationFailedError("Too many buckets; widen bucket_minutes", code="invalid_range")
    window_start, end = rolling_window(now or utcnow(), hours)
    bucket = timedelta(minutes=bucket_minutes)
    step = int(bucket.total_seconds())
    start = _floor(window_start, bucket)  # first bucket: the one holding the window's start
    columns: list[Any] = [epoch_seconds(Prediction.created_at), Prediction.latency_ms]
    if class_counts:
        columns.append(Prediction.prediction)
    query = select(*columns).where(
        Prediction.created_at >= window_start, Prediction.created_at <= end
    )
    if model_name:
        query = query.where(Prediction.model_name == model_name)
    rows = session.execute(query).all()

    seconds = np.fromiter((row[0] for row in rows), dtype=np.int64, count=len(rows))
    latencies = np.fromiter((row[1] or 0.0 for row in rows), dtype=np.float64, count=len(rows))
    stats = _bucket_latencies(seconds, latencies, step)
    classes: dict[int, Counter[str]] = defaultdict(Counter)
    if class_counts:
        for second, row in zip(seconds.tolist(), rows, strict=True):
            classes[second - second % step][row[2]] += 1

    series = []
    cursor = start
    while cursor <= end:
        key = _epoch(cursor)
        count, avg, p95 = stats.get(key, (0, None, None))
        point: dict[str, Any] = {
            "ts": cursor,
            "count": count,
            "avg_latency_ms": avg,
            "p95_latency_ms": p95,
        }
        if class_counts:
            point["class_counts"] = dict(classes.get(key, {}))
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
    second = epoch_seconds(Prediction.created_at)
    day = (second - second % 86400).label("day")
    rows = session.execute(
        select(
            day,
            func.count(),
            func.sum(case((Prediction.label == Prediction.prediction, 1), else_=0)),
        )
        .where(
            Prediction.model_name == model_name,
            Prediction.label.is_not(None),
            Prediction.created_at >= first_day,
        )
        .group_by(day)
    ).all()
    totals = {int(key): (int(n), int(ok or 0)) for key, n, ok in rows}
    series = []
    for i in range(days):
        ts = first_day + timedelta(days=i)
        n, ok = totals.get(_epoch(ts), (0, 0))
        series.append({"ts": ts, "accuracy": round(ok / n, 4) if n else None, "n_labeled": n})
    return series
