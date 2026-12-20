"""Traffic, performance and KPI aggregates (P6-02): exact results on SQLite and Postgres.

The aggregates bucket rows by epoch seconds computed in SQL; these tests pin the semantics with
hand-computed expectations, including rows exactly on bucket boundaries and fractional seconds.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from driftwise.db.models import Prediction
from driftwise.services import overview, predictions

NOW = datetime(2026, 12, 20, 12, 30, 0, tzinfo=UTC)


def _add(session: Any, created_at: datetime, latency: float, **kw: Any) -> None:
    session.add(
        Prediction(
            model_name=kw.get("model", "m"),
            model_version=1,
            features={"x": 1.0},
            prediction=kw.get("prediction", "a"),
            class_index=0,
            probabilities={"a": 1.0},
            latency_ms=latency,
            source="api",
            created_at=created_at,
            label=kw.get("label"),
            label_at=kw.get("label_at"),
        )
    )


@pytest.fixture
def rows(session: Any) -> Any:
    hour = timedelta(hours=1)
    # bucket 11:00-12:00 (boundary row at exactly 11:00:00.000000 belongs here)
    _add(session, datetime(2026, 12, 20, 11, 0, 0, tzinfo=UTC), 1.0, prediction="a")
    _add(session, datetime(2026, 12, 20, 11, 59, 59, 999999, tzinfo=UTC), 3.0, prediction="b")
    _add(session, datetime(2026, 12, 20, 11, 30, 0, 500000, tzinfo=UTC), 2.0, prediction="b")
    # bucket 12:00-13:00 (current, partial)
    _add(session, datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC), 10.0, prediction="a")
    # another model in the same bucket
    _add(session, datetime(2026, 12, 20, 12, 15, tzinfo=UTC), 100.0, model="other")
    # outside the 3 h window
    _add(session, NOW - 5 * hour, 50.0)
    # labelled rows for daily accuracy: two days
    day1 = datetime(2026, 12, 19, 0, 0, 0, tzinfo=UTC)
    _add(session, day1, 1.0, prediction="a", label="a", label_at=NOW - 2 * hour)
    _add(
        session, day1 + timedelta(hours=23, minutes=59, seconds=59), 1.0, prediction="a", label="b"
    )
    _add(session, datetime(2026, 12, 20, 0, 0, 0, tzinfo=UTC), 1.0, prediction="b", label="b")
    session.commit()
    return session


def test_traffic_buckets(rows: Any) -> None:
    series = predictions.traffic(rows, model_name="m", hours=3, bucket_minutes=60, now=NOW)
    assert [p["ts"] for p in series] == [
        datetime(2026, 12, 20, 10, 0, tzinfo=UTC),
        datetime(2026, 12, 20, 11, 0, tzinfo=UTC),
        datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
    ]
    empty, full, current = series
    assert empty == {
        "ts": empty["ts"],
        "count": 0,
        "avg_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "class_counts": {},
    }
    assert full["count"] == 3
    assert full["avg_latency_ms"] == 2.0
    assert full["p95_latency_ms"] == 2.9  # numpy linear interpolation of [1, 2, 3]
    assert full["class_counts"] == {"a": 1, "b": 2}
    assert current["count"] == 1
    assert current["class_counts"] == {"a": 1}


def test_traffic_all_models_without_class_counts(rows: Any) -> None:
    series = predictions.traffic(
        rows, model_name=None, hours=3, bucket_minutes=30, now=NOW, class_counts=False
    )
    by_ts = {p["ts"]: p for p in series}
    assert "class_counts" not in series[0]
    assert by_ts[datetime(2026, 12, 20, 11, 0, tzinfo=UTC)]["count"] == 1
    assert by_ts[datetime(2026, 12, 20, 11, 30, tzinfo=UTC)]["count"] == 2
    noon = by_ts[datetime(2026, 12, 20, 12, 0, tzinfo=UTC)]
    assert noon["count"] == 2
    assert noon["avg_latency_ms"] == 55.0
    assert sum(p["count"] for p in series) == 5


def test_daily_performance(rows: Any) -> None:
    series = predictions.performance(rows, "m", days=3, now=NOW)
    assert [p["ts"].day for p in series] == [18, 19, 20]
    assert series[0] == {"ts": series[0]["ts"], "accuracy": None, "n_labeled": 0}
    assert series[1]["n_labeled"] == 2
    assert series[1]["accuracy"] == 0.5
    assert series[2]["n_labeled"] == 1
    assert series[2]["accuracy"] == 1.0


def test_kpis(rows: Any) -> None:
    kpis = overview.kpis(rows, now=NOW)
    # 24 h since 2026-12-19 12:30: four rows of "m" since 11:00, one of "other", the 07:30 row,
    # 2026-12-19 23:59:59 and 2026-12-20 00:00 (2026-12-19 00:00 is older)
    assert kpis["predictions_24h"] == 8
    assert kpis["labeled_24h"] == 1
    assert kpis["live_accuracy_7d"] == round(2 / 3, 4)
    assert kpis["p95_latency_ms_24h"] > kpis["avg_latency_ms_24h"] > 0
