"""Prometheus metrics.

Request/prediction metrics are recorded in-process as events happen. Fleet-level gauges (jobs by
status, latest drift share per model) are refreshed from the database at scrape time, so they are
correct even when jobs run in a separate worker process.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwise.db.models import JOB_STATUSES, DriftReport, Job

_LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

HTTP_REQUESTS = Counter(
    "driftwise_http_requests_total",
    "HTTP requests handled by the API.",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "driftwise_http_request_duration_seconds",
    "HTTP request latency by route.",
    ["method", "route"],
    buckets=_LATENCY_BUCKETS,
)
PREDICTIONS = Counter(
    "driftwise_predictions_total",
    "Predictions served, by model and version.",
    ["model", "version"],
)
PREDICTION_LATENCY = Histogram(
    "driftwise_prediction_latency_seconds",
    "Model inference latency per request (excluding HTTP overhead).",
    ["model"],
    buckets=_LATENCY_BUCKETS,
)
DRIFT_SHARE = Gauge(
    "driftwise_drift_share",
    "Share of drifted features in the latest drift report.",
    ["model"],
)
DATASET_DRIFT = Gauge(
    "driftwise_dataset_drift",
    "1 when the latest drift report flags dataset drift, else 0.",
    ["model"],
)
JOBS = Gauge("driftwise_jobs", "Jobs in the queue by status.", ["status"])
SHADOW_REQUESTS = Counter(
    "driftwise_shadow_requests_total",
    "Live requests offered to a shadow test, by outcome: queued, dropped (queue full), scored "
    "or failed.",
    ["model", "outcome"],
)


def refresh_from_db(session: Session) -> None:
    """Update DB-derived gauges (called by ``GET /metrics``)."""
    counts = dict(session.execute(select(Job.status, func.count()).group_by(Job.status)).all())
    for status in JOB_STATUSES:
        JOBS.labels(status=status).set(counts.get(status, 0))

    latest_ids = select(func.max(DriftReport.id)).group_by(DriftReport.model_name)
    for report in session.scalars(select(DriftReport).where(DriftReport.id.in_(latest_ids))):
        DRIFT_SHARE.labels(model=report.model_name).set(report.drift_share)
        DATASET_DRIFT.labels(model=report.model_name).set(1 if report.dataset_drift else 0)


def render() -> tuple[bytes, str]:
    """Prometheus exposition payload and its content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
