"""What happens right now (Live page and system map)."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from driftwise.api.schemas.common import Schema
from driftwise.api.schemas.jobs import JobStatus, JobType
from driftwise.api.schemas.models import Event


class LivePoint(Schema):
    ts: datetime = Field(description="Bucket start (UTC).")
    per_second: float
    p50_latency_ms: float | None = Field(description="Null when the bucket is empty.")
    p95_latency_ms: float | None = Field(description="Null when the bucket is empty.")


class LiveTraffic(Schema):
    per_second: float = Field(description="Predictions per second, mean of the last minute.")
    count: int = Field(description="Predictions in the last `window_seconds`.")
    p50_latency_ms: float | None = Field(description="Over `window_seconds`; null without traffic.")
    p95_latency_ms: float | None = Field(description="Over `window_seconds`; null without traffic.")
    window_seconds: int
    bucket_seconds: int
    series: list[LivePoint] = Field(description="Complete buckets only, oldest first.")


class LiveLabels(Schema):
    """Answers that were checked against the truth: the newest `limit` of `window_hours`."""

    count: int
    correct: int
    share: float | None = Field(description="`correct / count`; null when nothing was labelled.")
    window_hours: int
    limit: int


class LivePrediction(Schema):
    id: str
    model_name: str
    model_version: int
    prediction: str
    confidence: float | None = Field(description="Probability of the predicted class.")
    latency_ms: float
    source: str = Field(description="api | ui | simulator")
    created_at: datetime
    label: str | None = None
    correct: bool | None = None


class LiveJob(Schema):
    id: int
    type: JobType
    model_name: str | None = None
    status: JobStatus
    trigger: str
    progress: float = Field(ge=0, le=1)
    created_at: datetime
    started_at: datetime | None = None


class Live(Schema):
    ts: datetime = Field(description="When this snapshot was taken (shared for about a second).")
    traffic: LiveTraffic
    labels: LiveLabels
    predictions: list[LivePrediction] = Field(description="Newest first.")
    events: list[Event] = Field(description="Newest first.")
    jobs: list[LiveJob] = Field(description="Running jobs, then queued ones.")
