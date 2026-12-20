"""Fleet overview."""

from __future__ import annotations

from pydantic import Field

from driftwise.api.schemas.common import Schema
from driftwise.api.schemas.models import Event, ModelSummary
from driftwise.api.schemas.predictions import OverviewTrafficPoint


class Kpis(Schema):
    models: int
    predictions_24h: int
    avg_latency_ms_24h: float
    p95_latency_ms_24h: float
    drift_alerts_7d: int = Field(description="`drift.detected` events in the last 7 days.")
    jobs_running: int
    live_accuracy_7d: float | None = None
    labeled_24h: int


class Overview(Schema):
    kpis: Kpis
    models: list[ModelSummary]
    recent_events: list[Event]
    traffic: list[OverviewTrafficPoint] = Field(description="Hourly traffic, last 24 hours.")
