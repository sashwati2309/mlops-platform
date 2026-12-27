"""Drift reports and monitoring summaries."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from driftwise.api.schemas.common import Schema
from driftwise.api.schemas.models import DriftStatus


class DriftReportSummary(Schema):
    id: int
    model_name: str
    model_version: int | None = None
    job_id: int | None = None
    created_at: datetime
    window_start: datetime
    window_end: datetime
    n_reference: int
    n_current: int
    dataset_drift: bool
    drift_share: float = Field(ge=0, le=1)
    n_drifted: int
    n_features: int


class FeatureDrift(Schema):
    feature: str
    ks_statistic: float
    p_value: float
    psi: float
    js_distance: float
    drifted: bool
    reference_stats: dict[str, float | None]
    current_stats: dict[str, float | None]
    histogram: dict[str, Any] = Field(
        description="{bin_edges, reference, current} with proportions per bin."
    )


class DriftReport(DriftReportSummary):
    features: list[FeatureDrift]
    prediction_drift: FeatureDrift | None = None
    thresholds: dict[str, float]
    simulated: bool = Field(
        default=False, description="Checked made-up traffic from a demo story, not real traffic."
    )


class DriftCheckRequest(Schema):
    window_hours: int | None = Field(default=None, ge=1, le=2160)
    min_samples: int | None = Field(default=None, ge=2, le=1_000_000)


class TimelinePoint(Schema):
    report_id: int
    created_at: datetime
    drift_share: float
    dataset_drift: bool
    features: dict[str, float] = Field(description="PSI per feature.")


class MonitoringSummary(Schema):
    model_name: str
    display_name: str
    drift_status: DriftStatus
    drift_share: float | None = None
    last_check_at: datetime | None = None
    n_drifted: int | None = None
    n_features: int | None = None
