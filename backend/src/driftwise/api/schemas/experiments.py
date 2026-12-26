"""MLflow experiments and runs."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from driftwise.api.schemas.common import Schema


class Experiment(Schema):
    id: str
    name: str = Field(examples=["driftwise/iris-classifier"])
    n_runs: int
    last_run_at: datetime | None = None


class Run(Schema):
    run_id: str
    run_name: str | None = None
    experiment_id: str
    experiment_name: str | None = None
    status: str
    start_time: datetime | None = None
    end_time: datetime | None = None
    duration_s: float | None = None
    metrics: dict[str, float]
    params: dict[str, str]
    tags: dict[str, str]
    model_name: str | None = None
    model_version: int | None = None


class MetricPoint(Schema):
    step: int
    value: float
    timestamp: datetime | int | float | None = None


class RunDetail(Run):
    metric_history: dict[str, list[MetricPoint]]
    artifacts: list[str]
