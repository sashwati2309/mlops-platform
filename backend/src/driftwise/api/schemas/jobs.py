"""Background jobs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema

#: Jobs that ``POST /jobs`` launches. ``batch_predict`` starts with an upload instead.
LaunchableJobType = Literal[
    "train", "drift_check", "retrain_pipeline", "simulate_traffic", "seed_demo", "accuracy_check"
]
JobType = LaunchableJobType | Literal["batch_predict"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class Job(Schema):
    """A queued, running or finished background job."""

    id: int
    type: JobType
    model_name: str | None = None
    status: JobStatus
    trigger: str = Field(description="manual | schedule | drift | accuracy | api | seed")
    params: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: str = ""
    progress: float = Field(ge=0, le=1)
    created_by: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_s: float | None = None
    cancel_requested: bool = False


class JobCreate(Schema):
    type: LaunchableJobType
    model_name: str | None = Field(default=None, examples=["iris-classifier"])
    params: dict[str, Any] = Field(
        default_factory=dict,
        examples=[{"n": 300, "drift": 0.6, "drift_features": ["petal_length"]}],
    )


class TrainParams(Schema):
    algorithm: Literal["random_forest", "gradient_boosting", "logistic_regression"] | None = None
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    include_feedback: bool | None = None
    auto_promote: bool | None = None
    seed: int = 42


class DriftCheckParams(Schema):
    window_hours: int | None = Field(default=None, ge=1, le=2160)
    min_samples: int | None = Field(default=None, ge=2, le=1_000_000)


class AccuracyCheckParams(Schema):
    window_hours: int | None = Field(
        default=None, ge=1, le=2160, description="Default: the policy's `accuracy_window_hours`."
    )
    min_labels: int | None = Field(
        default=None, ge=1, le=1_000_000, description="Default: the policy's `accuracy_min_labels`."
    )


class RetrainParams(TrainParams, DriftCheckParams):
    force: bool = False
    drift_report_id: int | None = None


class SimulateParams(Schema):
    n: int = Field(default=200, ge=1, le=100_000)
    drift: float = Field(default=0.0, ge=0.0, le=1.0)
    drift_features: list[str] = Field(default_factory=list)
    label_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    noise: float = Field(default=0.05, ge=0.0, le=0.5)
    seed: int | None = None


class SeedParams(Schema):
    pass


PARAMS_BY_TYPE: dict[str, type[Schema]] = {
    "train": TrainParams,
    "drift_check": DriftCheckParams,
    "retrain_pipeline": RetrainParams,
    "simulate_traffic": SimulateParams,
    "seed_demo": SeedParams,
    "accuracy_check": AccuracyCheckParams,
}
