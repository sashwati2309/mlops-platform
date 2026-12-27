"""Background jobs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, get_args

from pydantic import Field

from driftwise.api.schemas.common import Schema
from driftwise.api.schemas.data_checks import DataCheckReport

#: Jobs that ``POST /jobs`` launches. ``batch_predict`` starts with an upload, ``demo_story`` with
#: ``POST /models/{name}/demo-story``.
LaunchableJobType = Literal[
    "train",
    "drift_check",
    "retrain_pipeline",
    "simulate_traffic",
    "seed_demo",
    "accuracy_check",
    "tune",
]
JobType = LaunchableJobType | Literal["batch_predict", "demo_story"]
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
    data_checks: DataCheckReport | None = Field(
        default=None,
        description="Data checks run before training (feature `data_checks`); also kept when "
        "the job failed on them.",
    )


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


Algorithm = Literal["random_forest", "gradient_boosting", "logistic_regression"]
_ALL_ALGORITHMS: tuple[Algorithm, ...] = get_args(Algorithm)


class TuneParams(Schema):
    """Try every algorithm with several settings, then train and gate the best (`tuning`)."""

    algorithms: list[Algorithm] = Field(
        default_factory=lambda: list(_ALL_ALGORITHMS),
        min_length=1,
        max_length=3,
        description="Algorithms to compare; each starts with its default settings.",
    )
    search: Literal["grid", "random"] = Field(
        default="grid",
        description="`grid`: combinations of a small grid per algorithm (a seeded sample when "
        "there are more than `max_trials`). `random`: values drawn from ranges.",
    )
    max_trials: int = Field(default=4, ge=1, le=20, description="Trials per algorithm.")
    time_budget_s: int = Field(
        default=300,
        ge=10,
        le=3600,
        description="No new trial starts after this many seconds; the final training and the "
        "gate come after it.",
    )
    include_feedback: bool | None = None
    auto_promote: bool | None = None
    seed: int = Field(default=42, description="Same data and seed: same trials, same winner.")


PARAMS_BY_TYPE: dict[str, type[Schema]] = {
    "train": TrainParams,
    "drift_check": DriftCheckParams,
    "retrain_pipeline": RetrainParams,
    "simulate_traffic": SimulateParams,
    "seed_demo": SeedParams,
    "accuracy_check": AccuracyCheckParams,
    "tune": TuneParams,
}
