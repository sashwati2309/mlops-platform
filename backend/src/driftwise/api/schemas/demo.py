"""The demo story: simulated drift that a viewer can follow (X-05)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema

StepKey = Literal["traffic", "check", "retrain", "gate"]
StepState = Literal["waiting", "running", "done", "skipped", "failed"]


class DemoStoryCreate(Schema):
    n: int = Field(
        default=600,
        ge=1,
        le=5000,
        description="Made-up requests to send. Raised to the policy's `min_samples` if lower.",
    )
    drift: float = Field(
        default=0.7,
        ge=0.1,
        le=1.0,
        description="How far the inputs move: the mean shifts by `drift x 2` standard deviations.",
    )
    drift_features: list[str] = Field(
        default_factory=list, description="Inputs to move. Empty: every input."
    )
    retrain: bool = Field(
        default=True,
        description="Queue the retrain even when the policy would not (auto-retrain off, or a "
        "drift retrain ran recently). The approval gate decides as usual.",
    )
    seed: int | None = Field(default=None, description="Makes the traffic repeatable.")


class DemoStoryStep(Schema):
    key: StepKey
    label: str
    state: StepState
    detail: str | None = None
    job_id: int | None = Field(default=None, description="The job that does this step.")


class DemoStory(Schema):
    """A demo story: its job and the retrain it led to, as four steps."""

    job_id: int
    model_name: str
    simulated: Literal[True] = Field(
        default=True, description="Always true: everything the story sends is made up."
    )
    status: Literal["running", "finished", "failed", "cancelled"]
    created_at: datetime
    created_by: str | None = None
    params: dict[str, object]
    steps: list[DemoStoryStep]
    report_id: int | None = Field(default=None, description="The drift report of the check.")
    retrain_job_id: int | None = None
    new_version: int | None = Field(default=None, description="The version the retrain trained.")
    promoted: bool | None = Field(
        default=None, description="Whether the approval gate promoted it; null until it decided."
    )
    cooldown_s: int = Field(description="Seconds until the next story may start for this model.")
