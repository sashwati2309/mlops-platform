"""Live accuracy checks (optional part ``accuracy_alerts``)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema

CheckStatus = Literal["ok", "low", "insufficient_labels", "no_threshold", "no_champion"]
AccuracyAction = Literal["alert", "retrain", "both"]


class AccuracyCheck(Schema):
    """One check of the champion's live accuracy."""

    id: int
    model_name: str
    model_version: int | None = Field(
        default=None, description="The champion whose predictions were counted."
    )
    job_id: int | None = None
    created_at: datetime
    window_start: datetime
    window_end: datetime
    n_labeled: int = Field(description="Labelled predictions of that version in the window.")
    n_correct: int
    accuracy: float | None = Field(default=None, description="Null without labels.")
    baseline: float | None = Field(
        default=None, description="The version's accuracy on its hold-out data."
    )
    threshold: float | None = Field(
        default=None, description="Below this the check is `low`: the stricter rule wins."
    )
    status: CheckStatus = Field(
        description="`ok` and `low` decide the state; `insufficient_labels` (fewer than "
        "`min_labels`), `no_threshold` and `no_champion` leave it as it was."
    )


class AccuracyStatus(Schema):
    """A model's accuracy state, the rule as it applies now, and recent checks."""

    model_name: str
    state: Literal["ok", "low", "unknown"] = Field(
        description="Result of the last check that decided something; `unknown` before that."
    )
    state_since: datetime | None = Field(
        default=None, description="First check of the current state."
    )
    state_version: int | None = Field(
        default=None, description="The champion version the state was measured on."
    )
    enabled: bool = Field(description="The policy's `accuracy_enabled`.")
    action: AccuracyAction
    floor: float | None = None
    drop: float | None = None
    window_hours: int
    min_labels: int
    champion_version: int | None = None
    baseline: float | None = Field(
        default=None, description="Hold-out accuracy of the current champion."
    )
    threshold: float | None = Field(
        default=None, description="The threshold a check of the current champion would use."
    )
    latest: AccuracyCheck | None = None
    checks: list[AccuracyCheck] = Field(description="Checks of the requested days, oldest first.")
