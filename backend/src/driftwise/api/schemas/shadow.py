"""Shadow tests: a challenger scores live requests in the background (X-09)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AwareDatetime, Field

from driftwise.api.schemas.common import Schema

ShadowStatus = Literal["running", "stopped", "completed"]
ShadowReason = Literal[
    "passed", "too_few_samples", "too_few_labels", "low_agreement", "accuracy_dropped"
]


class ShadowTestCreate(Schema):
    version: int = Field(ge=1, description="The version to test; not the champion.")
    sample_rate: float = Field(
        default=0.25,
        gt=0,
        le=1,
        description="Share of live prediction requests the version also scores.",
        examples=[0.25],
    )
    max_requests: int | None = Field(
        default=None,
        ge=1,
        le=10_000_000,
        description="Request budget: the test completes after scoring this many requests.",
    )
    ends_at: AwareDatetime | None = Field(
        default=None, description="The test completes at this time (with a time zone)."
    )


class LatencySummary(Schema):
    mean_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


class ShadowStats(Schema):
    samples: int = Field(description="Rows scored by both versions.")
    agreements: int = Field(description="Rows where both predicted the same class.")
    labeled: int = Field(description="Rows with ground truth, the base of both accuracies.")
    champion_correct: int
    shadow_correct: int
    agreement_rate: float | None = Field(default=None, examples=[0.94])
    champion_accuracy: float | None = None
    shadow_accuracy: float | None = None
    accuracy_delta: float | None = Field(
        default=None, description="Shadow accuracy minus champion accuracy on labelled rows."
    )
    champion_latency: LatencySummary
    shadow_latency: LatencySummary


class ShadowCheck(Schema):
    name: Literal["samples", "labels", "agreement", "accuracy_delta"]
    required: float
    actual: float | None = None
    passed: bool


class ShadowVerdict(Schema):
    passed: bool
    reason: ShadowReason = Field(description="Stable code of the first check that failed.")
    message: str
    checks: list[ShadowCheck]


class ShadowRule(Schema):
    """The model policy's shadow requirements (`shadow_min_*`)."""

    min_samples: int
    min_agreement: float
    min_labeled: int
    min_accuracy_delta: float


class ShadowTest(Schema):
    id: int
    model_name: str
    version: int
    champion_version: int | None = Field(description="The champion when the test started.")
    status: ShadowStatus
    sample_rate: float
    max_requests: int | None = None
    ends_at: datetime | None = None
    origin: Literal["manual", "gate"] = Field(
        description="`gate`: training started it for a candidate the gate holds back."
    )
    auto_promote: bool = Field(description="The version is promoted when the test passes.")
    requests_sampled: int = Field(description="Requests the version scored.")
    rows_scored: int
    dropped: int = Field(description="Sampled requests dropped because the scorers were busy.")
    errors: int = Field(description="Sampled requests the version failed to score.")
    last_error: str | None = None
    started_by: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    finished_by: str | None = None
    finish_reason: (
        Literal["manual", "budget", "time", "evidence", "promoted", "replaced", "archived"] | None
    ) = None
    stats: ShadowStats = Field(description="Live comparison over every stored row.")
    verdict: ShadowVerdict = Field(description="The live numbers judged by the current policy.")
    rule: ShadowRule
    required_by_gate: bool = Field(description="The policy requires a passed shadow test.")
    result: dict[str, Any] | None = Field(
        default=None, description="Numbers and verdict frozen when the test ended."
    )


class ShadowRow(Schema):
    prediction_id: str
    created_at: datetime
    features: dict[str, Any]
    champion_version: int
    champion_prediction: str
    champion_probabilities: dict[str, float] | None = None
    champion_latency_ms: float
    shadow_version: int
    shadow_prediction: str
    shadow_probabilities: dict[str, float] | None = None
    shadow_latency_ms: float
    agrees: bool
    label: str | None = None
