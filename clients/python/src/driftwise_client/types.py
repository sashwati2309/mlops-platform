"""Shapes of the answers used most. The API may add fields; see its reference for all of them."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class PredictionItem(TypedDict):
    id: str
    prediction: str
    class_index: int
    probabilities: dict[str, float] | None


class PredictResponse(TypedDict):
    model_name: str
    model_version: int
    predictions: list[PredictionItem]
    latency_ms: float


class VersionRef(TypedDict):
    version: int
    metrics: dict[str, float]
    algorithm: str | None


class ModelSummary(TypedDict):
    name: str
    display_name: str
    description: str
    class_names: list[str]
    champion: VersionRef | None
    challenger: VersionRef | None
    latest_version: int | None
    drift_status: str
    drift_share: float | None
    predictions_24h: int
    live_accuracy: float | None


JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class Job(TypedDict):
    id: int
    type: str
    model_name: str | None
    status: JobStatus
    progress: float
    result: dict[str, Any] | None
    error: str | None
    logs: str
