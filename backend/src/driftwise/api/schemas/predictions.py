"""Serving, predictions, feedback and traffic series."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, StrictInt, StrictStr

from driftwise.api.schemas.common import Schema


class PredictRequest(Schema):
    instances: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=1000,
        description="Feature rows keyed by feature name.",
        examples=[
            [{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}]
        ],
    )
    return_probabilities: bool = True


class PredictionItem(Schema):
    id: str = Field(description="Prediction id; use it to send feedback later.")
    prediction: str = Field(examples=["setosa"])
    class_index: int = Field(examples=[0])
    probabilities: dict[str, float] | None = Field(
        default=None, examples=[{"setosa": 0.98, "versicolor": 0.02, "virginica": 0.0}]
    )


class PredictResponse(Schema):
    model_name: str
    model_version: int
    predictions: list[PredictionItem]
    latency_ms: float = Field(description="Inference time for the whole batch.")


class Prediction(Schema):
    id: str
    model_name: str
    model_version: int
    features: dict[str, float]
    prediction: str
    class_index: int
    probabilities: dict[str, float] | None = None
    latency_ms: float
    source: str = Field(description="api | ui | simulator")
    created_at: datetime
    label: str | None = None
    label_at: datetime | None = None
    correct: bool | None = None


#: A ground-truth label: a class name, or a class index when no class name is a number.
#: Strict types: ``true`` is not silently read as class 1.
Label = StrictStr | StrictInt


class FeedbackRequest(Schema):
    label: Label = Field(
        description="Class name, or class index when the class names are not numbers.",
        examples=["versicolor"],
    )


class FeedbackItem(Schema):
    prediction_id: str
    label: Label


class BulkFeedbackRequest(Schema):
    items: list[FeedbackItem] = Field(min_length=1, max_length=5000)


class BulkFeedbackResponse(Schema):
    updated: int


class TrafficPoint(Schema):
    """One time bucket. The buckets of a series sum to the matching rolling-window KPI."""

    ts: datetime = Field(description="Bucket start (UTC).")
    count: int
    avg_latency_ms: float | None = Field(description="Null when the bucket is empty.")
    p95_latency_ms: float | None = Field(description="Null when the bucket is empty.")
    class_counts: dict[str, int] = Field(default_factory=dict)


class OverviewTrafficPoint(Schema):
    """One hourly bucket of fleet traffic; the buckets sum to `kpis.predictions_24h`."""

    ts: datetime
    count: int
    avg_latency_ms: float | None = Field(description="Null when the bucket is empty.")
    p95_latency_ms: float | None = Field(description="Null when the bucket is empty.")


class PerformancePoint(Schema):
    ts: datetime = Field(description="Day (UTC midnight).")
    accuracy: float | None = Field(description="Null when nothing was labelled that day.")
    n_labeled: int
