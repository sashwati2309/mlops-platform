"""Lineage of a model or a version (feature ``lineage``)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema

NodeKind = Literal["dataset", "feedback", "job", "run", "version", "predictions", "drift_report"]


class LineageNode(Schema):
    id: str = Field(description="`<kind>:<key>`, stable between calls.", examples=["version:3"])
    kind: NodeKind
    label: str = Field(examples=["v3"])
    timestamp: datetime | None = None
    link: str | None = Field(
        default=None,
        description="Path of the node's page in the console, such as `/jobs/12`.",
        examples=["/models/iris-classifier/versions/3"],
    )
    status: str | None = Field(
        default=None,
        description="Version: champion, challenger, candidate, rejected, archived. Job: its "
        "status. Drift report: drift or no_drift. Dataset: its last data check, or deleted.",
    )
    details: dict[str, Any] = Field(default_factory=dict)


class LineageEdge(Schema):
    source: str
    target: str
    kind: Literal["trained", "logged", "produced", "registered", "served", "checked", "triggered"]


class LineageGraph(Schema):
    """Dataset → job → MLflow run → version → predictions → drift reports (→ retrain job)."""

    model_name: str
    version: int | None = Field(description="The version asked for; null for the whole model.")
    nodes: list[LineageNode]
    edges: list[LineageEdge]
    truncated: bool = Field(description="Only the newest 20 versions are in a model's graph.")
    generated_at: datetime
