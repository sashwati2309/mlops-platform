"""System information, health and readiness."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema


class SystemInfo(Schema):
    app_name: str = Field(examples=["Driftwise"])
    version: str = Field(examples=["1.0.0"])
    environment: str = Field(examples=["development"])
    demo_mode: bool
    mlflow_ui_url: str
    object_store_console_url: str
    max_upload_mb: float = Field(
        description="Largest dataset upload accepted (`MAX_UPLOAD_MB`), for client-side checks.",
        examples=[50],
    )


class Feature(Schema):
    """An optional part of Driftwise."""

    key: str = Field(examples=["live"])
    label: str = Field(examples=["Live page"])
    description: str
    enabled: bool
    default: bool
    locked: bool = Field(description="Fixed by the server setting `DRIFTWISE_FEATURES`.")
    updated_at: datetime | None = None
    updated_by: str | None = None


class FeatureUpdate(Schema):
    enabled: bool


class NotebookLink(Schema):
    """Where the optional JupyterLab workspace is (``DRIFTWISE_NOTEBOOK_URL``)."""

    url: str | None = Field(
        description="Opens in a new tab and needs its own token or password; null when not set.",
        examples=["http://127.0.0.1:8888"],
    )


class ComponentHealth(Schema):
    status: Literal["up", "down"]
    latency_ms: float | None = None
    detail: str | None = None


class HealthComponents(Schema):
    database: ComponentHealth
    mlflow: ComponentHealth
    worker: ComponentHealth


class SystemHealth(Schema):
    status: Literal["healthy", "degraded", "down"]
    version: str
    uptime_s: float
    components: HealthComponents


class Liveness(Schema):
    status: Literal["ok"] = "ok"


class Readiness(Schema):
    status: Literal["ready", "not_ready"]
    components: dict[str, ComponentHealth]
