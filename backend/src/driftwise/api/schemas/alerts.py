"""Alert channels: outgoing webhooks for events."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema

Kind = Literal["slack", "webhook"]
MinSeverity = Literal["info", "warning", "error"]

_EVENT_TYPES: list[str] = Field(
    default_factory=list,
    max_length=50,
    description="Event types (`drift.detected`) or groups (`drift.`) to send; empty = all.",
    examples=[["drift.", "job.failed"]],
)


class AlertChannel(Schema):
    """Where alerts go. The URL and the signing secret are write-only."""

    id: int
    name: str = Field(examples=["#ml-alerts"])
    kind: Kind
    url_hint: str = Field(examples=["https://hooks.slack.com/…a1b2"])
    has_secret: bool
    min_severity: MinSeverity
    event_types: list[str]
    enabled: bool
    created_by: str | None = None
    created_at: datetime
    updated_at: datetime
    last_success_at: datetime | None = None
    last_error: str | None = Field(default=None, examples=["HTTP 404"])
    last_error_at: datetime | None = None


class AlertChannelCreate(Schema):
    name: str = Field(min_length=1, max_length=200, examples=["#ml-alerts"])
    kind: Kind = Field(
        default="webhook",
        description="`slack`: Slack-compatible text (also Mattermost, and Discord URLs ending in "
        "`/slack`). `webhook`: Driftwise's JSON.",
    )
    url: str = Field(
        min_length=1, max_length=2000, examples=["https://example.com/hooks/driftwise"]
    )
    secret: str | None = Field(
        default=None, max_length=200, description="Signs each request (HMAC-SHA256)."
    )
    min_severity: MinSeverity = "warning"
    event_types: list[str] = _EVENT_TYPES
    enabled: bool = True


class AlertChannelUpdate(Schema):
    """Fields left out stay as they are; an empty `secret` removes it."""

    name: str | None = Field(default=None, min_length=1, max_length=200)
    kind: Kind | None = None
    url: str | None = Field(default=None, min_length=1, max_length=2000)
    secret: str | None = Field(default=None, max_length=200)
    min_severity: MinSeverity | None = None
    event_types: list[str] | None = Field(default=None, max_length=50)
    enabled: bool | None = None


class AlertTestResult(Schema):
    ok: bool
    error: str | None = Field(default=None, examples=["HTTP 404"])
