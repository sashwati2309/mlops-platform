"""Alert channel administration: where events are sent and which ones."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import ALERT_KINDS, AlertChannel, AlertDelivery
from driftwise.errors import NotFoundError, ValidationFailedError
from driftwise.services import alerts, events

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

MIN_SEVERITIES = ("info", "warning", "error")
FIELDS = ("name", "kind", "url", "secret", "min_severity", "event_types", "enabled")


def url_hint(url: str) -> str:
    """Enough of a URL to recognise it; the rest of a Slack webhook URL is a credential."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    tail = url[-4:] if len(parts.path) + len(parts.query) > 8 else ""
    return f"{parts.scheme}://{host}{port}/…{tail}"


def to_dict(channel: AlertChannel) -> dict[str, Any]:
    """The public view: never contains the URL or the signing secret."""
    return {
        "id": channel.id,
        "name": channel.name,
        "kind": channel.kind,
        "url_hint": url_hint(channel.url),
        "has_secret": bool(channel.secret),
        "min_severity": channel.min_severity,
        "event_types": list(channel.event_types or []),
        "enabled": channel.enabled,
        "created_by": channel.created_by,
        "created_at": channel.created_at,
        "updated_at": channel.updated_at,
        "last_success_at": channel.last_success_at,
        "last_error": channel.last_error,
        "last_error_at": channel.last_error_at,
    }


def list_channels(session: Session) -> list[AlertChannel]:
    return list(session.scalars(select(AlertChannel).order_by(AlertChannel.id)).all())


def get_channel(session: Session, channel_id: int) -> AlertChannel:
    channel = session.get(AlertChannel, channel_id)
    if channel is None:
        raise NotFoundError(f"Alert channel {channel_id} not found")
    return channel


def _validate(values: dict[str, Any]) -> None:
    problems: dict[str, str] = {}
    if "name" in values and not values["name"].strip():
        problems["name"] = "must not be empty"
    if "kind" in values and values["kind"] not in ALERT_KINDS:
        problems["kind"] = f"must be one of {', '.join(ALERT_KINDS)}"
    if "min_severity" in values and values["min_severity"] not in MIN_SEVERITIES:
        problems["min_severity"] = f"must be one of {', '.join(MIN_SEVERITIES)}"
    if "url" in values and (problem := alerts.url_problem(values["url"])):
        problems["url"] = problem
    unknown = [
        t
        for t in values.get("event_types", ())
        if t not in events.EVENT_TYPES
        and not (t.endswith(".") and any(known.startswith(t) for known in events.EVENT_TYPES))
    ]
    if unknown:
        problems["event_types"] = f"unknown: {', '.join(unknown)}"
    if problems:
        message = "; ".join(f"{field} {text}" for field, text in problems.items())
        raise ValidationFailedError(
            f"Invalid alert channel: {message}",
            code="invalid_alert_channel",
            details={"fields": problems},
        )


def _clean(values: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: v for k, v in values.items() if k in FIELDS and v is not None}
    for key in ("name", "url"):
        if key in cleaned:
            cleaned[key] = cleaned[key].strip()
    if "event_types" in cleaned:
        cleaned["event_types"] = sorted(set(cleaned["event_types"]))
    _validate(cleaned)
    if "secret" in cleaned:
        cleaned["secret"] = cleaned["secret"] or None  # "" removes it
    return cleaned


def _audit(session: Session, action: str, channel: AlertChannel, actor: str, message: str) -> None:
    events.emit(
        session,
        f"alert_channel.{action}",
        f"Alert channel '{channel.name}' {action}",
        message=message,
        payload={"alert_channel_id": channel.id},
        actor=actor,
        commit=False,
    )


def create_channel(session: Session, values: dict[str, Any], *, actor: str) -> AlertChannel:
    channel = AlertChannel(**_clean(values), created_by=actor)
    session.add(channel)
    session.flush()
    _audit(session, "created", channel, actor, f"{channel.kind} · {url_hint(channel.url)}")
    session.commit()
    return channel


def update_channel(
    session: Session, channel_id: int, values: dict[str, Any], *, actor: str
) -> AlertChannel:
    """Apply a partial update; ``None`` leaves a field alone, ``secret=""`` removes the secret."""
    channel = get_channel(session, channel_id)
    changed = [k for k, v in _clean(values).items() if getattr(channel, k) != v]
    for key, value in _clean(values).items():
        setattr(channel, key, value)
    if changed:
        channel.updated_at = utcnow()
        if "url" in changed or "secret" in changed:
            channel.last_error = channel.last_error_at = None  # about the old settings
        if not channel.enabled:  # do not send stale alerts when it is switched on again
            session.execute(
                delete(AlertDelivery).where(
                    AlertDelivery.channel_id == channel.id, AlertDelivery.status == "pending"
                )
            )
        _audit(session, "updated", channel, actor, ", ".join(sorted(changed)))
    session.commit()
    return channel


def delete_channel(session: Session, channel_id: int, *, actor: str) -> None:
    channel = get_channel(session, channel_id)
    _audit(session, "deleted", channel, actor, "")
    session.execute(delete(AlertDelivery).where(AlertDelivery.channel_id == channel.id))
    session.delete(channel)
    session.commit()


def send_test(ctx: AppContext, session: Session, channel_id: int, *, actor: str) -> str | None:
    """Send a sample alert now; returns the error text, or ``None`` when it was accepted."""
    channel = get_channel(session, channel_id)
    session.commit()  # no transaction while waiting for the other side
    now = utcnow()
    sample = {
        "id": 0,
        "type": "alert.test",
        "severity": "info",
        "title": f"Test alert from {ctx.settings.app_name}",
        "message": f"Channel '{channel.name}' works. Sent by {actor}.",
        "model_name": None,
        "payload": {},
        "actor": actor,
        "created_at": now.isoformat(),
    }
    error: str | None = None
    try:
        alerts.send(ctx, channel, sample, delivery_id=f"test-{int(now.timestamp() * 1000)}")
    except alerts.DeliveryError as exc:
        error = str(exc)
    alerts.record_outcome(channel, error, utcnow())
    session.commit()
    return error
