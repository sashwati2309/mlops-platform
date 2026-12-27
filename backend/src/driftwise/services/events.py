"""Activity/audit events.

Every meaningful state change (a model trained, promoted or rolled back, drift detected,
a job failing, an API key created ...) is recorded as an :class:`~driftwise.db.models.Event`.
The console's activity feed and the overview read from here.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwise.db.models import Event
from driftwise.services import alerts

logger = logging.getLogger(__name__)

EVENT_TYPES = (
    "model.created",
    "model.trained",
    "model.promoted",
    "model.rejected",
    "model.rolled_back",
    "model.archived",
    "model.restored",
    "model.card_updated",
    "drift.detected",
    "drift.cleared",
    "accuracy.dropped",
    "accuracy.recovered",
    "retrain.triggered",
    "job.failed",
    "dataset.uploaded",
    "policy.updated",
    "api_key.created",
    "api_key.revoked",
    "user.created",
    "user.password_changed",
    "reference.changed",
    "dataset.deleted",
    "alert_channel.created",
    "alert_channel.updated",
    "alert_channel.deleted",
    "feature.changed",
    "ai.settings_changed",
    "ai.disconnected",
    "data_checks.failed",
    "demo.started",
    "shadow.started",
    "shadow.stopped",
    "shadow.completed",
)


def emit(
    session: Session,
    type: str,
    title: str,
    *,
    message: str = "",
    severity: str = "info",
    model_name: str | None = None,
    payload: dict[str, Any] | None = None,
    actor: str | None = None,
    created_at: datetime | None = None,
    commit: bool = True,
) -> Event:
    """Record an event (and commit, unless ``commit=False`` to join the caller's transaction)."""
    event = Event(
        type=type,
        title=title,
        message=message,
        severity=severity,
        model_name=model_name,
        payload=payload or {},
        actor=actor,
    )
    if created_at is not None:
        event.created_at = created_at
    session.add(event)
    if created_at is None:  # replayed history (demo seed) is not news
        alerts.enqueue(session, event)
    if commit:
        session.commit()
    logger.info("event %s: %s", type, title, extra={"event_type": type, "model": model_name})
    return event


def list_events(
    session: Session,
    *,
    model: str | None = None,
    severity: str | None = None,
    type: str | None = None,
    since: datetime | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Event], int]:
    """Newest-first page of events matching the filters, plus the total count."""
    query = select(Event)
    if model:
        query = query.where(Event.model_name == model)
    if severity:
        query = query.where(Event.severity == severity)
    if type:
        # Allow prefix filters such as "drift." or "model.".
        if type.endswith("."):
            # autoescape: '%' and '_' in user input are literals, not LIKE wildcards.
            query = query.where(Event.type.startswith(type, autoescape=True))
        else:
            query = query.where(Event.type == type)
    if since:
        query = query.where(Event.created_at >= since)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Event.created_at.desc(), Event.id.desc()).limit(limit).offset(offset)
    ).all()
    return list(rows), int(total)
