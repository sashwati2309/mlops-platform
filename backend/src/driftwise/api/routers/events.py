"""Activity / audit log."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from driftwise.api.deps import SessionDep, Viewer
from driftwise.api.schemas.common import Page, error_responses
from driftwise.api.schemas.models import Event
from driftwise.services import events

router = APIRouter()


@router.get(
    "/events",
    response_model=Page[Event],
    tags=["events"],
    summary="Activity log",
    responses=error_responses(401),
)
def list_events(
    _: Viewer,
    session: SessionDep,
    model: str | None = None,
    severity: Annotated[str | None, Query(pattern="^(info|success|warning|error)$")] = None,
    type: Annotated[
        str | None, Query(description="Exact type, or a prefix ending in '.', e.g. `drift.`")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[Event]:
    """Newest-first events, filterable by model, severity and type."""
    items, total = events.list_events(
        session, model=model, severity=severity, type=type, limit=limit, offset=offset
    )
    return Page[Event](items=[Event.model_validate(e) for e in items], total=total)
