"""What happens right now (ADR 0007: polled, not pushed)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from driftwise.api.deps import CtxDep, SessionDep, Viewer, require_feature
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.live import Live
from driftwise.services import live

router = APIRouter(tags=["overview"])


@router.get(
    "/live",
    response_model=Live,
    summary="What happens right now",
    responses=error_responses(401, 403, 404),
    dependencies=[require_feature("live", "system_map")],
)
def get_live(
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    model: Annotated[str | None, Query(description="Only this model.")] = None,
) -> Live:
    """Traffic of the last five minutes, checked answers, the newest predictions and events, and
    unfinished jobs. Made for polling every two seconds. Failed predictions are not stored, so
    there is no error share. Off only when both the Live page and the system map are off."""
    return Live.model_validate(live.snapshot(ctx, session, model))
