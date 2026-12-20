"""Fleet overview."""

from __future__ import annotations

from fastapi import APIRouter

from driftwise.api.deps import CtxDep, SessionDep, Viewer
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.overview import Overview
from driftwise.services import overview as overview_service

router = APIRouter()


@router.get(
    "/overview",
    response_model=Overview,
    tags=["overview"],
    summary="Fleet overview",
    responses=error_responses(401),
)
def get_overview(_: Viewer, ctx: CtxDep, session: SessionDep) -> Overview:
    """KPIs, every model's summary, the latest events and hourly traffic for the last 24 h."""
    return Overview.model_validate(overview_service.overview(ctx, session))
