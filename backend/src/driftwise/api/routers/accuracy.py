"""Live accuracy checks of the champion (optional part ``accuracy_alerts``)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from driftwise.api.deps import CtxDep, SessionDep, Viewer, require_feature
from driftwise.api.schemas.accuracy import AccuracyStatus
from driftwise.api.schemas.common import error_responses
from driftwise.services import accuracy
from driftwise.services import models as model_service

router = APIRouter(
    prefix="/models",
    tags=["monitoring"],
    dependencies=[require_feature(accuracy.FEATURE)],
)


@router.get(
    "/{name}/accuracy",
    response_model=AccuracyStatus,
    summary="Live accuracy state and checks",
    responses=error_responses(401, 403, 404, 422),
)
def get_accuracy(
    name: str,
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    days: Annotated[int, Query(ge=1, le=365, description="Checks of this many days.")] = 14,
) -> AccuracyStatus:
    """Whether the champion's live accuracy is above its threshold, and the checks behind it.

    Checks run on the policy schedule; launch one now with `POST /jobs` and the type
    `accuracy_check`.
    """
    model = model_service.get_model(session, name)
    return AccuracyStatus.model_validate(accuracy.status(ctx, session, model, days=days))
