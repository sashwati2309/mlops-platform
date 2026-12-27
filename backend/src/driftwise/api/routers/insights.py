"""Short notes next to charts and tables: rule-based, or written by the connected AI."""

from __future__ import annotations

from fastapi import APIRouter

from driftwise.api.deps import CtxDep, SessionDep, Viewer, require_feature
from driftwise.api.schemas.ai import Insights
from driftwise.api.schemas.common import error_responses
from driftwise.services.ai import insights

router = APIRouter(prefix="/insights", tags=["ai"], dependencies=[require_feature("ai_insights")])

NOTE = (
    " Labelled `Rule-based` when no AI service is connected (or it cannot answer, see "
    "`fallback_reason`), `AI` otherwise. AI notes only use the numbers that the rules use."
)


@router.get(
    "/overview",
    response_model=Insights,
    summary="Notes for the overview",
    responses=error_responses(401, 403),
)
def overview(_: Viewer, ctx: CtxDep, session: SessionDep) -> Insights:
    return Insights.model_validate(insights.for_overview(ctx, session))


overview.__doc__ = "What needs attention across all models." + NOTE


@router.get(
    "/models/{name}",
    response_model=Insights,
    summary="Notes for a model",
    responses=error_responses(401, 403, 404),
)
def model(name: str, _: Viewer, ctx: CtxDep, session: SessionDep) -> Insights:
    return Insights.model_validate(insights.for_model(ctx, session, name))


model.__doc__ = "Drift, live against offline accuracy, the challenger and traffic." + NOTE


@router.get(
    "/drift-reports/{report_id}",
    response_model=Insights,
    summary="Notes for a drift report",
    responses=error_responses(401, 403, 404),
)
def drift_report(report_id: int, _: Viewer, ctx: CtxDep, session: SessionDep) -> Insights:
    return Insights.model_validate(insights.for_report(ctx, session, report_id))


drift_report.__doc__ = "How many inputs drifted, which most, and how reliable the check is." + NOTE
