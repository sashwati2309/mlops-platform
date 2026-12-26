"""Drift reports, timelines, fleet monitoring summary and on-demand drift checks."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from driftwise.api.deps import Editor, SessionDep, Viewer
from driftwise.api.routers.jobs import job_out
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.jobs import Job
from driftwise.api.schemas.monitoring import (
    DriftCheckRequest,
    DriftReport,
    DriftReportSummary,
    MonitoringSummary,
    TimelinePoint,
)
from driftwise.services import jobs as job_service
from driftwise.services import models as model_service
from driftwise.services import monitoring

router = APIRouter(tags=["monitoring"])


@router.get(
    "/models/{name}/drift/reports",
    response_model=list[DriftReportSummary],
    summary="Drift reports of a model",
    responses=error_responses(401, 404),
)
def list_reports(
    name: str,
    _: Viewer,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[DriftReportSummary]:
    model = model_service.get_model(session, name)
    return [
        DriftReportSummary.model_validate(monitoring.report_summary(r))
        for r in monitoring.list_reports(session, model.name, limit=limit)
    ]


@router.get(
    "/drift/reports/{report_id}",
    response_model=DriftReport,
    summary="Drift report detail",
    responses=error_responses(401, 404),
)
def get_report(report_id: int, _: Viewer, session: SessionDep) -> DriftReport:
    """Per-feature KS/PSI/JS statistics, summary stats and reference-vs-current histograms."""
    return DriftReport.model_validate(
        monitoring.report_detail(monitoring.get_report(session, report_id))
    )


@router.post(
    "/models/{name}/drift/check",
    response_model=Job,
    status_code=status.HTTP_201_CREATED,
    summary="Run a drift check now",
    responses=error_responses(401, 403, 404, 409, 422),
)
def check_drift(
    name: str, principal: Editor, session: SessionDep, body: DriftCheckRequest | None = None
) -> Job:
    """Queue a `drift_check` job (the worker runs it within a few seconds)."""
    model = model_service.get_active_model(session, name)
    params = body.model_dump(exclude_none=True) if body else {}
    job = job_service.enqueue(
        session,
        "drift_check",
        model_name=model.name,
        params=params,
        trigger="api" if principal.via == "api_key" else "manual",
        created_by=principal.email,
    )
    return job_out(job)


@router.get(
    "/models/{name}/drift/timeline",
    response_model=list[TimelinePoint],
    summary="Drift over time",
    responses=error_responses(401, 404, 422),
)
def timeline(
    name: str,
    _: Viewer,
    session: SessionDep,
    days: Annotated[int, Query(ge=1, le=365)] = 30,
) -> list[TimelinePoint]:
    """One point per report: drift share and PSI per feature (for heatmaps)."""
    model = model_service.get_model(session, name)
    return [
        TimelinePoint.model_validate(p) for p in monitoring.timeline(session, model.name, days=days)
    ]


@router.get(
    "/monitoring/summary",
    response_model=list[MonitoringSummary],
    summary="Fleet drift status",
    responses=error_responses(401),
)
def summary(_: Viewer, session: SessionDep) -> list[MonitoringSummary]:
    return [MonitoringSummary.model_validate(s) for s in monitoring.fleet_summary(session)]
