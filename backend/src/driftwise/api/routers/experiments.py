"""MLflow experiments and runs."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from driftwise.api.deps import CtxDep, SessionDep, Viewer
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.experiments import Experiment, Run, RunDetail
from driftwise.services import experiments
from driftwise.services import models as model_service

router = APIRouter(tags=["experiments"])


@router.get(
    "/experiments",
    response_model=list[Experiment],
    summary="List experiments",
    responses=error_responses(401, 503),
)
def list_experiments(_: Viewer, ctx: CtxDep) -> list[Experiment]:
    return [Experiment.model_validate(e) for e in experiments.list_experiments(ctx)]


@router.get(
    "/runs", response_model=list[Run], summary="List runs", responses=error_responses(401, 404, 503)
)
def list_runs(
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    model: str | None = None,
    experiment_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[Run]:
    """Training runs, newest first, linked to the model version they registered."""
    known = [m.name for m in model_service.list_model_rows(session, archived=None)]
    if model:
        model_service.get_model(session, model)
    return [
        Run.model_validate(r)
        for r in experiments.list_runs(
            ctx, model=model, experiment_id=experiment_id, limit=limit, known_models=known
        )
    ]


@router.get(
    "/runs/{run_id}",
    response_model=RunDetail,
    summary="Run detail",
    responses=error_responses(401, 404, 503),
)
def get_run(run_id: str, _: Viewer, ctx: CtxDep, session: SessionDep) -> RunDetail:
    """Metrics, params, tags, metric history and artifact list."""
    known = [m.name for m in model_service.list_model_rows(session, archived=None)]
    return RunDetail.model_validate(experiments.get_run(ctx, run_id, known_models=known))
