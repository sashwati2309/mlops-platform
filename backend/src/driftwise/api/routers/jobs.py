"""Background jobs: list, launch, inspect (with logs) and cancel."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status
from pydantic import ValidationError

from driftwise.api.deps import Editor, SessionDep, Viewer
from driftwise.api.schemas.common import Page, error_responses
from driftwise.api.schemas.jobs import PARAMS_BY_TYPE, Job, JobCreate
from driftwise.db import models as orm
from driftwise.errors import ValidationFailedError
from driftwise.services import jobs as job_service
from driftwise.services import models as model_service

router = APIRouter(prefix="/jobs", tags=["jobs"])


def job_out(job: orm.Job) -> Job:
    data = {c.name: getattr(job, c.name) for c in orm.Job.__table__.columns}
    data["duration_s"] = job_service.duration_s(job)
    return Job.model_validate(data)


@router.get("", response_model=Page[Job], summary="List jobs", responses=error_responses(401))
def list_jobs(
    _: Viewer,
    session: SessionDep,
    model: str | None = None,
    status_: Annotated[
        str | None, Query(alias="status", description="One status or a comma-separated list.")
    ] = None,
    type: Annotated[str | None, Query(description="One type or a comma-separated list.")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[Job]:
    items, total = job_service.list_jobs(
        session, model=model, status=status_, type=type, limit=limit, offset=offset
    )
    return Page[Job](items=[job_out(j) for j in items], total=total)


@router.post(
    "",
    response_model=Job,
    status_code=status.HTTP_201_CREATED,
    summary="Launch a job",
    responses=error_responses(401, 403, 404, 422),
)
def create_job(body: JobCreate, principal: Editor, session: SessionDep) -> Job:
    """Queue `train`, `drift_check`, `retrain_pipeline`, `simulate_traffic` or `seed_demo`."""
    try:
        params = PARAMS_BY_TYPE[body.type].model_validate(body.params)
    except ValidationError as exc:
        raise ValidationFailedError(
            f"Invalid params for a {body.type} job",
            code="invalid_params",
            details={
                "errors": [
                    {"loc": [str(p) for p in e["loc"]], "msg": e["msg"]} for e in exc.errors()
                ]
            },
        ) from exc
    if body.type == "seed_demo":
        if principal.role != "admin":
            from driftwise.errors import PermissionDeniedError

            raise PermissionDeniedError("Seeding demo data requires the admin role")
        model_name = None
    else:
        if not body.model_name:
            raise ValidationFailedError(
                "model_name is required", code="invalid_params", details={"fields": ["model_name"]}
            )
        model_name = model_service.get_model(session, body.model_name).name
        if body.type == "simulate_traffic":
            unknown = sorted(
                set(params.model_dump().get("drift_features") or [])
                - set(
                    model_service.schema_of(
                        model_service.get_model(session, model_name)
                    ).feature_names
                )
            )
            if unknown:
                raise ValidationFailedError(
                    "Unknown drift features", code="invalid_params", details={"unknown": unknown}
                )
    job = job_service.enqueue(
        session,
        body.type,
        model_name=model_name,
        params=params.model_dump(exclude_none=True),
        trigger="api" if principal.via == "api_key" else "manual",
        created_by=principal.email,
    )
    return job_out(job)


@router.get(
    "/{job_id}", response_model=Job, summary="Job detail", responses=error_responses(401, 404)
)
def get_job(job_id: int, _: Viewer, session: SessionDep) -> Job:
    """Status, progress, result and captured logs (poll while running)."""
    return job_out(job_service.get_job(session, job_id))


@router.post(
    "/{job_id}/cancel",
    response_model=Job,
    summary="Cancel a job",
    responses=error_responses(401, 403, 404, 409),
)
def cancel_job(job_id: int, _: Editor, session: SessionDep) -> Job:
    """Queued jobs are cancelled at once; running jobs stop at their next checkpoint."""
    return job_out(job_service.cancel(session, job_id))
