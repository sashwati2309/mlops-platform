"""Background jobs: list, launch, inspect (with logs) and cancel."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status
from pydantic import ValidationError

from driftwise.api.deps import CtxDep, Editor, SessionDep, Viewer
from driftwise.api.schemas.common import Page, error_responses
from driftwise.api.schemas.jobs import PARAMS_BY_TYPE, Job, JobCreate
from driftwise.db import models as orm
from driftwise.db.models import JOB_STATUSES, JOB_TYPES
from driftwise.errors import ValidationFailedError
from driftwise.services import features
from driftwise.services import jobs as job_service
from driftwise.services import models as model_service

router = APIRouter(prefix="/jobs", tags=["jobs"])


def job_out(job: orm.Job) -> Job:
    data = {c.name: getattr(job, c.name) for c in orm.Job.__table__.columns}
    data["duration_s"] = job_service.duration_s(job)
    return Job.model_validate(data)


@router.get("", response_model=Page[Job], summary="List jobs", responses=error_responses(401, 422))
def list_jobs(
    _: Viewer,
    session: SessionDep,
    model: str | None = None,
    status_: Annotated[
        str | None,
        Query(
            alias="status",
            description="One status or a comma-separated list of: "
            + ", ".join(JOB_STATUSES)
            + ". Unknown values answer 422 `invalid_filter`.",
        ),
    ] = None,
    type: Annotated[
        str | None,
        Query(
            description="One type or a comma-separated list of: "
            + ", ".join(JOB_TYPES)
            + ". Unknown values answer 422 `invalid_filter`."
        ),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[Job]:
    items, total = job_service.list_jobs(
        session,
        model=model,
        status=_enum_filter("status", status_, JOB_STATUSES),
        type=_enum_filter("type", type, JOB_TYPES),
        limit=limit,
        offset=offset,
    )
    return Page[Job](items=[job_out(j) for j in items], total=total)


@router.post(
    "",
    response_model=Job,
    status_code=status.HTTP_201_CREATED,
    summary="Launch a job",
    responses=error_responses(401, 403, 404, 409, 422),
)
def create_job(body: JobCreate, principal: Editor, ctx: CtxDep, session: SessionDep) -> Job:
    """Queue `train`, `drift_check`, `retrain_pipeline`, `simulate_traffic`, `seed_demo`,
    `accuracy_check` or `tune`.

    `accuracy_check` answers `403 feature_disabled` while the part `accuracy_alerts` is off. `tune`
    tries every algorithm with several settings and trains the best; it answers
    `403 feature_disabled` while the feature `tuning` is off.
    """
    if body.type == "accuracy_check":
        features.ensure_enabled(session, ctx.settings, "accuracy_alerts")
    if body.type == "tune":
        features.ensure_enabled(session, ctx.settings, "tuning")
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
    if body.type in ("train", "retrain_pipeline"):
        _check_hyperparams(params.model_dump())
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
        model_name = model_service.get_active_model(session, body.model_name).name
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


def _check_hyperparams(params: dict[str, object]) -> None:
    """422 ``invalid_params`` for unknown or out-of-range hyperparameters, before queueing."""
    from driftwise.core.training import validate_hyperparams

    algorithm = str(params.get("algorithm") or "random_forest")
    hyperparams = params.get("hyperparams") or {}
    try:
        validate_hyperparams(algorithm, dict(hyperparams))  # type: ignore[call-overload]
    except ValueError as exc:
        raise ValidationFailedError(
            f"Invalid hyperparameters for {algorithm}: {exc}",
            code="invalid_params",
            details={
                "algorithm": algorithm,
                "errors": [{"loc": ["params", "hyperparams"], "msg": str(exc)}],
            },
        ) from exc


def _enum_filter(name: str, value: str | None, allowed: tuple[str, ...]) -> str | None:
    """Comma-separated enum filter: every item must be known (422 ``invalid_filter``)."""
    if value is None:
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    unknown = sorted({v for v in items if v not in allowed})
    if unknown or not items:
        raise ValidationFailedError(
            f"Unknown {name} filter value(s): {', '.join(unknown) or '(empty)'}",
            code="invalid_filter",
            details={"field": name, "invalid": unknown, "allowed": list(allowed)},
        )
    return ",".join(items)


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
