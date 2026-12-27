"""Liveness, readiness, Prometheus metrics, system info and component health."""

from __future__ import annotations

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse

from driftwise import metrics
from driftwise.api.deps import AdminSession, CtxDep, SessionDep, Viewer, require_feature
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.system import (
    Feature,
    FeatureUpdate,
    Liveness,
    NotebookLink,
    Readiness,
    SystemHealth,
    SystemInfo,
)
from driftwise.services import features, system

#: Unprefixed operational endpoints (``/healthz``, ``/readyz``, ``/metrics``).
ops_router = APIRouter(tags=["system"])
#: ``/api/v1/system/*``.
router = APIRouter(prefix="/system", tags=["system"])


@ops_router.get("/healthz", response_model=Liveness, summary="Liveness probe")
def healthz() -> Liveness:
    """Returns 200 as long as the process is serving requests."""
    return Liveness()


@ops_router.get(
    "/readyz",
    response_model=Readiness,
    summary="Readiness probe",
    responses={503: {"model": Readiness, "description": "A required dependency is down"}},
)
def readyz(ctx: CtxDep) -> JSONResponse:
    """200 when the database and MLflow answer, 503 otherwise."""
    ready, body = system.readiness(ctx)
    return JSONResponse(
        Readiness.model_validate(body).model_dump(mode="json"), status_code=200 if ready else 503
    )


@ops_router.get(
    "/metrics",
    summary="Prometheus metrics",
    response_class=Response,
    responses={200: {"content": {"text/plain": {}}, "description": "Prometheus exposition"}},
)
def prometheus_metrics(session: SessionDep) -> Response:
    """Request counts/latency, predictions, prediction latency, drift share and job gauges."""
    metrics.refresh_from_db(session)
    payload, content_type = metrics.render()
    return Response(content=payload, media_type=content_type)


@router.get("/info", response_model=SystemInfo, summary="Public product information")
def info(ctx: CtxDep) -> SystemInfo:
    """Branding, version, environment and links shown by the console (no auth required)."""
    return SystemInfo.model_validate(system.info(ctx))


@router.get(
    "/health",
    response_model=SystemHealth,
    summary="Component health",
    responses=error_responses(401),
)
def health(_: Viewer, ctx: CtxDep) -> SystemHealth:
    """Status of the database, MLflow and the worker (via its heartbeat)."""
    return SystemHealth.model_validate(system.health(ctx))


@router.get(
    "/features",
    response_model=list[Feature],
    summary="Optional parts and their state",
    responses=error_responses(401),
)
def list_features(_: Viewer, ctx: CtxDep, session: SessionDep) -> list[Feature]:
    return [Feature.model_validate(f) for f in features.list_features(session, ctx.settings)]


@router.patch(
    "/features/{key}",
    response_model=Feature,
    summary="Switch an optional part on or off",
    responses=error_responses(401, 403, 404, 409, 422),
)
def update_feature(
    key: str, body: FeatureUpdate, principal: AdminSession, ctx: CtxDep, session: SessionDep
) -> Feature:
    """Takes effect at once. While a part is off, its routes answer `403 feature_disabled`."""
    changed = features.set_enabled(session, ctx.settings, key, body.enabled, actor=principal.email)
    if key == "shadow":  # this process stops or resumes sampling at once, others within seconds
        ctx.shadow.invalidate()
    return Feature.model_validate(changed)


@router.get(
    "/notebooks",
    response_model=NotebookLink,
    summary="Address of the JupyterLab workspace",
    responses=error_responses(401, 403),
    dependencies=[require_feature("notebooks")],
)
def notebook_link(_: Viewer, ctx: CtxDep) -> NotebookLink:
    """`DRIFTWISE_NOTEBOOK_URL`, for signed-in users only and while the feature `notebooks` is on.

    The workspace has its own token or password and never shares the console's sign-in.
    """
    return NotebookLink(url=ctx.settings.notebook_url or None)
