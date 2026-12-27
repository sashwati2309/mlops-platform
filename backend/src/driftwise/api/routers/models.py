"""Models, versions, promotion/rollback, comparison, policies and reference data."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Response, status

from driftwise.api.deps import CtxDep, Editor, SessionDep, Viewer, require_feature
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.datasets import SetReferenceRequest
from driftwise.api.schemas.lineage import LineageGraph
from driftwise.api.schemas.models import (
    CompareResponse,
    ModelCard,
    ModelCardText,
    ModelCardTextUpdate,
    ModelCreate,
    ModelDetail,
    ModelSummary,
    ModelUpdate,
    ModelVersion,
    ModelVersionDetail,
    Policy,
    PolicyUpdate,
    PromoteRequest,
    RollbackRequest,
)
from driftwise.errors import ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services import features, lineage, model_cards, policies
from driftwise.services import models as model_service

router = APIRouter(prefix="/models", tags=["models"])


@router.get(
    "", response_model=list[ModelSummary], summary="List models", responses=error_responses(401)
)
def list_models(
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    archived: Annotated[bool, Query(description="List the archived models instead.")] = False,
) -> list[ModelSummary]:
    """Every managed model with its champion, challenger, drift status and live accuracy."""
    rows = model_service.list_model_rows(session, archived=archived)
    return [
        ModelSummary.model_validate(s) for s in model_service.summarize_many(ctx, session, rows)
    ]


@router.post(
    "",
    response_model=ModelDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Create a model",
    responses=error_responses(401, 403, 404, 409, 422),
)
def create_model(
    body: ModelCreate, principal: Editor, ctx: CtxDep, session: SessionDep
) -> ModelDetail:
    """Register a model on a built-in dataset or an uploaded one and (by default) queue training.

    The model's reference data is snapshotted to its own file and only changes when set explicitly
    via `POST /models/{name}/reference`.
    """
    model, job_id = model_service.create_model(
        ctx,
        session,
        name=body.name,
        display_name=body.display_name,
        description=body.description,
        dataset=body.dataset,
        train_now=body.train_now,
        algorithm=body.algorithm,
        target=body.target,
        actor=principal.email,
        trigger="api" if principal.via == "api_key" else "manual",
    )
    data = model_service.detail(ctx, session, model)
    data["initial_job_id"] = job_id
    return ModelDetail.model_validate(data)


@router.get(
    "/{name}",
    response_model=ModelDetail,
    summary="Model detail",
    responses=error_responses(401, 404),
)
def get_model(name: str, _: Viewer, ctx: CtxDep, session: SessionDep) -> ModelDetail:
    model = model_service.get_model(session, name)
    return ModelDetail.model_validate(model_service.detail(ctx, session, model))


@router.patch(
    "/{name}",
    response_model=ModelDetail,
    summary="Rename or describe a model",
    responses=error_responses(401, 403, 404, 422),
)
def update_model(
    name: str, body: ModelUpdate, _: Editor, ctx: CtxDep, session: SessionDep
) -> ModelDetail:
    model = model_service.get_model(session, name)
    model_service.update_model(
        session, model, display_name=body.display_name, description=body.description
    )
    return ModelDetail.model_validate(model_service.detail(ctx, session, model))


@router.get(
    "/{name}/versions",
    response_model=list[ModelVersion],
    summary="List versions",
    responses=error_responses(401, 404),
)
def list_versions(name: str, _: Viewer, ctx: CtxDep, session: SessionDep) -> list[ModelVersion]:
    """Registered versions, newest first."""
    model = model_service.get_model(session, name)
    return [
        ModelVersion.model_validate(model_service.version_dict(v))
        for v in model_service.registry_versions(ctx, model.name)
    ]


@router.get(
    "/{name}/compare",
    response_model=CompareResponse,
    summary="Compare versions side by side",
    responses=error_responses(401, 404, 422),
)
def compare_versions(
    name: str,
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    versions: Annotated[str, Query(description="Comma-separated versions, e.g. `3,4`.")],
) -> CompareResponse:
    try:
        numbers = [int(v) for v in versions.split(",") if v.strip()]
    except ValueError as exc:
        raise ValidationFailedError(
            "versions must be comma-separated integers", code="invalid_versions"
        ) from exc
    model = model_service.get_model(session, name)
    details = model_service.compare(ctx, model, numbers)
    return CompareResponse(versions=[ModelVersionDetail.model_validate(d) for d in details])


@router.get(
    "/{name}/versions/{version}",
    response_model=ModelVersionDetail,
    summary="Version detail",
    responses=error_responses(401, 404),
)
def get_version(
    name: str, version: int, _: Viewer, ctx: CtxDep, session: SessionDep
) -> ModelVersionDetail:
    """Metrics, parameters, lineage tags, confusion matrix and feature importance."""
    model = model_service.get_model(session, name)
    return ModelVersionDetail.model_validate(model_service.version_detail(ctx, model, version))


@router.get(
    "/{name}/lineage",
    response_model=LineageGraph,
    summary="Lineage of a model or a version",
    responses=error_responses(401, 403, 404, 503),
    dependencies=[require_feature("lineage")],
)
def get_lineage(
    name: str,
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    version: Annotated[
        int | None, Query(ge=1, description="One version; omit for the newest 20 versions.")
    ] = None,
) -> LineageGraph:
    """Dataset → training job → MLflow run → version → predictions → drift reports.

    A graph of nodes (`id`, `kind`, `label`, `timestamp`, `link`, `status`) and edges. A drift
    report that started a retrain links to that job. Facts that were not recorded are left out.
    """
    model = model_service.get_model(session, name)
    return LineageGraph.model_validate(lineage.build(ctx, session, model, version))


@router.get(
    "/{name}/versions/{version}/card",
    response_model=ModelCard,
    summary="Model card of a version",
    responses={
        200: {"content": {"text/markdown": {"schema": {"type": "string"}}}},
        **error_responses(401, 403, 404, 422),
    },
    dependencies=[require_feature("model_cards")],
)
def get_card(
    name: str,
    version: int,
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    format: Annotated[
        Literal["json", "md"], Query(description="`md` returns a Markdown document.")
    ] = "json",
) -> ModelCard | Response:
    """One page: purpose, data, scores, gate decision, approval, drift and live accuracy.

    A fact that was not recorded is `null` (in Markdown: "not recorded").
    """
    model = model_service.get_model(session, name)
    card = model_cards.build(ctx, session, model, version)
    if format == "json":
        return ModelCard.model_validate(card)
    return Response(
        model_cards.to_markdown(card),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{model.name}-v{version}-card.md"'},
    )


@router.put(
    "/{name}/card",
    response_model=ModelCardText,
    summary="Write the model card texts",
    responses=error_responses(401, 403, 404, 422),
    dependencies=[require_feature("model_cards")],
)
def update_card(
    name: str, body: ModelCardTextUpdate, principal: Editor, session: SessionDep
) -> ModelCardText:
    """Purpose, intended use and known limits. They belong to the model and show on the card of
    every version."""
    model = model_service.get_model(session, name)
    return ModelCardText.model_validate(
        model_cards.set_text(
            session, model, body.model_dump(exclude_none=True), actor=principal.email
        )
    )


@router.post(
    "/{name}/versions/{version}/promote",
    response_model=ModelVersion,
    summary="Promote a version to champion",
    responses=error_responses(401, 403, 404, 409),
)
def promote_version(
    name: str,
    version: int,
    principal: Editor,
    ctx: CtxDep,
    session: SessionDep,
    body: PromoteRequest | None = None,
) -> ModelVersion:
    """Point the `champion` alias at this version; serving switches immediately."""
    model = model_service.get_model(session, name)
    data = model_service.promote(
        ctx, session, model, version, actor=principal.email, reason=body.reason if body else None
    )
    return ModelVersion.model_validate(data)


@router.post(
    "/{name}/rollback",
    response_model=ModelVersion,
    summary="Roll back the champion",
    responses=error_responses(401, 403, 404, 409),
)
def rollback(
    name: str,
    principal: Editor,
    ctx: CtxDep,
    session: SessionDep,
    body: RollbackRequest | None = None,
) -> ModelVersion:
    """Return production to the version holding the `previous` alias (or a given version)."""
    model = model_service.get_model(session, name)
    data = model_service.rollback(
        ctx,
        session,
        model,
        version=body.version if body else None,
        actor=principal.email,
        reason=body.reason if body else None,
    )
    return ModelVersion.model_validate(data)


@router.post(
    "/{name}/archive",
    response_model=ModelDetail,
    summary="Archive a model",
    responses=error_responses(401, 403, 404, 409),
)
def archive_model(name: str, principal: Editor, ctx: CtxDep, session: SessionDep) -> ModelDetail:
    """Put a model away: it leaves the lists and its scheduled checks stop.

    Predictions, jobs and promotions answer 409 `model_archived` until it is restored. Versions,
    predictions and reports are kept. Returns 409 `model_busy` while a job is queued or running.
    """
    model = model_service.get_model(session, name)
    model_service.set_archived(ctx, session, model, True, actor=principal.email)
    return ModelDetail.model_validate(model_service.detail(ctx, session, model))


@router.post(
    "/{name}/restore",
    response_model=ModelDetail,
    summary="Restore an archived model",
    responses=error_responses(401, 403, 404),
)
def restore_model(name: str, principal: Editor, ctx: CtxDep, session: SessionDep) -> ModelDetail:
    """Bring an archived model back with its champion, policy and history."""
    model = model_service.get_model(session, name)
    model_service.set_archived(ctx, session, model, False, actor=principal.email)
    return ModelDetail.model_validate(model_service.detail(ctx, session, model))


@router.get(
    "/{name}/policy",
    response_model=Policy,
    tags=["policies"],
    summary="Get the automation policy",
    responses=error_responses(401, 404),
)
def get_policy(name: str, _: Viewer, session: SessionDep) -> Policy:
    model = model_service.get_model(session, name)
    return Policy.model_validate(
        model_service.policy_dict(policies.get_policy(session, model.name))
    )


@router.put(
    "/{name}/policy",
    response_model=Policy,
    tags=["policies"],
    summary="Update the automation policy",
    responses=error_responses(401, 403, 404, 422),
)
def update_policy(
    name: str, body: PolicyUpdate, principal: Editor, ctx: CtxDep, session: SessionDep
) -> Policy:
    """Change drift-check cadence, thresholds, auto-retrain, the promotion gate and the live
    accuracy rule."""
    model = model_service.get_model(session, name)
    changes = body.model_dump(exclude_unset=True)
    current = policies.get_policy(session, model.name)
    if any(
        key in policies.ACCURACY_FIELDS
        and (value is not None or key in policies.NULLABLE_FIELDS)
        and getattr(current, key) != value
        for key, value in changes.items()
    ):
        features.ensure_enabled(session, ctx.settings, "accuracy_alerts")
    policy = policies.update_policy(session, model.name, changes, actor=principal.email)
    return Policy.model_validate(model_service.policy_dict(policy))


@router.post(
    "/{name}/reference",
    response_model=ModelDetail,
    tags=["datasets"],
    summary="Set the reference dataset",
    responses=error_responses(401, 403, 404, 422),
)
def set_reference(
    name: str, body: SetReferenceRequest, principal: Editor, ctx: CtxDep, session: SessionDep
) -> ModelDetail:
    """Point drift checks and training at another dataset (validated against the schema)."""
    model = model_service.get_model(session, name)
    dataset_service.set_reference(ctx, session, model, body.dataset_id, actor=principal.email)
    return ModelDetail.model_validate(model_service.detail(ctx, session, model))
