"""Shadow tests: start, watch and stop a challenger that scores live requests (X-09)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from driftwise.api.deps import CtxDep, Editor, SessionDep, Viewer, require_feature
from driftwise.api.schemas.common import Page, error_responses
from driftwise.api.schemas.shadow import ShadowRow, ShadowStatus, ShadowTest, ShadowTestCreate
from driftwise.services import models as model_service
from driftwise.services import shadow as shadow_service

router = APIRouter(
    prefix="/models/{name}/shadow-tests",
    tags=["shadow"],
    dependencies=[require_feature("shadow")],
)


@router.get(
    "",
    response_model=Page[ShadowTest],
    summary="List shadow tests",
    responses=error_responses(401, 403, 404, 422),
)
def list_tests(
    name: str,
    _: Viewer,
    ctx: CtxDep,
    session: SessionDep,
    version: Annotated[int | None, Query(ge=1)] = None,
    status: ShadowStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ShadowTest]:
    """Newest first, each with its live comparison and verdict."""
    model = model_service.get_model(session, name)
    rows, total = shadow_service.list_tests(
        session, model.name, version=version, status=status, limit=limit, offset=offset
    )
    return Page[ShadowTest](
        items=[ShadowTest.model_validate(shadow_service.test_dict(ctx, session, t)) for t in rows],
        total=total,
    )


@router.post(
    "",
    response_model=ShadowTest,
    status_code=status.HTTP_201_CREATED,
    summary="Start a shadow test",
    responses=error_responses(401, 403, 404, 409, 422),
)
def start_test(
    name: str, body: ShadowTestCreate, principal: Editor, ctx: CtxDep, session: SessionDep
) -> ShadowTest:
    """The version scores a sample of live requests next to the champion, in the background.

    409 `shadow_running` while another test of the model runs, `shadow_is_champion` for the
    champion itself, `no_champion` and `model_archived`. The champion's answers never wait for
    the shadow version.
    """
    model = model_service.get_model(session, name)
    test = shadow_service.start_test(
        ctx,
        session,
        model,
        body.version,
        sample_rate=body.sample_rate,
        max_requests=body.max_requests,
        ends_at=body.ends_at,
        actor=principal.email,
    )
    return ShadowTest.model_validate(shadow_service.test_dict(ctx, session, test))


@router.get(
    "/{test_id}",
    response_model=ShadowTest,
    summary="Get a shadow test",
    responses=error_responses(401, 403, 404),
)
def get_test(name: str, test_id: int, _: Viewer, ctx: CtxDep, session: SessionDep) -> ShadowTest:
    model = model_service.get_model(session, name)
    test = shadow_service.get_test(session, model.name, test_id)
    return ShadowTest.model_validate(shadow_service.test_dict(ctx, session, test))


@router.post(
    "/{test_id}/stop",
    response_model=ShadowTest,
    summary="Stop a shadow test",
    responses=error_responses(401, 403, 404, 409),
)
def stop_test(
    name: str, test_id: int, principal: Editor, ctx: CtxDep, session: SessionDep
) -> ShadowTest:
    """Stops sampling and freezes the numbers. 409 `shadow_not_running` when it already ended."""
    model = model_service.get_model(session, name)
    test = shadow_service.get_test(session, model.name, test_id)
    shadow_service.stop_test(ctx, session, test, actor=principal.email)
    return ShadowTest.model_validate(shadow_service.test_dict(ctx, session, test))


@router.get(
    "/{test_id}/rows",
    response_model=Page[ShadowRow],
    summary="Rows of a shadow test",
    responses=error_responses(401, 403, 404, 422),
)
def list_rows(
    name: str,
    test_id: int,
    _: Viewer,
    session: SessionDep,
    disagreements: bool = False,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ShadowRow]:
    """Both answers per request row, newest first; `disagreements=true` keeps only those."""
    model = model_service.get_model(session, name)
    test = shadow_service.get_test(session, model.name, test_id)
    rows, total = shadow_service.list_rows(
        session, test, disagreements_only=disagreements, limit=limit, offset=offset
    )
    return Page[ShadowRow](items=[ShadowRow.model_validate(r) for r in rows], total=total)
