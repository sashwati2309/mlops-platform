"""The AI connection (admins), its usage and its status."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from driftwise.api.deps import AdminSession, CtxDep, SessionDep, Viewer
from driftwise.api.schemas.ai import AISettings, AISettingsUpdate, AIStatus, AITestResult, AIUsage
from driftwise.api.schemas.common import error_responses
from driftwise.services.ai import connection, usage

router = APIRouter(prefix="/ai", tags=["ai"])


def _settings_out(ctx: CtxDep, session: SessionDep) -> AISettings:
    view = connection.public_view(connection.get_row(session), ctx.settings)
    return AISettings.model_validate(view | {"providers": connection.providers()})


@router.get(
    "/status",
    response_model=AIStatus,
    summary="Whether an AI service is connected",
    responses=error_responses(401),
)
def get_status(_: Viewer, session: SessionDep) -> AIStatus:
    """For every signed-in user: no address, key, limit or usage numbers."""
    row = connection.get_row(session)
    configured = connection.is_configured(row)
    info = connection.PROVIDER_INFO.get(row.provider) if row and configured else None
    summary = usage.summary(session, row) if configured else None
    return AIStatus(
        configured=configured,
        provider=row.provider if row and configured else None,  # type: ignore[arg-type]
        provider_label=info.label if info else None,
        model=row.model if row and configured else None,
        limit_reached=bool(summary and summary["limit_reached"]),
        allow_raw_rows=bool(row and configured and row.allow_raw_rows),
    )


@router.get(
    "/settings",
    response_model=AISettings,
    summary="The AI connection",
    responses=error_responses(401, 403),
)
def get_settings(_: AdminSession, ctx: CtxDep, session: SessionDep) -> AISettings:
    """Keys and the service account are never returned: `has_key` and a masked `key_hint`."""
    return _settings_out(ctx, session)


@router.put(
    "/settings",
    response_model=AISettings,
    summary="Connect or change the AI service",
    responses=error_responses(401, 403, 422),
)
def put_settings(
    body: AISettingsUpdate, principal: AdminSession, ctx: CtxDep, session: SessionDep
) -> AISettings:
    """Keys are encrypted before they are stored. Logged as `ai.settings_changed` without values."""
    connection.save(session, ctx.settings, body.changes(), actor=principal.email)
    return _settings_out(ctx, session)


@router.delete(
    "/settings",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Disconnect the AI service",
    responses=error_responses(401, 403),
)
def delete_settings(principal: AdminSession, session: SessionDep) -> Response:
    """Deletes the stored keys and cached AI notes. Usage numbers stay."""
    connection.disconnect(session, actor=principal.email)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/settings/test",
    response_model=AITestResult,
    summary="Test the connection",
    responses=error_responses(401, 403, 409, 422, 429),
)
def try_settings(
    _: AdminSession, ctx: CtxDep, session: SessionDep, body: AISettingsUpdate | None = None
) -> AITestResult:
    """Sends one tiny request. Fields in the body are tried without saving them; the rest comes
    from the stored settings. A refusal by the provider is `ok: false`, not an HTTP error."""
    row = connection.get_row(session)
    changes = body.changes() if body else {}
    candidate = connection.draft(row, ctx.settings, changes) if changes else row
    usage.check_limit(session, row)
    provider = connection.build_provider(candidate, ctx.settings, transport=ctx.ai_transport)
    result = connection.test_connection(provider)
    completion = result.pop("completion")
    tokens = 0
    if completion is not None:
        tokens = completion.total_tokens
        usage.record(session, "test", completion.input_tokens, completion.output_tokens)
    return AITestResult.model_validate(result | {"tokens": tokens})


@router.get(
    "/usage",
    response_model=AIUsage,
    summary="Tokens used this month",
    responses=error_responses(401, 403),
)
def get_usage(_: AdminSession, session: SessionDep) -> AIUsage:
    return AIUsage.model_validate(usage.summary(session, connection.get_row(session)))
