"""Alert channel administration (admin only)."""

from __future__ import annotations

from fastapi import APIRouter, status

from driftwise.api.deps import AdminSession, CtxDep, SessionDep
from driftwise.api.schemas.alerts import (
    AlertChannel,
    AlertChannelCreate,
    AlertChannelUpdate,
    AlertTestResult,
)
from driftwise.api.schemas.common import error_responses
from driftwise.db import models as orm
from driftwise.services import alert_channels

router = APIRouter(prefix="/alert-channels", tags=["alerts"])


def _channel(channel: orm.AlertChannel) -> AlertChannel:
    return AlertChannel.model_validate(alert_channels.to_dict(channel))


@router.get(
    "",
    response_model=list[AlertChannel],
    summary="List alert channels",
    responses=error_responses(401, 403),
)
def list_alert_channels(_: AdminSession, session: SessionDep) -> list[AlertChannel]:
    return [_channel(c) for c in alert_channels.list_channels(session)]


@router.post(
    "",
    response_model=AlertChannel,
    status_code=status.HTTP_201_CREATED,
    summary="Create an alert channel",
    responses=error_responses(401, 403, 422),
)
def create_alert_channel(
    body: AlertChannelCreate, principal: AdminSession, session: SessionDep
) -> AlertChannel:
    """Send matching events to a Slack-compatible or generic webhook.

    The worker delivers them and retries failures for a little over an hour. The URL is not
    returned again, because a Slack webhook URL is a credential.
    """
    return _channel(
        alert_channels.create_channel(session, body.model_dump(), actor=principal.email)
    )


@router.patch(
    "/{channel_id}",
    response_model=AlertChannel,
    summary="Update an alert channel",
    responses=error_responses(401, 403, 404, 422),
)
def update_alert_channel(
    channel_id: int, body: AlertChannelUpdate, principal: AdminSession, session: SessionDep
) -> AlertChannel:
    """Disabling a channel also drops the alerts that are still waiting for it."""
    return _channel(
        alert_channels.update_channel(
            session, channel_id, body.model_dump(exclude_unset=True), actor=principal.email
        )
    )


@router.delete(
    "/{channel_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an alert channel",
    responses=error_responses(401, 403, 404),
)
def delete_alert_channel(channel_id: int, principal: AdminSession, session: SessionDep) -> None:
    alert_channels.delete_channel(session, channel_id, actor=principal.email)


@router.post(
    "/{channel_id}/test",
    response_model=AlertTestResult,
    summary="Send a test alert",
    responses=error_responses(401, 403, 404),
)
def test_alert_channel(
    channel_id: int, principal: AdminSession, ctx: CtxDep, session: SessionDep
) -> AlertTestResult:
    """Call the webhook now and report whether it accepted the alert (waits up to 10 s)."""
    error = alert_channels.send_test(ctx, session, channel_id, actor=principal.email)
    return AlertTestResult(ok=error is None, error=error)
