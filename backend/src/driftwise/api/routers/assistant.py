"""The assistant: chats of the signed-in person and streamed answers."""

from __future__ import annotations

from fastapi import APIRouter, Response, status
from fastapi.responses import StreamingResponse

from driftwise.api.deps import CtxDep, SessionDep, ViewerSession, require_feature
from driftwise.api.schemas.ai import (
    Conversation,
    ConversationCreate,
    ConversationDetail,
    ConversationUpdate,
    Question,
)
from driftwise.api.schemas.common import error_responses
from driftwise.services.ai import assistant

router = APIRouter(prefix="/assistant", tags=["ai"], dependencies=[require_feature("ai_assistant")])

#: Proxies must pass each event on at once: nginx reads X-Accel-Buffering, others no-transform.
STREAM_HEADERS = {
    "Cache-Control": "no-store, no-transform",
    "X-Accel-Buffering": "no",
}


@router.get(
    "/conversations",
    response_model=list[Conversation],
    summary="Your chats",
    responses=error_responses(401, 403),
)
def list_conversations(principal: ViewerSession, session: SessionDep) -> list[Conversation]:
    """Newest first, at most 200. Only the signed-in person's own chats."""
    return [
        Conversation.model_validate(c)
        for c in assistant.list_conversations(session, principal.user.id)
    ]


@router.post(
    "/conversations",
    response_model=Conversation,
    status_code=status.HTTP_201_CREATED,
    summary="Start a chat",
    responses=error_responses(401, 403, 422),
)
def create_conversation(
    principal: ViewerSession, session: SessionDep, body: ConversationCreate | None = None
) -> Conversation:
    chat = assistant.create_conversation(session, principal.user.id, body.title if body else None)
    return Conversation.model_validate(assistant.conversation_dict(chat, 0))


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    summary="A chat with its messages",
    responses=error_responses(401, 403, 404),
)
def get_conversation(
    conversation_id: int, principal: ViewerSession, session: SessionDep
) -> ConversationDetail:
    return ConversationDetail.model_validate(
        assistant.get_conversation(session, principal.user.id, conversation_id)
    )


@router.patch(
    "/conversations/{conversation_id}",
    response_model=Conversation,
    summary="Rename a chat",
    responses=error_responses(401, 403, 404, 422),
)
def rename_conversation(
    conversation_id: int, body: ConversationUpdate, principal: ViewerSession, session: SessionDep
) -> Conversation:
    chat = assistant.rename_conversation(session, principal.user.id, conversation_id, body.title)
    return Conversation.model_validate(assistant.conversation_dict(chat))


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat",
    responses=error_responses(401, 403, 404),
)
def delete_conversation(
    conversation_id: int, principal: ViewerSession, session: SessionDep
) -> Response:
    assistant.delete_conversation(session, principal.user.id, conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/conversations/{conversation_id}/messages",
    summary="Ask a question (streamed answer)",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
            "description": "Server-Sent Events: `start`, `tool`, `delta`, `error`, `done`.",
        },
        **error_responses(401, 403, 404, 409, 422, 429),
    },
)
def ask(
    conversation_id: int,
    body: Question,
    principal: ViewerSession,
    ctx: CtxDep,
    session: SessionDep,
) -> StreamingResponse:
    """Stores the question, then streams the answer as Server-Sent Events:

    * `start` `{conversation_id, message_id}`
    * `tool` `{name, label}` while the assistant reads data (with your rights)
    * `delta` `{text}` a piece of the answer
    * `error` `{code, message}` the answer stopped early (it is still stored)
    * `done` `{message}` the stored answer with `sources`, links to the data it used

    Errors before the stream starts are normal JSON errors: `409 ai_not_configured`,
    `429 ai_limit_reached` (with `Retry-After`), `404` for a chat that is not yours.
    """
    prepared = assistant.prepare(
        ctx,
        session,
        user_id=principal.user.id,
        user_name=principal.user.name or principal.user.email,
        role=principal.role,
        conversation_id=conversation_id,
        content=body.content,
        page=body.page,
    )
    return StreamingResponse(
        assistant.answer(ctx, prepared),
        media_type="text/event-stream; charset=utf-8",
        headers=STREAM_HEADERS,
    )
