"""ASGI-level tests of the body size limit (P6-01): chunks are counted as they arrive."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from driftwise.api.middleware import BodySizeLimitMiddleware, request_id_from


def _run(
    headers: list[tuple[bytes, bytes]], chunks: list[bytes], limit: int = 3000
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pulled: list[int] = []
    sent: list[dict[str, Any]] = []
    app_state: dict[str, Any] = {"messages": []}

    async def inner_app(scope: Any, receive: Any, send: Any) -> None:
        while True:
            message = await receive()
            app_state["messages"].append(message["type"])
            if message["type"] == "http.disconnect" or not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"app answered"})

    async def receive() -> dict[str, Any]:
        index = len(pulled)
        pulled.append(index)
        return {
            "type": "http.request",
            "body": chunks[index],
            "more_body": index < len(chunks) - 1,
        }

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    middleware = BodySizeLimitMiddleware(inner_app, default_limit=limit, upload_limit=limit * 10)
    scope = {"type": "http", "path": "/api/v1/x", "headers": headers}
    asyncio.run(middleware(scope, receive, send))  # type: ignore[arg-type]
    app_state["pulled"] = len(pulled)
    return sent, app_state


def test_streamed_body_is_cut_off_after_the_limit() -> None:
    sent, state = _run([(b"transfer-encoding", b"chunked")], [b"x" * 1000] * 10)
    assert state["pulled"] == 4  # stopped reading right after the chunk that crossed 3000 bytes
    assert state["messages"][-1] == "http.disconnect"
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"])["error"]["code"] == "payload_too_large"
    assert len(sent) == 2  # the application's own answer was dropped


def test_small_bodies_pass_through() -> None:
    sent, state = _run([], [b"x" * 1000, b"y" * 1000])
    assert sent[0]["status"] == 200
    assert sent[1]["body"] == b"app answered"
    assert state["messages"] == ["http.request", "http.request"]


def test_declared_content_length_is_refused_without_reading() -> None:
    sent, state = _run([(b"content-length", b"999999")], [b"x"])
    assert state["pulled"] == 0
    assert sent[0]["status"] == 413


def test_invalid_content_length_is_a_bad_request() -> None:
    sent, _ = _run([(b"content-length", b"12abc")], [b"x"])
    assert sent[0]["status"] == 400


def test_request_id_sanitising() -> None:
    assert request_id_from("abc-123") == "abc-123"
    assert request_id_from(None) != request_id_from(None)
    assert len(request_id_from("bad id\n")) == 32
