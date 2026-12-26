"""HTTP middleware: request-ID propagation, access logging, Prometheus request metrics,
request body limits and security headers."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from driftwise import metrics

logger = logging.getLogger("driftwise.access")

REQUEST_ID_HEADER = "X-Request-ID"
#: Client-supplied request ids are echoed and logged, so only a conservative charset is accepted.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def request_id_from(header: str | None) -> str:
    """The caller's ``X-Request-ID`` when it is safe to echo and log, else a fresh id."""
    if header and _SAFE_REQUEST_ID.match(header):
        return header
    return uuid.uuid4().hex


def _route_template(request: Request) -> str:
    """The matched route as a path template, e.g. ``/api/v1/models/{name}``.

    Rebuilt from the concrete path and the matched path parameters so it works with nested
    routers; keeps Prometheus label cardinality bounded. Unmatched requests share one label.
    """
    if request.scope.get("route") is None:
        return "unmatched"
    segments = request.url.path.split("/")
    position = 0
    for name, value in request.scope.get("path_params", {}).items():
        for index in range(position, len(segments)):
            if segments[index] == str(value):
                segments[index] = "{" + name + "}"
                position = index + 1
                break
    return "/".join(segments)


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = request_id_from(request.headers.get(REQUEST_ID_HEADER))
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            elapsed = time.perf_counter() - started
            route = _route_template(request)
            if route != "/metrics":
                metrics.HTTP_REQUESTS.labels(request.method, route, str(status)).inc()
                metrics.HTTP_LATENCY.labels(request.method, route).observe(elapsed)
            if not route.startswith(("/healthz", "/readyz", "/metrics")):
                logger.info(
                    "%s %s -> %s in %.1f ms",
                    request.method,
                    request.url.path,
                    status,
                    elapsed * 1000,
                    extra={"request_id": request.state.request_id, "status": status},
                )
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
        return response


# ----------------------------------------------------------------------- body size limits
async def _send_json_error(send: Send, status: int, code: str, message: str) -> None:
    body = json.dumps({"error": {"code": code, "message": message, "details": {}}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    """Reject request bodies above a limit *before* they are buffered or spooled.

    A declared ``Content-Length`` above the limit is refused immediately; chunked bodies are
    counted while they stream. Once they pass the limit the middleware answers
    ``413 payload_too_large`` itself, tells the application the client disconnected (so it stops
    reading) and drops whatever the application answers afterwards. Multipart uploads
    (``POST /api/v1/datasets``) get ``upload_limit``; everything else gets ``default_limit``.
    Without this, Starlette would spool an arbitrarily large upload to disk before the endpoint
    could look at its size.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        default_limit: int,
        upload_limit: int,
        upload_paths: tuple[str, ...] = (),
    ) -> None:
        self.app = app
        self.default_limit = default_limit
        self.upload_limit = upload_limit
        self.upload_paths = upload_paths

    def _limit_for(self, scope: Scope) -> int:
        if scope.get("path", "") in self.upload_paths:
            return self.upload_limit
        return self.default_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit_for(scope)
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                await _send_json_error(send, 400, "bad_request", "Invalid Content-Length header")
                return
            if too_big:
                await _send_json_error(send, 413, "payload_too_large", _too_large_message(limit))
                return

        received = 0
        response_started = False
        rejected = False

        async def limited_receive() -> Message:
            nonlocal received, rejected
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit and not response_started:
                    rejected = True
                    await _send_json_error(
                        send, 413, "payload_too_large", _too_large_message(limit)
                    )
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if rejected:
                return  # we already answered 413; drop the application's reaction
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        await self.app(scope, limited_receive, guarded_send)


def _too_large_message(limit: int) -> str:
    return f"Request body is larger than {limit // (1024 * 1024)} MB"


# ------------------------------------------------------------------------ security headers
#: JSON API responses never need to load anything or be framed.
API_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
#: Swagger UI and ReDoc load their bundles from jsDelivr and render inline styles.
#: The docs pages (``api/docs.py``) load pinned, integrity-checked assets from jsDelivr only.
DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "font-src 'self' data:; img-src 'self' data: https:; "
    "worker-src 'self' blob:; frame-ancestors 'none'"
)
DOCS_PATHS = ("/api/docs", "/api/redoc", "/docs/oauth2-redirect")


class SecurityHeadersMiddleware:
    """Add defensive headers to every HTTP response.

    ``nosniff``, ``X-Frame-Options: DENY``, ``Referrer-Policy: no-referrer`` and a CSP that forbids
    everything for JSON responses (the docs pages get a CSP that lets them render). Responses under
    ``/api/v1`` are marked ``Cache-Control: no-store`` because they may carry tokens or private
    data. HSTS is left to the TLS-terminating proxy.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        csp = DOCS_CSP if path.startswith(DOCS_PATHS) else API_CSP
        extra = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            (b"content-security-policy", csp.encode()),
            (b"cross-origin-opener-policy", b"same-origin"),
        ]
        if path.startswith("/api/v1"):
            extra.append((b"cache-control", b"no-store"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {name.lower() for name, _ in headers}
                headers.extend((name, value) for name, value in extra if name not in present)
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)
