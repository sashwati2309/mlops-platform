"""Request-ID propagation, access logging and Prometheus request metrics."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from driftwise import metrics

logger = logging.getLogger("driftwise.access")

REQUEST_ID_HEADER = "X-Request-ID"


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
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id[:64]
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
