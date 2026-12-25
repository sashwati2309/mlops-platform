"""Exception handlers that render every error as ``{"error": {code, message, details}}``."""

from __future__ import annotations

import logging
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from driftwise.errors import DriftwiseError

logger = logging.getLogger(__name__)

_STATUS_CODES = {
    400: "bad_request",
    401: "not_authenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
}


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {"code": code, "message": message, "details": jsonable_encoder(details or {})}
        },
        headers=headers,
    )


async def _driftwise_error(_: Request, exc: Exception) -> JSONResponse:
    exc = cast(DriftwiseError, exc)  # registered for DriftwiseError only
    headers = dict(exc.headers)
    if exc.status_code == 401:
        headers.setdefault("WWW-Authenticate", "Bearer")
    return error_response(exc.status_code, exc.code, exc.message, exc.details, headers or None)


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    exc = cast(StarletteHTTPException, exc)  # registered for HTTPException only
    if isinstance(exc.detail, dict) and "code" in exc.detail:
        detail: dict[str, Any] = exc.detail
        return error_response(
            exc.status_code,
            str(detail["code"]),
            str(detail.get("message", "")),
            detail.get("details"),
            getattr(exc, "headers", None),
        )
    code = _STATUS_CODES.get(exc.status_code, "error")
    message = exc.detail if isinstance(exc.detail, str) else code.replace("_", " ")
    return error_response(exc.status_code, code, message, None, getattr(exc, "headers", None))


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    exc = cast(RequestValidationError, exc)  # registered for RequestValidationError only
    errors = [
        {
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": err.get("msg", ""),
            "type": err.get("type", ""),
        }
        for err in exc.errors()
    ]
    fields = sorted({".".join(e["loc"][1:]) or e["loc"][0] for e in errors if e["loc"]})
    return error_response(
        422,
        "validation_error",
        "Request validation failed" + (f": {', '.join(fields)}" if fields else ""),
        {"errors": errors, "fields": fields},
    )


async def _registry_unavailable(request: Request, exc: Exception) -> JSONResponse:
    logger.warning("MLflow unavailable on %s %s: %s", request.method, request.url.path, exc)
    return error_response(503, "registry_unavailable", "The model registry (MLflow) is unavailable")


async def _registry_not_found(_: Request, exc: Exception) -> JSONResponse:
    return error_response(404, "not_found", str(exc))


async def _untrusted_model(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Refused to load a model artifact on %s %s: %s", request.method, request.url.path, exc
    )
    return error_response(
        500,
        "untrusted_model",
        "The model artifact failed Driftwise's integrity checks; see the server log",
    )


async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(500, "internal_error", "An unexpected error occurred")


def install_error_handlers(app: FastAPI) -> None:
    from driftwise.core.registry import (
        RegistryNotFoundError,
        RegistryUnavailableError,
        UntrustedModelError,
    )

    app.add_exception_handler(UntrustedModelError, _untrusted_model)
    app.add_exception_handler(RegistryUnavailableError, _registry_unavailable)
    app.add_exception_handler(RegistryNotFoundError, _registry_not_found)
    app.add_exception_handler(DriftwiseError, _driftwise_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unhandled_error)
