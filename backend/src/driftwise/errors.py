"""Domain errors shared by services, the worker and the API.

Services raise these framework-agnostic exceptions; the API layer turns them into the JSON error
envelope ``{"error": {"code", "message", "details"}}`` with the matching HTTP status.
"""

from __future__ import annotations

from typing import Any


class DriftwiseError(Exception):
    """Base class: carries a machine-readable ``code``, an HTTP ``status_code`` and ``details``."""

    status_code: int = 400
    code: str = "bad_request"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details: dict[str, Any] = details or {}
        self.headers: dict[str, str] = dict(headers or {})


class BadRequestError(DriftwiseError):
    status_code = 400
    code = "bad_request"


class AuthenticationError(DriftwiseError):
    status_code = 401
    code = "not_authenticated"


class PermissionDeniedError(DriftwiseError):
    status_code = 403
    code = "forbidden"


class NotFoundError(DriftwiseError):
    status_code = 404
    code = "not_found"


class ConflictError(DriftwiseError):
    status_code = 409
    code = "conflict"


class ValidationFailedError(DriftwiseError):
    status_code = 422
    code = "validation_error"


class RateLimitedError(DriftwiseError):
    """Too many attempts; ``Retry-After`` tells the client when to try again."""

    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, *, retry_after: int, code: str | None = None) -> None:
        super().__init__(
            message,
            code=code,
            details={"retry_after": retry_after},
            headers={"Retry-After": str(retry_after)},
        )


class ServiceUnavailableError(DriftwiseError):
    status_code = 503
    code = "service_unavailable"
