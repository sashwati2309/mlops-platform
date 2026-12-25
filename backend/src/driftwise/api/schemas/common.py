"""Shared schema building blocks: base config, pagination and the error envelope."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class Schema(BaseModel):
    """Base model: reads ORM attributes, forbids nothing, serialises datetimes as ISO-8601."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class Page(Schema, Generic[T]):
    """A page of results: ``items`` plus the ``total`` number of matching rows."""

    items: list[T]
    total: int = Field(description="Total rows matching the filters (ignores limit/offset).")


class ErrorBody(Schema):
    code: str = Field(description="Machine-readable error code.", examples=["not_found"])
    message: str = Field(
        description="Human-readable explanation.", examples=["Model 'x' not found"]
    )
    details: dict[str, Any] = Field(default_factory=dict, description="Structured context.")


class ErrorEnvelope(Schema):
    """Every non-2xx response has this shape."""

    error: ErrorBody


def error_responses(*codes: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI ``responses`` entries documenting the error envelope for ``codes``."""
    descriptions = {
        400: "Bad request",
        401: "Missing or invalid credentials",
        403: "Authenticated but not allowed (role too low, or an API key on a session-only route)",
        404: "Resource not found",
        409: "Conflict with the current state",
        413: "Request body too large",
        422: "Validation error",
        429: "Too many attempts; see the Retry-After header",
        503: "A dependency (database or MLflow) is unavailable",
    }
    return {
        code: {"model": ErrorEnvelope, "description": descriptions.get(code, "Error")}
        for code in codes
    }
