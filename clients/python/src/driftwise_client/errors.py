"""What can go wrong: the API said no, or it could not be reached."""

from __future__ import annotations

from typing import Any


class DriftwiseError(Exception):
    """Base class: catch this one to catch everything the client raises on purpose."""


class ConnectionFailedError(DriftwiseError):
    """No answer: wrong address, server down, or a time-out."""


class ApiError(DriftwiseError):
    """The API refused the call. ``code`` is stable, for example ``no_champion``."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(f"{message} ({status} {code})")
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}
        #: Quote it when you ask an operator; the server log has the same id.
        self.request_id = request_id
