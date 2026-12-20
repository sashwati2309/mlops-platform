"""Structured logging.

``configure_logging`` installs one stream handler on the root logger with either a compact,
human-friendly format (development) or one JSON object per line (containers, ``LOG_JSON=true``).
Extra attributes passed with ``logger.info(..., extra={...})`` are included in JSON output.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

# Attributes every LogRecord has; anything else was passed via ``extra=`` and is worth emitting.
_STANDARD_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys() | {"message", "asctime"}
)

_HANDLER_NAME = "driftwise-root"


class JsonFormatter(logging.Formatter):
    """Render records as single-line JSON documents."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


TEXT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

_CONTROL_ESCAPES = str.maketrans({"\n": "\\n", "\r": "\\r", "\x1b": "\\x1b"})


class TextFormatter(logging.Formatter):
    """Human-readable formatter that neutralises log injection.

    Messages often contain user-controlled values (request paths, dataset or model names). Line
    breaks and terminal escape characters in the *message* are escaped so a crafted value cannot
    forge extra log lines; tracebacks appended by ``exc_info`` stay multi-line. (The JSON
    formatter is safe by construction.)
    """

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 - logging API
        record.message = record.message.translate(_CONTROL_ESCAPES)
        return super().formatMessage(record)


def configure_logging(level: str = "INFO", *, json_logs: bool = False) -> None:
    """Configure the root logger once (idempotent: re-running replaces the Driftwise handler)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter() if json_logs else TextFormatter(TEXT_FORMAT))
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Third-party libraries are chatty at INFO; keep their warnings only.
    for noisy in ("alembic.runtime.migration", "mlflow", "urllib3", "botocore", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
