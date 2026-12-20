"""Structured logging configuration."""

from __future__ import annotations

import json
import logging

import pytest

from driftwise.logging import JsonFormatter, TextFormatter, configure_logging


def test_json_formatter_includes_extras_and_exceptions() -> None:
    record = logging.LogRecord(
        "driftwise.x", logging.WARNING, __file__, 1, "hello %s", ("you",), None
    )
    record.request_id = "abc"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "hello you"
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "driftwise.x"
    assert payload["request_id"] == "abc"
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record.exc_info = sys.exc_info()
    assert "boom" in json.loads(JsonFormatter().format(record))["exc_info"]


@pytest.mark.parametrize("json_logs", [True, False])
def test_configure_logging_is_idempotent(json_logs: bool) -> None:
    root = logging.getLogger()
    configure_logging("debug", json_logs=json_logs)
    configure_logging("INFO", json_logs=json_logs)
    ours = [h for h in root.handlers if h.get_name() == "driftwise-root"]
    assert len(ours) == 1
    assert isinstance(ours[0].formatter, JsonFormatter) is json_logs
    assert root.level == logging.INFO
    assert logging.getLogger("mlflow").level == logging.WARNING


def test_text_formatter_neutralises_log_injection() -> None:
    """User-controlled values (paths, names) must not be able to forge extra log lines."""
    record = logging.LogRecord(
        "driftwise.access", logging.INFO, __file__, 1, "GET %s", ("/x\n2026 | ERROR | fake",), None
    )
    line = TextFormatter("%(message)s").format(record)
    assert "\n" not in line
    assert line == "GET /x\\n2026 | ERROR | fake"


def test_text_formatter_keeps_tracebacks_multiline() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        exc_info = sys.exc_info()
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", (), exc_info)
    text = TextFormatter("%(message)s").format(record)
    assert text.startswith("failed\nTraceback")
    assert "ValueError: boom" in text


def test_configure_logging_uses_the_safe_text_formatter() -> None:
    configure_logging("INFO", json_logs=False)
    ours = [h for h in logging.getLogger().handlers if h.get_name() == "driftwise-root"]
    assert isinstance(ours[0].formatter, TextFormatter)
