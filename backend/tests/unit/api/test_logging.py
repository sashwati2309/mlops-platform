"""Structured logging configuration."""

from __future__ import annotations

import json
import logging

import pytest

from driftwise.logging import JsonFormatter, configure_logging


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
