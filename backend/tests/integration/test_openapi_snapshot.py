"""The committed OpenAPI document must match the code (regenerate with export-openapi)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from driftwise.cli import app

SNAPSHOT = Path(__file__).resolve().parents[3] / "docs" / "api" / "openapi.json"


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="docs/api/openapi.json not present")
def test_committed_openapi_is_current(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"
    result = CliRunner().invoke(app, ["export-openapi", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(
        SNAPSHOT.read_text(encoding="utf-8")
    ), "docs/api/openapi.json is stale: run `driftwise export-openapi docs/api/openapi.json`"
