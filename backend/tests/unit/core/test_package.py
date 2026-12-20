"""Tests for the public API of driftwise.core."""

from __future__ import annotations

import subprocess
import sys

import pytest

import driftwise.core as core


def test_public_names_resolve() -> None:
    for name in core.__all__:
        assert getattr(core, name) is not None, name
    assert core.RegistryClient.__module__ == "driftwise.core.registry"
    assert core.CHAMPION == "champion"


def test_unknown_attribute() -> None:
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = core.nope  # type: ignore[attr-defined]


def test_core_import_does_not_import_web_db_or_mlflow() -> None:
    code = (
        "import sys, driftwise.core; "
        "bad = [m for m in ('mlflow', 'fastapi', 'sqlalchemy', 'driftwise.db', 'driftwise.api') "
        "if m in sys.modules]; print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
