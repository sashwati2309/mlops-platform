"""Cross-platform behaviour (P6-03): Windows paths, encodings and line endings."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pandas as pd
import pytest
from sqlalchemy.engine import make_url

from driftwise.config import sqlite_path, sqlite_url


@pytest.mark.parametrize(
    ("path", "url"),
    [
        (
            PureWindowsPath(r"C:\Users\me\.driftwise\app.db"),
            "sqlite:///C:/Users/me/.driftwise/app.db",
        ),
        (PureWindowsPath(r"D:\data dir\mlflow.db"), "sqlite:///D:/data dir/mlflow.db"),
        (PurePosixPath("/var/lib/driftwise/app.db"), "sqlite:////var/lib/driftwise/app.db"),
        (PurePosixPath(".driftwise/app.db"), "sqlite:///.driftwise/app.db"),
    ],
)
def test_sqlite_url_from_any_path_flavour(path: Any, url: str) -> None:
    assert sqlite_url(path) == url
    # SQLAlchemy reads the database part back exactly (drive letter and forward slashes).
    assert make_url(url).database == path.as_posix()


def test_sqlite_url_accepts_strings() -> None:
    assert sqlite_url("data/app.db") == "sqlite:///data/app.db"


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///C:/Users/me/.driftwise/app.db",
        "sqlite:///C:\\Users\\me\\.driftwise\\app.db",
        "sqlite:///C:/Users/me/.driftwise/app.db?timeout=30",
    ],
)
def test_sqlite_path_keeps_windows_drive_letters(url: str) -> None:
    path = sqlite_path(url)
    assert path is not None
    windows = PureWindowsPath(str(path))
    assert windows.drive == "C:"
    assert windows.parent == PureWindowsPath(r"C:\Users\me\.driftwise")
    assert windows.name == "app.db"


def test_stored_csv_files_use_lf_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pandas defaults to os.linesep; stored datasets must be identical on every OS."""
    from types import SimpleNamespace

    from driftwise.services import datasets

    monkeypatch.setattr(os, "linesep", "\r\n")  # what pandas would use on Windows
    ctx: Any = SimpleNamespace(settings=SimpleNamespace(data_dir=tmp_path))
    path = datasets._write_frame(ctx, pd.DataFrame({"a": [1, 2], "b": ["x", "é"]}), "uploads", "t")
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.decode("utf-8") == "a,b\n1,x\n2,é\n"


def test_export_openapi_writes_utf8_with_lf(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from driftwise.cli import app

    out = tmp_path / "openapi.json"
    assert CliRunner().invoke(app, ["export-openapi", str(out)]).exit_code == 0
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"}\n")
