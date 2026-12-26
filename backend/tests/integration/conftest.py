"""Fixtures for integration tests: temporary MLflow stores and a live MLflow server."""

from __future__ import annotations

import os

# Keep MLflow quiet and offline in tests (must happen before mlflow is imported).
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("DO_NOT_TRACK", "true")

import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from driftwise.core.datasets import load_builtin
from driftwise.core.registry import RegistryClient
from driftwise.core.schema import DatasetSchema
from driftwise.core.training import TrainConfig, TrainResult, train

_INTEGRATION_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark every test under ``tests/integration`` with ``integration``.

    ``pytest -m integration`` / ``-m "not integration"`` then split the suite by directory, with no
    per-module ``pytestmark`` to forget. pytest calls this hook with *all* collected items, so it
    filters by path.
    """
    for item in items:
        if _INTEGRATION_DIR in item.path.resolve().parents:
            item.add_marker(pytest.mark.integration)


def sqlite_uri(path: Path) -> str:
    return "sqlite:///" + path.resolve().as_posix()


@pytest.fixture(scope="session")
def mlflow_store(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """A local SQLite tracking store with a local artifact root, shared by the session."""
    root = tmp_path_factory.mktemp("mlflow")
    return {
        "tracking_uri": sqlite_uri(root / "db" / "mlflow.db"),
        "artifact_root": str(root / "artifacts"),
        "root": str(root),
    }


@pytest.fixture(scope="session")
def registry(mlflow_store: dict[str, str]) -> RegistryClient:
    return RegistryClient(mlflow_store["tracking_uri"], artifact_root=mlflow_store["artifact_root"])


@pytest.fixture(scope="session")
def iris_data() -> tuple[pd.DataFrame, DatasetSchema]:
    return load_builtin("iris")


@pytest.fixture(scope="session")
def rf_result(iris_data: tuple[pd.DataFrame, DatasetSchema]) -> TrainResult:
    df, schema = iris_data
    return train(df, schema, TrainConfig(hyperparams={"n_estimators": 15}, seed=1))


@pytest.fixture(scope="session")
def gb_result(iris_data: tuple[pd.DataFrame, DatasetSchema]) -> TrainResult:
    df, schema = iris_data
    return train(
        df, schema, TrainConfig(algorithm="gradient_boosting", hyperparams={"n_estimators": 12})
    )


@pytest.fixture(scope="session")
def lr_result(iris_data: tuple[pd.DataFrame, DatasetSchema]) -> TrainResult:
    df, schema = iris_data
    return train(df, schema, TrainConfig(algorithm="logistic_regression"))


def _tail(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")[-2000:]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session")
def mlflow_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A real ``mlflow server`` on a free local port (exercises the HTTP code paths)."""
    root = tmp_path_factory.mktemp("mlflow-server")
    port = _free_port()
    log_path = root / "server.log"
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        sqlite_uri(root / "server.db"),
        "--artifacts-destination",
        (root / "artifacts").resolve().as_uri(),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
    ]
    url = f"http://127.0.0.1:{port}"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"mlflow server exited early:\n{_tail(log_path)}")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                pytest.fail(f"mlflow server did not start:\n{_tail(log_path)}")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:  # pragma: no cover
                process.kill()
