"""CLI smoke tests (Typer CliRunner) against temp SQLite + MLflow stores."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, inspect
from typer.testing import CliRunner

from driftwise.cli import app
from driftwise.config import get_settings

runner = CliRunner()
COMMANDS = [
    "api",
    "worker",
    "dev",
    "migrate",
    "seed",
    "train",
    "promote",
    "drift",
    "simulate",
    "create-user",
    "reset-password",
    "export-openapi",
    "version",
]


@pytest.fixture
def cli_env(tmp_path: Path, mlflow_store: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Path:
    from driftwise.config import get_settings

    monkeypatch.setenv("DRIFTWISE_DATABASE_URL", f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("DRIFTWISE_MLFLOW_TRACKING_URI", mlflow_store["tracking_uri"])
    monkeypatch.setenv("DRIFTWISE_MLFLOW_ARTIFACT_ROOT", mlflow_store["artifact_root"])
    monkeypatch.setenv("DRIFTWISE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DRIFTWISE_ENVIRONMENT", "test")
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def last_json(text: str) -> Any:
    """The JSON document a command printed last (MLflow prints progress lines to stdout too)."""
    return json.loads(text[text.rindex("\n{\n") + 1 :] if "\n{\n" in text else text)


def invoke(*args: str, input: str | None = None) -> Any:
    result = runner.invoke(app, list(args), input=input)
    return result


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_help(command: str) -> None:
    result = invoke(command, "--help")
    assert result.exit_code == 0, result.output
    assert "Usage" in result.output


def test_root_help_and_version() -> None:
    assert "self-healing" in invoke("--help").output
    result = invoke("version")
    assert result.exit_code == 0
    assert result.output.startswith("driftwise 1.")


def test_export_openapi(tmp_path: Path) -> None:
    out = tmp_path / "docs" / "openapi.json"
    result = invoke("export-openapi", str(out))
    assert result.exit_code == 0, result.output
    spec = json.loads(out.read_text(encoding="utf-8"))
    assert spec["info"]["title"] == "Driftwise API"
    assert "/api/v1/models/{name}/predict" in spec["paths"]


def test_operational_commands(cli_env: Path, model_name: str) -> None:
    assert invoke("migrate").exit_code == 0
    seeded = invoke("seed")
    assert seeded.exit_code == 0, seeded.output
    assert "admin@driftwise.dev" in seeded.output
    created = invoke(
        "create-user",
        "ops@example.com",
        "--role",
        "editor",
        "--name",
        "Ops",
        input="longpassword\nlongpassword\n",
    )
    assert created.exit_code == 0, created.output
    assert "Created editor ops@example.com" in created.output
    dup = invoke("create-user", "ops@example.com", "--password", "longpassword")
    assert dup.exit_code == 1
    reset = invoke("reset-password", "ops@example.com", input="another-secret\nanother-secret\n")
    assert reset.exit_code == 0, reset.output
    assert "Password reset for ops@example.com" in reset.output
    assert invoke("reset-password", "OPS@example.com", "--password", "third-secret").exit_code == 0
    assert invoke("reset-password", "ops@example.com", "--password", "short").exit_code == 1
    assert (
        invoke("reset-password", "nobody@example.com", "--password", "long-enough").exit_code == 1
    )

    # A model to operate on (created through the service layer, not trained yet).
    from driftwise.config import get_settings
    from driftwise.services import models as model_service
    from driftwise.services.context import AppContext

    ctx = AppContext(get_settings())
    with ctx.db.session() as s:
        model_service.create_model(
            ctx, s, name=model_name, display_name="CLI", dataset="iris", train_now=False
        )
    ctx.close()

    trained = invoke("train", model_name, "--algorithm", "random_forest")
    assert trained.exit_code == 0, trained.output
    assert last_json(trained.stdout)["promoted"] is True
    second = invoke("train", model_name, "--no-promote", "--no-feedback")
    assert second.exit_code == 0, second.output
    promoted = invoke("promote", model_name, "2", "--reason", "cli test")
    assert promoted.exit_code == 0, promoted.output
    assert "v2 is now champion" in promoted.output
    assert invoke("promote", model_name, "42").exit_code == 1

    simulated = invoke(
        "simulate",
        model_name,
        "--n",
        "120",
        "--drift",
        "0.8",
        "--features",
        "petal_length,petal_width",
    )
    assert simulated.exit_code == 0, simulated.output
    assert '"n": 120' in simulated.output
    drift = invoke("drift", model_name, "--min-samples", "50", "--window-hours", "2")
    assert drift.exit_code == 0, drift.output
    assert '"dataset_drift": true' in drift.output

    # drift detection queued a retrain; a one-shot worker drains it.
    worker = invoke("worker", "--once", "--no-scheduler")
    assert worker.exit_code == 0, worker.output
    assert "Processed 1 job(s)" in worker.output

    failing = invoke("train", model_name, "--algorithm", "svm")
    assert failing.exit_code == 1
    assert invoke("train", "no-such-model").exit_code == 1


def test_migrate_to_an_older_version_and_back(cli_env: Path) -> None:
    def tables() -> set[str]:
        engine = create_engine(get_settings().database_url)
        try:
            return set(inspect(engine).get_table_names())
        finally:
            engine.dispose()

    assert invoke("migrate").exit_code == 0
    assert "feature_switches" in tables()
    # Going backwards needs a yes, and an unknown version changes nothing.
    assert invoke("migrate", "--to", "0006").exit_code == 1
    assert invoke("migrate", "--to", "9999").exit_code == 2
    assert "feature_switches" in tables()
    assert invoke("migrate", "--to", "0006", "--yes").exit_code == 0
    assert "feature_switches" not in tables()
    assert invoke("migrate", "--to", "0007").exit_code == 0
    assert "feature_switches" in tables()


def test_api_and_dev_launch_uvicorn(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append({"args": a, **kw}))
    from driftwise.cli import DEV_DEFAULTS

    # `dev` only fills in unset variables (os.environ.setdefault); pre-set every one through
    # monkeypatch so nothing leaks into later tests.
    for key in DEV_DEFAULTS:
        monkeypatch.setenv(key, os.environ.get(key, "unused"))
    monkeypatch.setenv("DRIFTWISE_RUN_WORKER_IN_PROCESS", "false")
    assert invoke("api", "--port", "8123").exit_code == 0
    assert calls[-1]["port"] == 8123
    assert calls[-1]["host"] == "127.0.0.1"  # private by default; containers pass 0.0.0.0
    assert calls[-1]["factory"] is True
    # Proxy headers are honoured only from trusted peers: loopback unless configured.
    assert calls[-1]["proxy_headers"] is True
    assert calls[-1]["forwarded_allow_ips"] == "127.0.0.1"
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "172.16.0.0/12,10.0.0.0/8")
    assert invoke("api").exit_code == 0
    assert calls[-1]["forwarded_allow_ips"] == "172.16.0.0/12,10.0.0.0/8"
    assert invoke("api", "--forwarded-allow-ips", "10.1.2.3").exit_code == 0
    assert calls[-1]["forwarded_allow_ips"] == "10.1.2.3"
    monkeypatch.delenv("FORWARDED_ALLOW_IPS")
    result = invoke("dev", "--port", "8124")
    assert result.exit_code == 0, result.output
    assert "Swagger UI   http://localhost:8124/api/docs" in result.output
    assert "Admin login  admin@driftwise.dev / driftwise" in result.output
    assert calls[-1]["port"] == 8124


def test_simulate_forever_until_interrupted(
    cli_env: Path, model_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.config import get_settings
    from driftwise.services import models as model_service
    from driftwise.services.context import AppContext

    ctx = AppContext(get_settings())
    ctx.migrate()
    with ctx.db.session() as s:
        model_service.create_model(
            ctx, s, name=model_name, display_name="Loop", dataset="iris", train_now=False
        )
    ctx.close()
    ticks = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        ticks["n"] += 1
        if ticks["n"] >= 1:
            raise KeyboardInterrupt

    monkeypatch.setattr("time.sleep", fake_sleep)
    result = invoke("simulate", model_name, "--n", "10", "--forever", "--interval", "0")
    assert result.exit_code == 0, result.output
    assert "batch skipped" in result.output  # no champion yet
    assert "Stopped after 1 batch(es)" in result.output
