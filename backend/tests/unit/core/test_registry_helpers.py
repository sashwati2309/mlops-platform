"""Unit tests for the pure helpers in driftwise.core.registry (no MLflow store needed)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from driftwise.core import registry as reg
from driftwise.core.registry import ModelVersionInfo, RunInfo
from driftwise.core.training import TrainConfig, train


def test_default_experiment_name_and_slug() -> None:
    assert reg.default_experiment_name("iris") == "driftwise/iris"
    assert reg._slug("driftwise/iris v2") == "driftwise-iris-v2"
    assert reg._slug("///") == "experiment"


@pytest.mark.parametrize(
    ("uri", "remote"),
    [
        ("http://mlflow:5000", True),
        ("https://mlflow.example.com", True),
        ("sqlite:///./mlflow.db", False),
        ("file:///tmp/mlruns", False),
        ("postgresql://u:p@db/mlflow", False),
        ("C:\\mlruns", False),
    ],
)
def test_is_server_uri(uri: str, remote: bool) -> None:
    assert reg._is_server_uri(uri) is remote


def test_local_path_to_uri(tmp_path: Path) -> None:
    assert reg._local_path_to_uri("s3://bucket/prefix/") == "s3://bucket/prefix"
    uri = reg._local_path_to_uri(str(tmp_path / "artifacts"))
    assert uri.startswith("file://")
    assert (tmp_path / "artifacts").is_dir()


def test_parsers() -> None:
    assert reg._parse_iso(None) is None
    assert reg._parse_iso("not a date") is None
    assert reg._parse_iso("2026-12-20T10:00:00+00:00") == datetime(2026, 12, 20, 10, tzinfo=UTC)
    assert reg._to_int("12") == 12
    assert reg._to_int("12.0") == 12
    assert reg._to_int(None) is None
    assert reg._to_int("x") is None
    assert reg._ms_to_datetime(None) is None
    assert reg._param_value(None) == "None"
    assert len(reg._param_value("x" * 7000)) == 6000
    assert reg._escape("o'neil") == "o\\'neil"


def _version(**overrides: object) -> ModelVersionInfo:
    data: dict = {
        "name": "m",
        "version": 1,
        "run_id": None,
        "aliases": [],
        "status": "candidate",
        "tags": {},
        "metrics": {},
        "params": {},
        "created_at": datetime.now(tz=UTC),
        "description": None,
    }
    data.update(overrides)
    return ModelVersionInfo(**data)


def test_model_version_properties() -> None:
    info = _version(
        aliases=["champion"],
        tags={
            reg.TAG_ALGORITHM: "random_forest",
            reg.TAG_N_TRAIN: "100",
            reg.TAG_N_PRODUCTION_ROWS: "7",
            reg.TAG_PROMOTED_AT: "2026-12-20T10:00:00+00:00",
            reg.TAG_PROMOTED_BY: "alice",
            reg.TAG_REASON: "beats_champion",
            reg.TAG_TRIGGER: "drift",
        },
    )
    assert info.is_champion
    assert info.algorithm == "random_forest"  # falls back to the tag
    assert (info.n_train, info.n_production_rows) == (100, 7)
    assert info.promoted_by == "alice"
    assert info.reason == "beats_champion"
    assert info.trigger == "drift"
    assert info.promoted_at == datetime(2026, 12, 20, 10, tzinfo=UTC)
    bare = _version()
    assert bare.algorithm is None
    assert bare.n_train is None
    assert not bare.is_champion


def test_run_info_properties() -> None:
    run = RunInfo(
        run_id="r",
        run_name=None,
        experiment_id="1",
        status="RUNNING",
        start_time=datetime.now(tz=UTC),
        end_time=None,
        metrics={},
        params={},
        tags={reg.TAG_MODEL_NAME: "iris", reg.TAG_MODEL_VERSION: "3"},
    )
    assert run.duration_s is None
    assert (run.model_name, run.model_version) == ("iris", 3)
    assert run.experiment_name is None


def test_describe(iris_df, iris_schema) -> None:  # type: ignore[no-untyped-def]
    result = train(iris_df, iris_schema, TrainConfig(hyperparams={"n_estimators": 5}))
    assert reg._describe(result).startswith("Random forest trained on 120 rows; test accuracy")
    result.n_production_rows = 30
    result.metrics.pop("accuracy")
    assert reg._describe(result) == "Random forest trained on 120 rows (30 from production)."


def test_pip_requirements_pin_scikit_learn() -> None:
    import sklearn

    assert f"scikit-learn=={sklearn.__version__}" in reg._pip_requirements()
