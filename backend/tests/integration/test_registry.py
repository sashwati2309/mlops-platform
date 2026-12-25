"""Integration tests for driftwise.core.registry against real MLflow stores."""

from __future__ import annotations

import os
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from driftwise.core import registry as reg
from driftwise.core.registry import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS,
    RegistryClient,
    RegistryError,
    RegistryNotFoundError,
    RegistryUnavailableError,
)
from driftwise.core.schema import DatasetSchema
from driftwise.core.training import TrainResult


def _features(iris_data: tuple[pd.DataFrame, DatasetSchema]) -> pd.DataFrame:
    df, schema = iris_data
    return df[schema.feature_names]


def test_log_training_run_registers_a_candidate(
    registry: RegistryClient,
    mlflow_store: dict[str, str],
    rf_result: TrainResult,
    iris_data: tuple[pd.DataFrame, DatasetSchema],
) -> None:
    _, schema = iris_data
    info = registry.log_training_run(
        "iris-log",
        rf_result,
        schema,
        tags={"trigger": "seed", "team": "ml"},
        dataset_info={"name": "iris", "n_rows": 150, "nested": {"skip": True}},
    )
    assert (info.name, info.version) == ("iris-log", 1)
    assert info.aliases == [CHALLENGER]
    assert info.status == reg.STATUS_CANDIDATE
    assert info.metrics == pytest.approx(rf_result.metrics)
    assert info.params["algorithm"] == "random_forest"
    assert info.params["n_estimators"] == "15"
    assert info.params["dataset.name"] == "iris"
    assert "dataset.nested" not in info.params
    assert info.tags[reg.TAG_TRIGGER] == "seed"
    assert info.tags["team"] == "ml"
    assert info.trigger == "seed"
    assert info.algorithm == "random_forest"
    assert info.n_train == rf_result.n_train
    assert info.n_production_rows == 0
    assert info.promoted_at is None
    assert info.description is not None
    assert info.description.startswith("Random forest trained on 120 rows")
    assert info.created_at.tzinfo is not None
    assert not info.is_champion

    assert info.run_id is not None
    run = registry.get_run(info.run_id)
    assert run.experiment_name == "driftwise/iris-log"
    assert run.model_name == "iris-log"
    assert run.model_version == 1
    assert run.tags[reg.TAG_TRIGGER] == "seed"
    assert run.status == "FINISHED"
    assert run.duration_s is not None
    assert run.duration_s >= 0

    matrix = registry.get_run_artifact_json(info.run_id, "confusion_matrix.json")
    assert matrix == {"class_names": list(schema.class_names), "matrix": rf_result.confusion_matrix}
    importance = registry.get_run_artifact_json(info.run_id, "feature_importance.json")
    assert importance == pytest.approx(rf_result.feature_importance)
    assert registry.get_run_artifact_json(info.run_id, "dataset.json") == {
        "name": "iris",
        "n_rows": 150,
        "nested": {"skip": True},
    }
    assert registry.get_run_artifact_json(info.run_id, "missing.json") is None
    assert registry.get_run_artifact_json(info.run_id, "nested/missing.json") is None
    assert registry.get_version_schema("iris-log", 1) == schema

    artifacts = registry.get_version_artifacts("iris-log", 1)
    assert artifacts["confusion_matrix"] == rf_result.confusion_matrix
    assert artifacts["class_names"] == list(schema.class_names)
    assert list(artifacts["feature_importance"]) == list(rf_result.feature_importance)
    assert artifacts["schema"] == schema.to_dict()

    files = registry.list_run_artifacts(info.run_id)
    assert {"confusion_matrix.json", "feature_importance.json", "schema.json"} <= set(files)

    # artifacts live under the configured local artifact root
    root = Path(mlflow_store["artifact_root"]).resolve()
    assert any(root.rglob("confusion_matrix.json"))
    assert "iris-log" in registry.list_registered_models()


def test_promotion_lifecycle_with_rollback(
    registry: RegistryClient,
    rf_result: TrainResult,
    lr_result: TrainResult,
    iris_data: tuple[pd.DataFrame, DatasetSchema],
) -> None:
    name = "iris-life"
    _, schema = iris_data
    assert registry.get_alias(name, CHAMPION) is None  # unknown model

    v1 = registry.log_training_run(name, rf_result, schema)
    promoted = registry.promote(name, v1.version, actor="alice", reason="first model")
    assert promoted.aliases == [CHAMPION]
    assert promoted.status == reg.STATUS_CHAMPION
    assert promoted.promoted_by == "alice"
    assert promoted.reason == "first model"
    assert promoted.promoted_at is not None
    assert registry.get_alias(name, CHALLENGER) is None
    assert registry.get_alias(name, PREVIOUS) is None

    again = registry.promote(name, v1.version, actor="bob", reason="again")
    assert again.promoted_by == "alice"  # idempotent: nothing changed
    assert again.promoted_at == promoted.promoted_at

    v2 = registry.log_training_run(name, lr_result, schema, tags={"driftwise.trigger": "drift"})
    assert v2.version == 2
    assert v2.trigger == "drift"
    assert registry.get_alias(name, CHALLENGER).version == 2  # type: ignore[union-attr]
    assert registry.get_alias(name, CHAMPION).version == 1  # type: ignore[union-attr]

    registry.promote(name, 2, actor="auto", reason="beats_champion")
    versions = registry.list_versions(name)
    assert [v.version for v in versions] == [2, 1]
    assert versions[0].aliases == [CHAMPION]
    assert versions[0].status == reg.STATUS_CHAMPION
    assert versions[1].aliases == [PREVIOUS]
    assert versions[1].status == reg.STATUS_ARCHIVED
    assert versions[0].metrics == pytest.approx(lr_result.metrics)

    # serving loads the champion through the alias
    champion = registry.load_model(name)
    proba = champion.predict_proba(_features(iris_data).head(5))
    assert proba.shape == (5, 3)
    np.testing.assert_allclose(proba, lr_result.model.predict_proba(_features(iris_data).head(5)))
    assert registry.load_model(name, 1).predict(_features(iris_data).head(3)).shape == (3,)
    assert registry.load_model(name, "2") is not None
    assert registry.load_model(name, PREVIOUS) is not None

    # rollback = promote the "previous" version
    rolled = registry.rollback(name, actor="alice")
    assert rolled.version == 1
    assert rolled.aliases == [CHAMPION]
    assert rolled.status == reg.STATUS_CHAMPION
    assert rolled.reason == "rollback"
    assert registry.get_alias(name, PREVIOUS).version == 2  # type: ignore[union-attr]
    assert registry.get_version(name, 2).status == reg.STATUS_ARCHIVED
    # rolling back again swaps the two versions back; an explicit version also works
    assert registry.rollback(name, actor="alice").version == 2
    assert registry.rollback(name, actor="alice", version=1, reason="pin v1").reason == "pin v1"


def test_rollback_without_previous(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    _, schema = iris_data
    registry.log_training_run("iris-norollback", rf_result, schema)
    registry.promote("iris-norollback", 1, actor="a", reason="r")
    with pytest.raises(RegistryError, match="no 'previous' version"):
        registry.rollback("iris-norollback", actor="a")


def test_promote_without_champion_clears_stale_previous(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    name = "iris-stale"
    _, schema = iris_data
    registry.log_training_run(name, rf_result, schema)
    registry.log_training_run(name, rf_result, schema)
    registry.promote(name, 1, actor="a", reason="r")
    registry.promote(name, 2, actor="a", reason="r")
    registry.client.delete_registered_model_alias(name, CHAMPION)  # manual edit in MLflow UI
    result = registry.promote(name, 1, actor="a", reason="r")
    assert result.aliases == [CHAMPION]
    assert registry.get_alias(name, PREVIOUS) is None


def test_promote_repairs_status_tag(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    name = "iris-repair"
    _, schema = iris_data
    registry.log_training_run(name, rf_result, schema)
    registry.promote(name, 1, actor="a", reason="r")
    registry.client.set_model_version_tag(name, "1", reg.TAG_STATUS, "candidate")
    registry.client.set_registered_model_alias(name, CHALLENGER, "1")
    fixed = registry.promote(name, 1, actor="a", reason="r")
    assert fixed.status == reg.STATUS_CHAMPION
    assert fixed.aliases == [CHAMPION]


def test_reject_flow(
    registry: RegistryClient,
    rf_result: TrainResult,
    lr_result: TrainResult,
    iris_data: tuple[pd.DataFrame, DatasetSchema],
) -> None:
    name = "iris-reject"
    _, schema = iris_data
    v1 = registry.log_training_run(name, rf_result, schema)
    registry.promote(name, v1.version, actor="a", reason="first")
    v2 = registry.log_training_run(name, lr_result, schema)
    rejected = registry.reject(name, v2.version, reason="did_not_beat_champion")
    assert rejected.status == reg.STATUS_REJECTED
    assert rejected.reason == "did_not_beat_champion"
    assert rejected.aliases == []
    assert reg.TAG_REJECTED_AT in rejected.tags
    assert registry.get_alias(name, CHAMPION).version == 1  # type: ignore[union-attr]
    with pytest.raises(RegistryError, match="is the champion"):
        registry.reject(name, 1, reason="nope")
    # a rejected version can still be promoted manually
    assert registry.promote(name, 2, actor="a", reason="manual").status == reg.STATUS_CHAMPION


def test_runs_experiments_and_metric_history(
    registry: RegistryClient, gb_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    _, schema = iris_data
    info = registry.log_training_run(
        "iris-runs", gb_result, schema, experiment_name="custom/iris-runs", run_name="gb-run"
    )
    assert info.run_id is not None
    experiments = {e["name"]: e for e in registry.list_experiments()}
    assert experiments["custom/iris-runs"]["n_runs"] == 1
    assert experiments["custom/iris-runs"]["last_run_at"] is not None
    assert "Default" not in experiments

    runs = registry.list_runs(experiment_names=["custom/iris-runs"])
    assert [r.run_name for r in runs] == ["gb-run"]
    assert runs[0].experiment_name == "custom/iris-runs"
    assert registry.list_runs(experiment_names=["does-not-exist"]) == []
    by_model = registry.list_runs(model_name="iris-runs")
    assert [r.run_id for r in by_model] == [info.run_id]
    all_runs = registry.list_runs(max_results=1000)
    assert info.run_id in {r.run_id for r in all_runs}
    starts = [r.start_time for r in all_runs]
    assert starts == sorted(starts, reverse=True)

    history = registry.get_metric_history(info.run_id, "accuracy")
    assert history[0]["step"] == 0
    assert history[0]["value"] == pytest.approx(gb_result.metrics["accuracy"])
    loss = registry.get_metric_history(info.run_id, "train_loss")
    assert [p["step"] for p in loss] == list(range(12))
    assert loss[0]["value"] > loss[-1]["value"]  # boosting reduces training loss


def test_not_found_errors(registry: RegistryClient) -> None:
    with pytest.raises(RegistryNotFoundError):
        registry.get_version("no-such-model", 1)
    with pytest.raises(RegistryNotFoundError):
        registry.list_versions("no-such-model")
    with pytest.raises(RegistryNotFoundError):
        registry.promote("no-such-model", 1, actor="a", reason="r")
    with pytest.raises(RegistryNotFoundError):
        registry.reject("no-such-model", 1, reason="r")
    with pytest.raises(RegistryError):
        registry.get_run("0" * 32)
    with pytest.raises(RegistryError):
        registry.load_model("no-such-model", "champion")


def test_ping_local(registry: RegistryClient) -> None:
    assert registry.ping() >= 0
    assert "sqlite" in repr(registry)


def test_fluent_uris_are_restored(registry: RegistryClient) -> None:
    before = mlflow.get_tracking_uri()
    with registry._fluent():
        assert mlflow.get_tracking_uri() == registry.tracking_uri
    assert mlflow.get_tracking_uri() == before


def test_creates_parent_directories(tmp_path: Path) -> None:
    db = tmp_path / "deep" / "dir" / "mlflow.db"
    client = RegistryClient("sqlite:///" + db.as_posix(), artifact_root=str(tmp_path / "a" / "b"))
    assert db.parent.is_dir()
    assert (tmp_path / "a" / "b").is_dir()
    assert client.artifact_root == str(tmp_path / "a" / "b")


def test_requires_tracking_uri() -> None:
    with pytest.raises(RegistryError, match="tracking_uri"):
        RegistryClient("")


def test_unreachable_server_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    client = RegistryClient("http://127.0.0.1:9", artifact_root="ignored")
    assert client.is_remote
    started = time.monotonic()
    with pytest.raises(RegistryUnavailableError, match="unreachable"):
        client.ping()
    with pytest.raises(RegistryUnavailableError):
        client.list_registered_models()
    assert time.monotonic() - started < 20


def test_error_translation_helpers() -> None:
    from mlflow.exceptions import MlflowException

    assert isinstance(reg._translate(MlflowException("x"), "act"), RegistryError)
    original = RegistryNotFoundError("gone")
    assert reg._translate(original, "act") is original
    assert isinstance(reg._translate(ConnectionError("down"), "act"), RegistryUnavailableError)

    @reg._wrap_errors("do thing")
    def boom() -> None:
        raise RuntimeError("Connection refused by host")

    with pytest.raises(RegistryUnavailableError):
        boom()

    @reg._wrap_errors("do thing")
    def bug() -> None:
        raise KeyError("unrelated")

    with pytest.raises(KeyError):
        bug()


def test_remote_server_round_trip(
    mlflow_server: str,
    rf_result: TrainResult,
    iris_data: tuple[pd.DataFrame, DatasetSchema],
    tmp_path: Path,
) -> None:
    _, schema = iris_data
    unused_root = tmp_path / "not-used"
    client = RegistryClient(mlflow_server, artifact_root=str(unused_root))
    assert client.ping() > 0
    info = client.log_training_run("iris-remote", rf_result, schema, tags={"trigger": "api"})
    assert info.aliases == [CHALLENGER]
    client.promote("iris-remote", info.version, actor="ci", reason="first")
    assert client.get_alias("iris-remote", CHAMPION).version == 1  # type: ignore[union-attr]
    model = client.load_model("iris-remote")
    assert model.predict_proba(_features(iris_data).head(2)).shape == (2, 3)
    assert (
        client.get_version_artifacts("iris-remote", 1)["confusion_matrix"]
        == rf_result.confusion_matrix
    )
    assert client.list_experiments()[0]["artifact_location"].startswith("mlflow-artifacts:")
    assert not unused_root.exists()  # the server, not the client, owns artifacts


def test_environment_is_quiet() -> None:
    assert os.environ.get("MLFLOW_DISABLE_TELEMETRY") == "true"


def test_versions_without_runs_and_nested_artifacts(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    name = "iris-edge"
    _, schema = iris_data
    v1 = registry.log_training_run(name, rf_result, schema)
    assert v1.run_id is not None
    model_id = registry.client.get_model_version(name, "1").source.removeprefix("models:/")
    source = registry.client.get_logged_model(model_id).artifact_location
    # a version registered by hand from plain files, without a run
    bare = registry.client.create_model_version(name, source)
    info = registry.get_version(name, int(bare.version))
    assert info.run_id is None
    assert info.metrics == {}
    assert registry.get_version_artifacts(name, info.version) == {
        "confusion_matrix": None,
        "class_names": None,
        "feature_importance": None,
        "schema": None,
    }
    assert registry.get_version_schema(name, info.version) is None
    assert info.status == reg.STATUS_CANDIDATE

    # nested artifact folders are listed recursively
    registry.client.log_dict(v1.run_id, {"a": 1}, "reports/extra/info.json")
    assert "reports/extra/info.json" in registry.list_run_artifacts(v1.run_id)
    assert registry.get_run_artifact_json(v1.run_id, "reports/extra/info.json") == {"a": 1}


def test_deleted_experiment_is_restored(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    _, schema = iris_data
    registry.log_training_run("iris-restore", rf_result, schema)
    experiment = registry.client.get_experiment_by_name("driftwise/iris-restore")
    assert experiment is not None
    registry.client.delete_experiment(experiment.experiment_id)
    info = registry.log_training_run("iris-restore", rf_result, schema)
    assert info.version == 2
    restored = registry.client.get_experiment(experiment.experiment_id)
    assert restored.lifecycle_stage == "active"


def test_experiment_creation_race(
    registry: RegistryClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlflow.exceptions import MlflowException

    real_create = registry.client.create_experiment

    def racing_create(name: str, artifact_location: str | None = None) -> str:
        real_create(name, artifact_location=artifact_location)  # another worker wins
        raise MlflowException("already exists")

    monkeypatch.setattr(registry.client, "create_experiment", racing_create)
    experiment_id = registry._ensure_experiment("race/experiment")
    assert registry.client.get_experiment(experiment_id).name == "race/experiment"

    def failing_create(name: str, artifact_location: str | None = None) -> str:
        raise MlflowException("database is locked")

    monkeypatch.setattr(registry.client, "create_experiment", failing_create)
    with pytest.raises(MlflowException):
        registry._ensure_experiment("race/never-created")


def test_concurrent_promotions_leave_exactly_one_champion(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    """R-03: eight racing promote calls must never leave two versions tagged ``champion``."""
    import threading

    name = "iris-race"
    _, schema = iris_data
    for _ in range(3):
        registry.log_training_run(name, rf_result, schema)
    start = threading.Barrier(8)
    errors: list[BaseException] = []

    def promote(version: int) -> None:
        start.wait()
        try:
            registry.promote(name, version, actor=f"t{version}", reason="race")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=promote, args=(1 + i % 3,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors
    versions = registry.list_versions(name)
    champions = [v.version for v in versions if v.status == reg.STATUS_CHAMPION]
    holders = [v.version for v in versions if CHAMPION in v.aliases]
    assert len(holders) == 1
    assert champions == holders
    # the stored tags agree with the alias as well (the lock serialises the read-modify-write)
    tagged = [v.version for v in versions if v.tags.get(reg.TAG_STATUS) == reg.STATUS_CHAMPION]
    assert tagged == holders


def test_status_is_derived_from_the_champion_alias(
    registry: RegistryClient, rf_result: TrainResult, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    """A stale ``champion`` tag (another process, a manual edit) never contradicts the alias."""
    name = "iris-derived"
    _, schema = iris_data
    registry.log_training_run(name, rf_result, schema)
    registry.log_training_run(name, rf_result, schema)
    registry.promote(name, 2, actor="a", reason="r")
    registry.client.set_model_version_tag(name, "1", reg.TAG_STATUS, reg.STATUS_CHAMPION)
    assert registry.get_version(name, 1).status == reg.STATUS_ARCHIVED
    statuses = {v.version: v.status for v in registry.list_versions(name)}
    assert statuses == {2: reg.STATUS_CHAMPION, 1: reg.STATUS_ARCHIVED}
    # and a version holding the alias reads as champion even if its tag says otherwise
    registry.client.set_model_version_tag(name, "2", reg.TAG_STATUS, "candidate")
    assert registry.get_version(name, 2).status == reg.STATUS_CHAMPION


def test_promotion_lock_is_per_model_and_reentrant(registry: RegistryClient) -> None:
    lock = registry.model_lock("a")
    assert registry.model_lock("a") is lock
    assert registry.model_lock("b") is not lock
    with lock, registry.model_lock("a"):  # re-entrant: rollback -> promote nests
        pass
