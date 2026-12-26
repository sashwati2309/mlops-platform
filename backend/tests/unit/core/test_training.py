"""Tests for driftwise.core.training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftwise.core.datasets import SOURCE_COLUMN, build_training_frame, load_builtin, split
from driftwise.core.schema import DatasetSchema
from driftwise.core.training import (
    ALGORITHM_LABELS,
    ALGORITHMS,
    DEFAULT_HYPERPARAMS,
    TrainConfig,
    build_pipeline,
    resolve_hyperparams,
    train,
)

FAST = {
    "random_forest": {"n_estimators": 25},
    "gradient_boosting": {"n_estimators": 25},
    "logistic_regression": {},
}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_trains_every_algorithm(
    algorithm: str, iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    result = train(
        iris_df, iris_schema, TrainConfig(algorithm=algorithm, hyperparams=FAST[algorithm])
    )  # type: ignore[arg-type]
    assert result.algorithm == algorithm
    assert set(result.metrics) == {
        "accuracy",
        "f1_macro",
        "precision_macro",
        "recall_macro",
        "log_loss",
        "roc_auc_ovr",
    }
    assert result.metrics["accuracy"] > 0.85
    assert (result.n_train, result.n_test) == (120, 30)
    assert result.class_names == ["setosa", "versicolor", "virginica"]
    assert np.asarray(result.confusion_matrix).sum() == 30
    assert sum(result.feature_importance.values()) == pytest.approx(1.0)
    weights = list(result.feature_importance.values())
    assert weights == sorted(weights, reverse=True)
    assert result.params["algorithm"] == algorithm
    assert result.params["n_train"] == 120
    assert SOURCE_COLUMN not in result.model.feature_names_in_
    proba = result.model.predict_proba(iris_df[iris_schema.feature_names].head(3))
    assert proba.shape == (3, 3)
    assert algorithm in ALGORITHM_LABELS


def test_logistic_regression_is_scaled(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    result = train(iris_df, iris_schema, TrainConfig(algorithm="logistic_regression"))
    assert [name for name, _ in result.model.steps] == ["scaler", "model"]
    rf = build_pipeline("random_forest")
    assert [name for name, _ in rf.steps] == ["model"]


def test_deterministic(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    cfg = TrainConfig(algorithm="random_forest", hyperparams={"n_estimators": 30}, seed=3)
    a = train(iris_df, iris_schema, cfg)
    b = train(iris_df, iris_schema, cfg)
    assert a.metrics == b.metrics
    assert a.feature_importance == b.feature_importance
    X = iris_df[iris_schema.feature_names]
    np.testing.assert_array_equal(a.model.predict_proba(X), b.model.predict_proba(X))
    c = train(iris_df, iris_schema, TrainConfig(hyperparams={"n_estimators": 30}, seed=4))
    assert not c.test_df.equals(a.test_df)


def test_counts_production_rows(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    feedback = iris_df.sample(60, random_state=1).reset_index(drop=True)
    frame = build_training_frame(iris_df, feedback, iris_schema)
    result = train(frame, iris_schema, TrainConfig(hyperparams={"n_estimators": 10}))
    assert result.n_production_rows == (result.train_df[SOURCE_COLUMN] == "production").sum()
    total = result.n_production_rows + result.params["n_production_rows_test"]
    assert total == 60
    assert result.params["n_production_rows"] == result.n_production_rows
    assert 0 < result.n_production_rows < 60


def test_drops_rows_with_missing_features(
    iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    df = iris_df.copy()
    df.loc[:9, "sepal_length"] = np.nan
    result = train(df, iris_schema, TrainConfig(hyperparams={"n_estimators": 10}))
    assert result.n_train + result.n_test == 140
    assert result.n_production_rows == 0


def test_binary_dataset() -> None:
    df, schema = load_builtin("breast_cancer")
    result = train(df, schema, TrainConfig(algorithm="logistic_regression"))
    assert result.metrics["roc_auc_ovr"] > 0.95
    assert len(result.confusion_matrix) == 2


@pytest.mark.parametrize("labels", [(1, 2), (0, 1), ("no", "yes"), (3, 5)])
def test_labels_from_data_train_and_evaluate(labels: tuple[object, object]) -> None:
    """R-04: integer labels other than 0..k-1 (and strings) train, score and re-score cleanly."""
    from driftwise.core.datasets import infer_schema
    from driftwise.core.evaluation import evaluate

    rng = np.random.default_rng(0)
    n = 80
    y = np.array([labels[i % 2] for i in range(n)], dtype=object)
    x = rng.normal(size=n) + np.array([0.0 if v == labels[0] else 3.0 for v in y])
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "label": list(y)})
    schema = infer_schema(df, "label")
    assert schema.class_names == tuple(str(v) for v in labels)
    result = train(df, schema, TrainConfig(hyperparams={"n_estimators": 10}))
    assert result.metrics["accuracy"] > 0.8
    assert set(result.test_df["label"]) <= set(schema.class_names)
    # the hold-out can be scored again by the public function (as the promotion gate does)
    assert evaluate(result.model, result.test_df, schema) == pytest.approx(result.metrics)


def test_model_trained_on_class_subset(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    subset = iris_df[iris_df["species"] != 2]
    result = train(subset, iris_schema, TrainConfig(hyperparams={"n_estimators": 10}))
    assert len(result.confusion_matrix) == 3
    assert result.confusion_matrix[2] == [0, 0, 0]
    assert "log_loss" in result.metrics


class TestHyperparams:
    def test_defaults_and_overrides(self) -> None:
        resolved = resolve_hyperparams("random_forest", {"n_estimators": 5})
        assert resolved["n_estimators"] == 5
        assert resolved["max_features"] == DEFAULT_HYPERPARAMS["random_forest"]["max_features"]
        assert resolve_hyperparams("gradient_boosting") == DEFAULT_HYPERPARAMS["gradient_boosting"]

    def test_unknown_hyperparameter(self) -> None:
        with pytest.raises(ValueError, match="unknown hyperparameters for random_forest: bogus"):
            resolve_hyperparams("random_forest", {"bogus": 1})

    def test_unknown_algorithm(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="unknown algorithm"):
            resolve_hyperparams("svm")
        with pytest.raises(ValueError, match="unknown algorithm"):
            train(iris_df, iris_schema, TrainConfig(algorithm="svm"))  # type: ignore[arg-type]

    def test_logistic_regression_accepts_c(self) -> None:
        resolved = resolve_hyperparams("logistic_regression", {"C": 0.5})
        assert "C" not in resolved or resolved["C"] == 0.5
        if "alpha" in resolved:
            assert resolved["alpha"] == pytest.approx(2.0)


class TestTrainErrors:
    def test_single_class(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="at least two classes"):
            train(iris_df[iris_df["species"] == 0], iris_schema)

    def test_single_class_in_train_split(
        self, iris_schema: DatasetSchema, iris_df: pd.DataFrame
    ) -> None:
        # two classes overall but the minority class cannot reach the training split
        df = pd.concat(
            [iris_df[iris_df["species"] == 0].head(20), iris_df[iris_df["species"] == 1].head(1)]
        ).reset_index(drop=True)
        seed = next(
            s
            for s in range(100)
            if split(df, iris_schema, test_size=0.1, seed=s)[1]["species"].eq(1).any()
        )
        with pytest.raises(ValueError, match="single class"):
            train(df, iris_schema, TrainConfig(test_size=0.1, seed=seed))
