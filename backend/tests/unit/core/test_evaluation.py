"""Tests for driftwise.core.evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from driftwise.core.evaluation import (
    METRIC_DIRECTIONS,
    compute_confusion_matrix,
    evaluate,
    feature_importance,
    predict_proba_full,
)
from driftwise.core.schema import DatasetSchema


@pytest.fixture
def forest(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=20, random_state=0)
    return model.fit(iris_df[iris_schema.feature_names], iris_df["species"])


class PredictOnly:
    """A classifier without predict_proba."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(x), dtype=int)


class FixedProba:
    """Returns fixed probabilities over a subset of classes."""

    def __init__(self, classes: list[int], proba: np.ndarray) -> None:
        self.classes_ = np.asarray(classes)
        self._proba = proba

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self._proba[: len(x)], axis=1)]

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return self._proba[: len(x)]


def test_metric_directions() -> None:
    assert METRIC_DIRECTIONS["log_loss"] is False
    assert METRIC_DIRECTIONS["accuracy"] is True


def test_evaluate_full(forest: Any, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    metrics = evaluate(forest, iris_df, iris_schema)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc_ovr"] == pytest.approx(1.0)
    assert metrics["log_loss"] < 0.2


def test_evaluate_accepts_class_names(
    forest: Any, iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    named = iris_df.copy()
    named["species"] = iris_schema.decode_labels(named["species"])
    assert evaluate(forest, named, iris_schema) == evaluate(forest, iris_df, iris_schema)


def test_evaluate_window_with_missing_classes(
    forest: Any, iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    window = iris_df[iris_df["species"] != 0]  # two of three classes present
    metrics = evaluate(forest, window, iris_schema)
    assert "roc_auc_ovr" in metrics
    assert np.isfinite(metrics["log_loss"])
    single = iris_df[iris_df["species"] == 1]
    metrics = evaluate(forest, single, iris_schema)
    assert "roc_auc_ovr" not in metrics
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_evaluate_multiclass_subset_auc(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    # 4-class schema, 3 classes present: exercises the OvR branch on a class subset
    schema = DatasetSchema(
        features=iris_schema.features, target="species", class_names=("a", "b", "c", "d")
    )
    model = DummyClassifier(strategy="stratified", random_state=0).fit(
        iris_df[schema.feature_names], iris_df["species"]
    )
    metrics = evaluate(model, iris_df, schema)
    assert 0.0 <= metrics["roc_auc_ovr"] <= 1.0


def test_evaluate_zero_mass_rows(iris_schema: DatasetSchema, iris_df: pd.DataFrame) -> None:
    # model only knows class 2; labels are classes 0 and 1 -> no mass on present classes
    proba = np.ones((150, 1))
    model = FixedProba([2], proba)
    window = iris_df[iris_df["species"] != 2]
    metrics = evaluate(model, window, iris_schema)
    assert metrics["roc_auc_ovr"] == pytest.approx(0.5)
    assert metrics["accuracy"] == 0.0


def test_evaluate_without_predict_proba(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    metrics = evaluate(PredictOnly(), iris_df, iris_schema)
    assert set(metrics) == {"accuracy", "f1_macro", "precision_macro", "recall_macro"}
    assert metrics["accuracy"] == pytest.approx(1 / 3)


def test_evaluate_empty(forest: Any, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    with pytest.raises(ValueError, match="empty"):
        evaluate(forest, iris_df.head(0), iris_schema)


def test_predict_proba_full_expands_classes(
    iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    proba = np.tile([0.3, 0.7], (5, 1))
    full = predict_proba_full(FixedProba([0, 2], proba), iris_df.head(5), 3)
    np.testing.assert_allclose(full[0], [0.3, 0.0, 0.7])
    # a class index outside the schema is ignored
    full = predict_proba_full(FixedProba([0, 5], proba), iris_df.head(5), 3)
    np.testing.assert_allclose(full[0], [0.3, 0.0, 0.0])

    class NoClasses:
        def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
            return np.tile([0.5, 0.5], (len(x), 1))

    np.testing.assert_allclose(predict_proba_full(NoClasses(), iris_df.head(2), 2), 0.5)


def test_confusion_matrix(forest: Any, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    matrix = compute_confusion_matrix(forest, iris_df, iris_schema)
    assert matrix == [[50, 0, 0], [0, 50, 0], [0, 0, 50]]
    assert all(isinstance(v, int) for row in matrix for v in row)


class TestFeatureImportance:
    def test_tree_importance(self, forest: Any, iris_schema: DatasetSchema) -> None:
        weights = feature_importance(forest, iris_schema.feature_names)
        assert sum(weights.values()) == pytest.approx(1.0)
        assert next(iter(weights)) in {"petal_length", "petal_width"}

    def test_linear_coefficients(self) -> None:
        class Linear:
            coef_ = np.array([[1.0, -3.0], [1.0, 1.0]])

        assert feature_importance(Linear(), ["a", "b"]) == {
            "b": pytest.approx(2 / 3),
            "a": pytest.approx(1 / 3),
        }

    def test_fallbacks(self) -> None:
        assert feature_importance(PredictOnly(), ["a", "b"]) == {"a": 0.5, "b": 0.5}

        class Zero:
            feature_importances_ = np.zeros(2)

        assert feature_importance(Zero(), ["a", "b"]) == {"a": 0.5, "b": 0.5}

        class WrongShape:
            feature_importances_ = np.ones(3)

        assert feature_importance(WrongShape(), ["a", "b"]) == {"a": 0.5, "b": 0.5}
