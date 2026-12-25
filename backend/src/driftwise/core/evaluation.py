"""Model evaluation: classification metrics, confusion matrices and importances.

Every function here is robust to the realities of production data: a test window
may not contain every class, and a model may have been trained on a subset of the
schema's classes. Probabilities are always expanded to the full set of schema
classes before they are scored.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from driftwise.core.schema import DatasetSchema

__all__ = [
    "METRIC_DIRECTIONS",
    "compute_confusion_matrix",
    "confusion_matrix_encoded",
    "evaluate",
    "feature_importance",
    "predict_proba_full",
    "score_encoded",
]

#: ``True`` when a larger value is better. Used by the promotion gate and the UI.
METRIC_DIRECTIONS: dict[str, bool] = {
    "accuracy": True,
    "f1_macro": True,
    "precision_macro": True,
    "recall_macro": True,
    "roc_auc_ovr": True,
    "log_loss": False,
}


def _final_estimator(model: Any) -> Any:
    steps = getattr(model, "steps", None)
    return steps[-1][1] if steps else model


def predict_proba_full(model: Any, x: pd.DataFrame, n_classes: int) -> np.ndarray:
    """``predict_proba`` expanded to ``n_classes`` columns in schema order.

    A model trained on a subset of classes only returns columns for the classes it
    saw (``model.classes_``); the missing classes get probability 0.
    """
    proba = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = getattr(_final_estimator(model), "classes_", None)
    if classes is None:
        classes = getattr(model, "classes_", np.arange(proba.shape[1]))
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    for column, cls in enumerate(np.asarray(classes).astype(int)):
        if 0 <= cls < n_classes:
            full[:, cls] = proba[:, column]
    return full


def _roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float | None:
    present = np.unique(y_true)
    if present.size < 2:
        return None
    if proba.shape[1] == 2:
        return float(roc_auc_score(y_true, proba[:, 1]))
    sub = proba[:, present]
    totals = sub.sum(axis=1, keepdims=True)
    # Rows where the model put no mass on any present class carry no ranking signal.
    sub = np.divide(sub, totals, out=np.full_like(sub, 1.0 / present.size), where=totals > 0)
    if present.size == 2:
        return float(roc_auc_score(y_true == present[1], sub[:, 1]))
    return float(roc_auc_score(y_true, sub, multi_class="ovr", labels=present))


def evaluate(model: Any, df: pd.DataFrame, schema: DatasetSchema) -> dict[str, float]:
    """Score a fitted classifier on a labeled frame.

    Returns ``accuracy``, ``f1_macro``, ``precision_macro``, ``recall_macro`` and,
    when the model exposes ``predict_proba``, ``log_loss`` and ``roc_auc_ovr``.
    Macro averages use the classes present in the labels or the predictions;
    ``roc_auc_ovr`` is omitted when the labels contain a single class.
    """
    data = schema.validate_frame(df, require_target=True)
    if len(data) == 0:
        raise ValueError("cannot evaluate on an empty frame")
    return score_encoded(
        model, data[schema.feature_names], data[schema.target].to_numpy(dtype=np.int64), schema
    )


def score_encoded(
    model: Any, x: pd.DataFrame, y_true: np.ndarray, schema: DatasetSchema
) -> dict[str, float]:
    """:func:`evaluate` on features and already-encoded class indices (no label parsing)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(model.predict(x)).astype(np.int64)
    labels = np.union1d(y_true, y_pred)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
    }
    if hasattr(model, "predict_proba"):
        proba = predict_proba_full(model, x, schema.n_classes)
        metrics["log_loss"] = float(log_loss(y_true, proba, labels=list(range(schema.n_classes))))
        auc = _roc_auc(y_true, proba)
        if auc is not None:
            metrics["roc_auc_ovr"] = auc
    return {k: v for k, v in metrics.items() if math.isfinite(v)}


def compute_confusion_matrix(
    model: Any, df: pd.DataFrame, schema: DatasetSchema
) -> list[list[int]]:
    """Confusion matrix over *all* schema classes: rows = true, columns = predicted."""
    data = schema.validate_frame(df, require_target=True)
    return confusion_matrix_encoded(
        model, data[schema.feature_names], data[schema.target].to_numpy(dtype=np.int64), schema
    )


def confusion_matrix_encoded(
    model: Any, x: pd.DataFrame, y_true: np.ndarray, schema: DatasetSchema
) -> list[list[int]]:
    """:func:`compute_confusion_matrix` on features and already-encoded class indices."""
    y_pred = np.asarray(model.predict(x)).astype(np.int64)
    matrix = confusion_matrix(
        np.asarray(y_true, dtype=np.int64), y_pred, labels=list(range(schema.n_classes))
    )
    return [[int(v) for v in row] for row in matrix]


def feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    """Model-native importances normalised to sum to 1, sorted descending.

    Tree ensembles use ``feature_importances_``; linear models use the mean absolute
    coefficient across classes (inputs are standardised in the pipeline, so the
    magnitudes are comparable). Falls back to uniform weights when the model has
    neither or all importances are zero.
    """
    estimator = _final_estimator(model)
    raw: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "coef_"):
        coef = np.atleast_2d(np.asarray(estimator.coef_, dtype=np.float64))
        raw = np.abs(coef).mean(axis=0)
    if raw is None or raw.shape[0] != len(feature_names):
        raw = np.ones(len(feature_names), dtype=np.float64)
    raw = np.where(np.isfinite(raw), np.abs(raw), 0.0)
    total = float(raw.sum())
    weights = raw / total if total > 0 else np.full(len(feature_names), 1.0 / len(feature_names))
    order = np.argsort(-weights, kind="stable")
    return {feature_names[i]: float(weights[i]) for i in order}
