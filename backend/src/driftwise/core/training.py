"""Training: deterministic scikit-learn pipelines for tabular classification.

``train()`` takes a frame produced by :func:`~driftwise.core.datasets.build_training_frame`
(or any frame matching the schema), performs a stratified split, fits a pipeline,
and returns everything the registry needs to log a fully-described model version.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, cast, get_args

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from driftwise.core.datasets import SOURCE_COLUMN, SOURCE_PRODUCTION, split
from driftwise.core.evaluation import (
    confusion_matrix_encoded,
    feature_importance,
    score_encoded,
)
from driftwise.core.schema import DatasetSchema

__all__ = [
    "ALGORITHMS",
    "ALGORITHM_LABELS",
    "DEFAULT_HYPERPARAMS",
    "Algorithm",
    "TrainConfig",
    "TrainResult",
    "build_pipeline",
    "resolve_hyperparams",
    "split_for_training",
    "train",
    "validate_hyperparams",
]

Algorithm = Literal["random_forest", "gradient_boosting", "logistic_regression"]
ALGORITHMS: tuple[Algorithm, ...] = get_args(Algorithm)

#: Human-readable names for the console.
ALGORITHM_LABELS: dict[Algorithm, str] = {
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "logistic_regression": "Logistic regression",
}

# scikit-learn 1.10 replaced LogisticRegression's ``C`` with ``alpha = 1 / C``.
_LR_USES_ALPHA = "alpha" in LogisticRegression().get_params()
_LR_STRENGTH: dict[str, Any] = {"alpha": 1.0} if _LR_USES_ALPHA else {"C": 1.0}

DEFAULT_HYPERPARAMS: dict[Algorithm, dict[str, Any]] = {
    "random_forest": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None,
    },
    "gradient_boosting": {
        "n_estimators": 150,
        "learning_rate": 0.1,
        "max_depth": 3,
        "subsample": 1.0,
        "min_samples_leaf": 1,
    },
    "logistic_regression": {
        **_LR_STRENGTH,
        "max_iter": 1000,
        "class_weight": None,
    },
}

_ESTIMATORS: dict[Algorithm, type[ClassifierMixin]] = {
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "logistic_regression": LogisticRegression,
}
_NEEDS_SCALING: frozenset[Algorithm] = frozenset({"logistic_regression"})


@dataclass
class TrainConfig:
    """What to train. ``hyperparams`` are merged over :data:`DEFAULT_HYPERPARAMS`."""

    algorithm: Algorithm = "random_forest"
    hyperparams: dict[str, Any] = field(default_factory=dict)
    test_size: float = 0.2
    seed: int = 42


@dataclass
class TrainResult:
    """Everything produced by a training run."""

    model: Pipeline
    metrics: dict[str, float]
    params: dict[str, Any]
    confusion_matrix: list[list[int]]
    class_names: list[str]
    feature_importance: dict[str, float]
    n_train: int
    n_test: int
    n_production_rows: int
    train_df: pd.DataFrame  # features, target (class names) and ``_source``
    test_df: pd.DataFrame  # the hold-out, same columns: pass it to ``evaluate`` as is

    @property
    def algorithm(self) -> str:
        return str(self.params.get("algorithm", ""))


def _translate_regularisation(overrides: dict[str, Any]) -> dict[str, Any]:
    """Accept both ``C`` and ``alpha`` for logistic regression on any sklearn version."""
    if _LR_USES_ALPHA and "C" in overrides:
        strength = float(overrides.pop("C"))
        overrides.setdefault("alpha", 1.0 / strength)
    elif not _LR_USES_ALPHA and "alpha" in overrides:  # pragma: no cover - sklearn < 1.10
        overrides.setdefault("C", 1.0 / float(overrides.pop("alpha")))
    return overrides


def resolve_hyperparams(algorithm: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge ``overrides`` over the defaults, rejecting unknown parameter names."""
    if algorithm not in _ESTIMATORS:
        raise ValueError(f"unknown algorithm {algorithm!r}; choose from {', '.join(ALGORITHMS)}")
    algo: Algorithm = algorithm  # narrowed by the membership test above
    overrides = dict(overrides or {})
    if algo == "logistic_regression":
        overrides = _translate_regularisation(overrides)
    resolved = {**DEFAULT_HYPERPARAMS[algo], **overrides}
    valid = set(_ESTIMATORS[algo]().get_params()) - {"random_state"}
    unknown = sorted(set(resolved) - valid)
    if unknown:
        raise ValueError(f"unknown hyperparameters for {algorithm}: {', '.join(unknown)}")
    return resolved


def validate_hyperparams(algorithm: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve ``overrides`` and check names, types and ranges without training anything.

    Unknown names raise as in :func:`resolve_hyperparams`; values are checked with scikit-learn's
    own parameter validation (the same check ``fit`` would run), so ``n_estimators=-5`` or
    ``max_depth="deep"`` fail here, at enqueue time, instead of in a background job. Returns the
    resolved hyperparameters; raises ``ValueError`` with scikit-learn's message.
    """
    params = resolve_hyperparams(algorithm, overrides)
    algo = cast(Algorithm, algorithm)
    try:
        estimator = _ESTIMATORS[algo](**params)
        check = getattr(estimator, "_validate_params", None)
        if check is not None:  # scikit-learn >= 1.2
            check()
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    return params


def build_pipeline(
    algorithm: str, hyperparams: dict[str, Any] | None = None, *, seed: int = 42
) -> Pipeline:
    """Build an unfitted pipeline: ``[StandardScaler,] model``."""
    params = resolve_hyperparams(algorithm, hyperparams)
    algo = cast(Algorithm, algorithm)
    estimator = _ESTIMATORS[algo](**params, random_state=seed)
    steps: list[tuple[str, Any]] = []
    if algo in _NEEDS_SCALING:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def split_for_training(
    df: pd.DataFrame, schema: DatasetSchema, *, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training and hold-out rows :func:`train` uses, with encoded integer targets.

    Validates ``df`` against the schema, keeps an optional ``_source`` column, drops rows with
    missing feature values and splits with :func:`~driftwise.core.datasets.split`. The same
    ``seed`` gives the same split, which lets tuning search on the training rows only and leave
    the hold-out for the final comparison with the champion.
    """
    data = schema.validate_frame(df, require_target=True)
    if SOURCE_COLUMN in df.columns:
        data[SOURCE_COLUMN] = df[SOURCE_COLUMN].to_numpy()
    else:
        data[SOURCE_COLUMN] = "reference"
    data = data.dropna(subset=schema.feature_names).reset_index(drop=True)
    data[schema.target] = data[schema.target].astype(np.int64)

    if data[schema.target].nunique() < 2:
        raise ValueError("training data must contain at least two classes")
    train_df, test_df = split(data, schema, test_size=test_size, seed=seed)
    if train_df[schema.target].nunique() < 2:
        raise ValueError("training split contains a single class; add more data")
    return train_df, test_df


def train(
    df: pd.DataFrame, schema: DatasetSchema, config: TrainConfig | None = None
) -> TrainResult:
    """Train and evaluate a classifier. Deterministic for a fixed ``config.seed``.

    ``df`` must contain the schema's features and target; an optional ``_source``
    column (from :func:`build_training_frame`) is kept out of the features and used
    to count production rows. Rows with missing feature values are dropped.
    """
    config = config or TrainConfig()
    hyperparams = resolve_hyperparams(config.algorithm, config.hyperparams)
    train_df, test_df = split_for_training(df, schema, test_size=config.test_size, seed=config.seed)

    features = schema.feature_names
    model = build_pipeline(config.algorithm, hyperparams, seed=config.seed)
    model.fit(train_df[features], train_df[schema.target].to_numpy())

    n_production = int((train_df[SOURCE_COLUMN] == SOURCE_PRODUCTION).sum())
    n_production_test = int((test_df[SOURCE_COLUMN] == SOURCE_PRODUCTION).sum())
    params: dict[str, Any] = {
        "algorithm": config.algorithm,
        **hyperparams,
        "seed": config.seed,
        "test_size": config.test_size,
        "n_features": len(features),
        "n_classes": schema.n_classes,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_production_rows": n_production,
        "n_production_rows_test": n_production_test,
    }
    x_test, y_test = test_df[features], test_df[schema.target].to_numpy(dtype=np.int64)
    return TrainResult(
        model=model,
        metrics=score_encoded(model, x_test, y_test, schema),
        params=params,
        confusion_matrix=confusion_matrix_encoded(model, x_test, y_test, schema),
        class_names=list(schema.class_names),
        feature_importance=feature_importance(model, features),
        n_train=len(train_df),
        n_test=len(test_df),
        n_production_rows=n_production,
        train_df=_with_class_names(train_df, schema),
        test_df=_with_class_names(test_df, schema),
    )


def _with_class_names(frame: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """A copy whose target holds class names, so it can be passed to ``evaluate`` again."""
    out = frame.copy()
    names = np.asarray(schema.class_names, dtype=object)
    out[schema.target] = names[out[schema.target].to_numpy(dtype=np.int64)]
    return out
