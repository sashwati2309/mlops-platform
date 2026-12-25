"""driftwise.core: the pure ML library behind Driftwise.

This package has no web or database dependencies. It provides dataset schemas,
built-in datasets, training and evaluation, drift detection, the promotion gate,
an MLflow registry wrapper and a traffic simulator. See ``docs/ml-core.md``.

Registry names are imported lazily so ``import driftwise.core`` does not pay
for importing MLflow until the registry is actually used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from driftwise.core.datasets import (
    BUILTIN_DATASETS,
    SOURCE_COLUMN,
    SOURCE_PRODUCTION,
    SOURCE_REFERENCE,
    BuiltinDatasetInfo,
    build_training_frame,
    describe_builtin,
    infer_schema,
    load_builtin,
    profile,
    split,
)
from driftwise.core.drift import (
    PREDICTION_FEATURE,
    DriftResult,
    DriftThresholds,
    FeatureDrift,
    compute_drift,
    export_evidently_html,
    js_distance,
    psi,
    to_json_safe,
)
from driftwise.core.evaluation import (
    METRIC_DIRECTIONS,
    compute_confusion_matrix,
    evaluate,
    feature_importance,
    predict_proba_full,
)
from driftwise.core.promotion import (
    REASON_CODES,
    Guardrail,
    GuardrailResult,
    PromotionDecision,
    PromotionPolicy,
    PromotionReason,
    decide,
)
from driftwise.core.schema import DatasetSchema, FeatureSpec, SchemaError
from driftwise.core.simulate import generate_traffic, label_with_noise
from driftwise.core.training import (
    ALGORITHM_LABELS,
    ALGORITHMS,
    DEFAULT_HYPERPARAMS,
    Algorithm,
    TrainConfig,
    TrainResult,
    build_pipeline,
    resolve_hyperparams,
    train,
)

if TYPE_CHECKING:  # pragma: no cover
    from driftwise.core.registry import (
        CHALLENGER,
        CHAMPION,
        PREVIOUS,
        ModelVersionInfo,
        RegistryClient,
        RegistryError,
        RegistryNotFoundError,
        RegistryUnavailableError,
        RunInfo,
        default_experiment_name,
    )

_LAZY_REGISTRY_NAMES = frozenset(
    {
        "CHALLENGER",
        "CHAMPION",
        "PREVIOUS",
        "ModelVersionInfo",
        "RegistryClient",
        "RegistryError",
        "RegistryNotFoundError",
        "RegistryUnavailableError",
        "RunInfo",
        "default_experiment_name",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_REGISTRY_NAMES:
        return getattr(importlib.import_module("driftwise.core.registry"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALGORITHMS",
    "ALGORITHM_LABELS",
    "BUILTIN_DATASETS",
    "CHALLENGER",
    "CHAMPION",
    "DEFAULT_HYPERPARAMS",
    "METRIC_DIRECTIONS",
    "PREDICTION_FEATURE",
    "PREVIOUS",
    "REASON_CODES",
    "SOURCE_COLUMN",
    "SOURCE_PRODUCTION",
    "SOURCE_REFERENCE",
    "Algorithm",
    "BuiltinDatasetInfo",
    "DatasetSchema",
    "DriftResult",
    "DriftThresholds",
    "FeatureDrift",
    "FeatureSpec",
    "Guardrail",
    "GuardrailResult",
    "ModelVersionInfo",
    "PromotionDecision",
    "PromotionPolicy",
    "PromotionReason",
    "RegistryClient",
    "RegistryError",
    "RegistryNotFoundError",
    "RegistryUnavailableError",
    "RunInfo",
    "SchemaError",
    "TrainConfig",
    "TrainResult",
    "build_pipeline",
    "build_training_frame",
    "compute_confusion_matrix",
    "compute_drift",
    "decide",
    "default_experiment_name",
    "describe_builtin",
    "evaluate",
    "export_evidently_html",
    "feature_importance",
    "generate_traffic",
    "infer_schema",
    "js_distance",
    "label_with_noise",
    "load_builtin",
    "predict_proba_full",
    "profile",
    "psi",
    "resolve_hyperparams",
    "split",
    "to_json_safe",
    "train",
]
