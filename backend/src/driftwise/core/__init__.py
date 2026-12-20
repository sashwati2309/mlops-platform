"""driftwise.core: the pure ML library behind Driftwise.

This package has no web or database dependencies. It provides dataset schemas,
built-in datasets, training and evaluation, drift detection, the promotion gate,
an MLflow registry wrapper and a traffic simulator. See ``docs/ml-core.md``.
"""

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
from driftwise.core.evaluation import (
    METRIC_DIRECTIONS,
    compute_confusion_matrix,
    evaluate,
    feature_importance,
    predict_proba_full,
)
from driftwise.core.schema import DatasetSchema, FeatureSpec, SchemaError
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

__all__ = [
    "ALGORITHMS",
    "ALGORITHM_LABELS",
    "BUILTIN_DATASETS",
    "DEFAULT_HYPERPARAMS",
    "METRIC_DIRECTIONS",
    "SOURCE_COLUMN",
    "SOURCE_PRODUCTION",
    "SOURCE_REFERENCE",
    "Algorithm",
    "BuiltinDatasetInfo",
    "DatasetSchema",
    "FeatureSpec",
    "SchemaError",
    "TrainConfig",
    "TrainResult",
    "build_pipeline",
    "build_training_frame",
    "compute_confusion_matrix",
    "describe_builtin",
    "evaluate",
    "feature_importance",
    "infer_schema",
    "load_builtin",
    "predict_proba_full",
    "profile",
    "resolve_hyperparams",
    "split",
    "train",
]
