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
from driftwise.core.schema import DatasetSchema, FeatureSpec, SchemaError

__all__ = [
    "BUILTIN_DATASETS",
    "SOURCE_COLUMN",
    "SOURCE_PRODUCTION",
    "SOURCE_REFERENCE",
    "BuiltinDatasetInfo",
    "DatasetSchema",
    "FeatureSpec",
    "SchemaError",
    "build_training_frame",
    "describe_builtin",
    "infer_schema",
    "load_builtin",
    "profile",
    "split",
]
