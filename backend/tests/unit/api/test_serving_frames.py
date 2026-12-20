"""The predict fast path builds the same frame as full schema validation (P6-02)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftwise.core.schema import DatasetSchema, FeatureSpec
from driftwise.errors import ValidationFailedError
from driftwise.services.serving import PredictionService

SCHEMA = DatasetSchema(
    features=(FeatureSpec("a"), FeatureSpec("b"), FeatureSpec("c")),
    target="y",
    class_names=("n", "p"),
)


def _slow(instances: list[dict[str, object]]) -> pd.DataFrame:
    validated = SCHEMA.validate_frame(pd.DataFrame(instances))
    return validated[SCHEMA.feature_names].astype(np.float64)


def test_fast_path_matches_full_validation() -> None:
    instances: list[dict[str, object]] = [
        {"c": 3, "a": 1.5, "b": -2, "extra": "ignored"},
        {"a": 0, "b": 1e-9, "c": 7.25},
    ]
    fast = PredictionService._fast_frame(SCHEMA.feature_names, instances)
    assert fast is not None
    pd.testing.assert_frame_equal(fast, _slow(instances))
    pd.testing.assert_frame_equal(PredictionService.prepare_frame(SCHEMA, instances), fast)


@pytest.mark.parametrize(
    "row",
    [
        {"a": 1, "b": 2},  # missing feature
        {"a": "1.5", "b": 2, "c": 3},  # numeric string (coerced by the slow path)
        {"a": True, "b": 2, "c": 3},  # bool is not a number
        {"a": None, "b": 2, "c": 3},
        {"a": float("nan"), "b": 2, "c": 3},
        {"a": float("inf"), "b": 2, "c": 3},
    ],
)
def test_unusual_rows_take_the_validating_path(row: dict[str, object]) -> None:
    assert PredictionService._fast_frame(SCHEMA.feature_names, [row]) is None


def test_numeric_strings_still_work_through_validation() -> None:
    frame = PredictionService.prepare_frame(SCHEMA, [{"a": "1.5", "b": 2, "c": 3}])
    assert frame.iloc[0].tolist() == [1.5, 2.0, 3.0]


@pytest.mark.parametrize(
    ("row", "field"),
    [
        ({"a": None, "b": 2, "c": 3}, "a"),
        ({"a": 1, "b": float("inf"), "c": 3}, "b"),
        ({"a": 1, "b": 2}, "c"),
    ],
)
def test_errors_are_unchanged(row: dict[str, object], field: str) -> None:
    with pytest.raises(ValidationFailedError) as info:
        PredictionService.prepare_frame(SCHEMA, [row])
    assert info.value.code == "schema_error"
    assert info.value.details["fields"] == [field]
