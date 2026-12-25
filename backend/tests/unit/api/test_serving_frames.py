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


EMPTY = {"missing": [], "non_numeric": [], "null": [], "non_finite": [], "out_of_range": []}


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
        {"a": 1e39, "b": 2, "c": 3},  # finite, but beyond float32
        {"a": 10**400, "b": 2, "c": 3},  # beyond float64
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
def test_single_field_errors(row: dict[str, object], field: str) -> None:
    with pytest.raises(ValidationFailedError) as info:
        PredictionService.prepare_frame(SCHEMA, [row])
    assert info.value.code == "schema_error"
    assert info.value.details["fields"] == [field]


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (None, "null"),
        ("", "null"),
        ("  ", "null"),
        (True, "non_numeric"),
        (False, "non_numeric"),
        ("abc", "non_numeric"),
        ([1], "non_numeric"),
        ({"v": 1}, "non_numeric"),
        (float("nan"), "non_finite"),
        ("NaN", "non_finite"),
        (float("inf"), "non_finite"),
        ("Infinity", "non_finite"),
        ("-inf", "non_finite"),
        (1e39, "out_of_range"),
        (-1e39, "out_of_range"),
        ("1e39", "out_of_range"),
        (10**400, "out_of_range"),
    ],
)
def test_every_bad_value_gets_the_same_detail_shape(value: object, kind: str) -> None:
    """R-17/R-18/R-06: one message style and one details shape for every kind of bad value."""
    with pytest.raises(ValidationFailedError) as info:
        PredictionService.prepare_frame(SCHEMA, [{"a": value, "b": 2, "c": 3}])
    error = info.value
    assert error.code == "schema_error"
    assert error.message.startswith("Request does not match the model schema (")
    assert error.details == {
        **EMPTY,
        kind: ["a"],
        "fields": ["a"],
        "expected": ["a", "b", "c"],
    }


def test_problems_are_grouped_across_rows() -> None:
    rows: list[dict[str, object]] = [
        {"a": "x", "b": None},
        {"a": 1, "b": float("nan"), "c": True},
    ]
    with pytest.raises(ValidationFailedError) as info:
        PredictionService.prepare_frame(SCHEMA, rows)
    details = info.value.details
    assert details["missing"] == ["c"]
    assert details["non_numeric"] == ["a", "c"]
    assert details["null"] == ["b"]
    assert details["non_finite"] == ["b"]
    assert details["fields"] == ["a", "b", "c"]
    assert "missing: c" in info.value.message
    assert "not a number: a, c" in info.value.message


def test_largest_float32_values_are_accepted() -> None:
    edge = float(np.finfo(np.float32).max)
    frame = PredictionService.prepare_frame(SCHEMA, [{"a": edge, "b": -edge, "c": "1e38"}])
    assert frame.iloc[0].tolist() == [edge, -edge, 1e38]
