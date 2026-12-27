"""Data checks against a reference profile: each check, thresholds and the report."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from driftwise.core.data_checks import (
    DEFAULT_THRESHOLDS,
    MAX_ISSUES,
    Thresholds,
    check_missing_values,
    check_new_categories,
    check_ranges,
    check_types,
    run_checks,
    summarize,
)
from driftwise.core.datasets import profile
from driftwise.core.schema import DatasetSchema


@pytest.fixture
def reference(tiny_schema: DatasetSchema) -> dict:
    frame = pd.DataFrame(
        {
            "a": np.linspace(0.0, 10.0, 100),
            "b": np.linspace(-1.0, 1.0, 100),
            "label": ["neg", "pos"] * 50,
        }
    )
    frame.loc[0, "b"] = np.nan  # the reference itself misses 1 % of b
    return profile(frame, tiny_schema)


def frame(n: int = 100, **columns: object) -> pd.DataFrame:
    data = {"a": [5.0] * n, "b": [0.0] * n, "label": ["neg"] * n}
    data.update(columns)  # type: ignore[arg-type]
    return pd.DataFrame(data)


def test_clean_data_passes_every_check(tiny_schema: DatasetSchema, reference: dict) -> None:
    results = run_checks(frame(), tiny_schema, reference)
    assert [r.key for r in results] == ["missing_values", "types", "ranges", "new_categories"]
    assert all(r.passed for r in results)
    report = summarize(results, policy="block", n_rows=100)
    assert (report["status"], report["n_issues"], report["n_rows"]) == ("passed", 0, 100)
    assert report["summary"] == "All data checks passed."
    assert [c["label"] for c in report["checks"]] == [
        "Missing values",
        "Types",
        "Ranges",
        "New categories",
    ]


def test_missing_values_allow_the_reference_share_plus_the_threshold(
    tiny_schema: DatasetSchema, reference: dict
) -> None:
    # b: reference 1 % + 5 % allowed = 6 %. Six empty values pass, seven do not.
    ok = frame(b=[None] * 6 + [0.0] * 94)
    assert check_missing_values(ok, tiny_schema, reference).passed
    bad = frame(b=[None] * 5 + ["  "] * 2 + [0.0] * 93)  # blank text counts as empty
    result = check_missing_values(bad, tiny_schema, reference)
    assert [i.feature for i in result.issues] == ["b"]
    assert result.issues[0].value == 0.07
    assert result.issues[0].limit == pytest.approx(0.06)
    assert result.details["shares"] == {"a": 0.0, "b": 0.07}


def test_a_missing_column_is_reported(tiny_schema: DatasetSchema, reference: dict) -> None:
    result = check_missing_values(frame().drop(columns=["b"]), tiny_schema, reference)
    assert [(i.feature, i.message) for i in result.issues] == [("b", "The column b is missing")]
    assert all(
        r.key != "types" or r.passed
        for r in run_checks(frame().drop(columns=["b"]), tiny_schema, reference)
    )


def test_types_find_text_and_infinities(tiny_schema: DatasetSchema) -> None:
    data = frame(a=["7.5", "seven", "", None, math.inf, *[1.0] * 95])
    result = check_types(data, tiny_schema)
    assert [i.feature for i in result.issues] == ["a"]
    assert result.issues[0].value == 2.0  # "seven" and inf; empty cells are not type errors
    assert "'seven'" in result.issues[0].message
    assert check_types(frame(a=[True] * 100), tiny_schema).passed  # booleans read as 0/1


def test_ranges_widen_the_reference_by_a_margin(
    tiny_schema: DatasetSchema, reference: dict
) -> None:
    # a: reference 0..10, margin 10 % of the width → 1 % may lie outside -1..11.
    edge = frame(a=[-1.0, 11.0, *[5.0] * 98])
    assert check_ranges(edge, tiny_schema, reference).passed
    one = frame(a=[11.5, *[5.0] * 99])  # exactly 1 %: allowed
    assert check_ranges(one, tiny_schema, reference).passed
    two = frame(a=[11.5, -3.0, *[5.0] * 98])
    result = check_ranges(two, tiny_schema, reference)
    assert [(i.feature, i.value) for i in result.issues] == [("a", 0.02)]
    assert result.details["bounds"]["a"] == {
        "low": -1.0,
        "high": 11.0,
        "observed_min": -3.0,
        "observed_max": 11.5,
    }
    strict = Thresholds(max_out_of_range_share=0.0, range_margin=0.0)
    assert not check_ranges(edge, tiny_schema, reference, strict).passed


def test_ranges_of_a_constant_reference(tiny_schema: DatasetSchema) -> None:
    flat = profile(frame(a=[4.0] * 100), tiny_schema)
    assert check_ranges(frame(a=[4.3] * 100), tiny_schema, flat).passed  # margin: 10 % of |4|
    assert not check_ranges(frame(a=[4.5] * 100), tiny_schema, flat).passed


def test_new_categories_and_unknown_labels(tiny_schema: DatasetSchema) -> None:
    only_neg = profile(frame(label=["neg"] * 100), tiny_schema)
    data = frame(label=["neg"] * 90 + ["pos"] * 7 + ["maybe"] * 3)
    result = check_new_categories(data, tiny_schema, only_neg)
    assert [i.message for i in result.issues] == [
        "3 row(s) are labelled 'maybe', which is not a class of this model",
        "7 row(s) are labelled 'pos', a class the reference has no rows of",
    ]
    # Indices are read as classes where the schema allows them.
    assert check_new_categories(frame(label=[0] * 100), tiny_schema, only_neg).passed
    unlabelled = check_new_categories(frame().drop(columns=["label"]), tiny_schema, only_neg)
    assert unlabelled.passed
    assert unlabelled.details == {"checked": False}


def test_without_a_profile_only_the_data_itself_is_checked(tiny_schema: DatasetSchema) -> None:
    data = frame(a=["x", *[99.0] * 99], label=["neg"] * 99 + ["huh"])
    results = {r.key: r for r in run_checks(data, tiny_schema, None)}
    assert not results["types"].passed
    assert results["ranges"].passed  # no reference range to compare with
    assert [i.message for i in results["new_categories"].issues] == [
        "1 row(s) are labelled 'huh', which is not a class of this model"
    ]


def test_issue_lists_are_capped(tiny_schema: DatasetSchema) -> None:
    data = frame(label=[f"x{i}" for i in range(80)] + ["neg"] * 20)
    result = check_new_categories(data, tiny_schema, None)
    assert (result.n_issues, len(result.issues)) == (80, MAX_ISSUES)


def test_summary_follows_the_policy(tiny_schema: DatasetSchema, reference: dict) -> None:
    results = run_checks(frame(a=[50.0] * 100, b=[None] * 100), tiny_schema, reference)
    warn = summarize(results, policy="warn")
    assert (warn["status"], warn["n_issues"]) == ("warning", 2)
    assert warn["summary"] == "2 problems found (missing values, ranges)."
    assert summarize(results, policy="block")["status"] == "failed"
    assert warn["thresholds"] == {
        "max_missing_share": 0.05,
        "max_out_of_range_share": 0.01,
        "range_margin": 0.1,
    }
    with pytest.raises(ValueError, match="policy"):
        summarize(results, policy="ignore")


@pytest.mark.parametrize(
    "kwargs",
    [{"max_missing_share": 1.5}, {"max_out_of_range_share": -0.1}, {"range_margin": -1.0}],
)
def test_thresholds_are_validated(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="must be"):
        Thresholds(**kwargs)
    assert DEFAULT_THRESHOLDS.range_margin == 0.1


def test_iris_reference_checks_itself_clean(
    iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    results = run_checks(iris_df, iris_schema, profile(iris_df, iris_schema))
    assert all(r.passed for r in results)
