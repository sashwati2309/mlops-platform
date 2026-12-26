"""Tests for driftwise.core.drift."""

from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.spatial.distance import jensenshannon

from driftwise.core import drift
from driftwise.core.drift import (
    PREDICTION_FEATURE,
    DriftResult,
    DriftThresholds,
    FeatureDrift,
    compute_drift,
    js_distance,
    psi,
    to_json_safe,
)
from driftwise.core.schema import DatasetSchema

EVIDENTLY_INSTALLED = importlib.util.find_spec("evidently") is not None

finite_floats = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
samples = arrays(np.float64, st.integers(min_value=1, max_value=200), elements=finite_floats)


def _normal(mean: float = 0.0, std: float = 1.0, n: int = 2000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(mean, std, n)


class TestPsi:
    def test_identical_is_zero(self) -> None:
        data = _normal()
        assert psi(data, data) == pytest.approx(0.0, abs=1e-12)

    def test_same_distribution_is_small(self) -> None:
        assert psi(_normal(seed=1), _normal(seed=2)) < 0.05

    def test_known_shift_is_large(self) -> None:
        assert psi(_normal(), _normal(mean=1.0, seed=3)) > 0.2

    def test_monotonic_in_shift(self) -> None:
        values = [psi(_normal(), _normal(mean=m, seed=5)) for m in (0.0, 0.25, 0.5, 1.0, 2.0)]
        assert values == sorted(values)

    def test_constant_reference(self) -> None:
        ref = np.full(100, 3.0)
        assert psi(ref, ref) == pytest.approx(0.0)
        assert psi(ref, np.full(100, 4.0)) > 1.0
        assert psi(ref, np.full(100, 2.0)) > 1.0

    def test_rounded_reference_is_not_a_false_positive(self) -> None:
        # Measurements recorded at 0.1 resolution have many ties; continuous values from
        # the same distribution must not look drifted because ties sit on bin edges.
        # 30 % of the reference sits on a single value (like iris petal_width = 0.2).
        rng = np.random.default_rng(0)
        reference = np.concatenate([np.full(300, 0.2), np.round(rng.uniform(1, 2.5, 700), 1)])
        current = rng.choice(reference, 3000) + rng.normal(0, 0.03, 3000)  # same, jittered
        assert psi(reference, current) < 0.1  # cuts on tied values would give PSI > 1
        cuts = drift._quantile_cuts(reference, 10)
        assert not np.isin(cuts, reference).any()

    def test_ignores_non_finite(self) -> None:
        data = _normal()
        noisy = np.concatenate([data, [np.nan, np.inf, -np.inf]])
        assert psi(data, noisy) == pytest.approx(0.0, abs=1e-12)

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="finite value"):
            psi([], [1.0])
        with pytest.raises(ValueError, match="finite value"):
            psi([1.0], [np.nan])
        with pytest.raises(ValueError, match="bins"):
            psi([1.0, 2.0], [1.0], bins=1)

    @settings(max_examples=150, deadline=None)
    @given(samples, samples)
    def test_property_non_negative(self, reference: np.ndarray, current: np.ndarray) -> None:
        value = psi(reference, current)
        assert value >= 0.0
        assert math.isfinite(value)

    @settings(max_examples=100, deadline=None)
    @given(samples)
    def test_property_identical_is_zero(self, data: np.ndarray) -> None:
        assert psi(data, data) == pytest.approx(0.0, abs=1e-9)
        assert js_distance(data, data) == pytest.approx(0.0, abs=1e-6)


class TestJsDistance:
    def test_bounds_and_known_values(self) -> None:
        assert js_distance(_normal(), _normal()) == pytest.approx(0.0, abs=1e-6)
        assert 0.0 < js_distance(_normal(), _normal(mean=1.0, seed=9)) < 1.0
        # outer bins are open-ended, so far-away values share the reference's top bin
        disjoint = js_distance(np.arange(100.0), np.arange(1000.0, 1100.0))
        assert 0.8 < disjoint < 1.0
        assert js_distance(np.full(50, 1.0), np.full(50, 2.0)) == pytest.approx(1.0)

    def test_matches_scipy(self) -> None:
        ref, cur = _normal(), _normal(mean=0.7, seed=4)
        cuts = drift._quantile_cuts(ref, 10)
        p, q = drift._bin_proportions(ref, cuts), drift._bin_proportions(cur, cuts)
        assert js_distance(ref, cur) == pytest.approx(jensenshannon(p, q, base=2))

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="finite value"):
            js_distance([1.0], [])

    @settings(max_examples=100, deadline=None)
    @given(samples, samples)
    def test_property_bounded(self, reference: np.ndarray, current: np.ndarray) -> None:
        assert 0.0 <= js_distance(reference, current) <= 1.0


class TestThresholds:
    def test_rule(self) -> None:
        t = DriftThresholds()
        assert t.is_drifted(p_value=0.5, psi_value=0.25)  # PSI alone
        assert t.is_drifted(p_value=0.01, psi_value=0.15)  # KS + material shift
        assert not t.is_drifted(p_value=0.01, psi_value=0.05)  # KS over-sensitive
        assert not t.is_drifted(p_value=0.5, psi_value=0.15)
        assert not t.is_drifted(p_value=float("nan"), psi_value=0.15)
        assert not t.is_drifted(p_value=0.0, psi_value=float("nan"))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"ks_pvalue": 0.0},
            {"ks_pvalue": 1.0},
            {"psi": 0.0},
            {"psi_min_for_ks": -1},
            {"drift_share": 0},
        ],
    )
    def test_validation(self, kwargs: dict) -> None:
        with pytest.raises(ValueError, match="must be"):
            DriftThresholds(**kwargs)


def _shifted(df: pd.DataFrame, columns: list[str], amount: float) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        out[column] = out[column] + amount * out[column].std()
    return out


class TestComputeDrift:
    def test_identical_not_flagged(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        result = compute_drift(iris_df, iris_df, iris_schema)
        assert not result.dataset_drift
        assert result.n_drifted == 0
        assert result.drift_share == 0.0
        assert all(f.psi == pytest.approx(0.0, abs=1e-12) for f in result.features)
        assert all(f.p_value == pytest.approx(1.0) for f in result.features)

    def test_resample_not_flagged(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        sample = iris_df.sample(300, replace=True, random_state=0)
        assert not compute_drift(iris_df, sample, iris_schema).dataset_drift

    def test_known_shift_detected(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        current = _shifted(iris_df, ["petal_length", "petal_width", "sepal_length"], 1.5)
        result = compute_drift(iris_df, current, iris_schema)
        assert result.dataset_drift
        assert result.n_drifted == 3
        assert result.drift_share == pytest.approx(0.75)
        assert result.drifted_features == ["sepal_length", "petal_length", "petal_width"]
        drifted = {f.feature: f for f in result.features}
        assert drifted["sepal_width"].drifted is False
        assert drifted["petal_length"].ks_statistic > 0.3
        assert (
            drifted["petal_length"].current_stats["mean"]
            > drifted["petal_length"].reference_stats["mean"]
        )
        assert (result.n_reference, result.n_current, result.n_features) == (150, 150, 4)

    def test_share_threshold(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        current = _shifted(iris_df, ["petal_length"], 2.0)
        assert not compute_drift(iris_df, current, iris_schema).dataset_drift
        strict = DriftThresholds(drift_share=0.25)
        assert compute_drift(iris_df, current, iris_schema, strict).dataset_drift

    def test_histogram_overlay(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        current = _shifted(iris_df, ["sepal_length"], 1.0)
        feature = compute_drift(iris_df, current, iris_schema).features[0]
        hist = feature.histogram
        assert len(hist["bin_edges"]) == drift.HISTOGRAM_BINS + 1
        assert len(hist["reference"]) == len(hist["current"]) == drift.HISTOGRAM_BINS
        assert sum(hist["reference"]) == pytest.approx(1.0)
        assert sum(hist["current"]) == pytest.approx(1.0)
        assert set(feature.reference_stats) == {"mean", "std", "min", "p25", "p50", "p75", "max"}

    def test_json_safe(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        current = iris_df.head(10).copy()
        current["sepal_width"] = np.nan  # no data -> NaN statistics
        result = compute_drift(iris_df, current, iris_schema)
        payload = result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        assert payload["features"][1]["psi"] is None
        assert payload["features"][1]["drifted"] is False
        assert payload["features"][1]["histogram"]["current"] == [0.0] * drift.HISTOGRAM_BINS
        assert payload["thresholds"] == DriftThresholds().to_dict()
        restored = DriftResult.from_dict(json.loads(text))
        assert restored.n_features == 4
        assert math.isnan(restored.features[1].psi)
        assert restored.features[0].psi == pytest.approx(result.features[0].psi)
        assert restored.to_dict() == payload

    def test_single_row_current_stats(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        current = iris_df.head(2).copy()
        current.loc[1, "sepal_length"] = np.nan
        feature = compute_drift(iris_df, current, iris_schema).features[0]
        assert math.isnan(feature.current_stats["std"])

    def test_empty_overlay(self) -> None:
        assert drift._overlay_histogram(np.array([]), np.array([]), 5)["bin_edges"] == []
        assert math.isnan(drift._stats(np.array([]))["mean"])

    def test_too_few_rows(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="current data needs at least 2 rows"):
            compute_drift(iris_df, iris_df.head(1), iris_schema)
        with pytest.raises(ValueError, match="reference data needs at least 2 rows"):
            compute_drift(iris_df.head(1), iris_df, iris_schema)

    def test_extra_columns_ignored(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        current = iris_df.assign(request_id="abc")
        assert compute_drift(iris_df, current, iris_schema).n_features == 4


class TestPredictionDrift:
    def test_same_distribution(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        preds = iris_df["species"].tolist()
        result = compute_drift(iris_df, iris_df, iris_schema, None, preds, preds)
        pd_ = result.prediction_drift
        assert pd_ is not None
        assert pd_.feature == PREDICTION_FEATURE
        assert pd_.psi == pytest.approx(0.0)
        assert pd_.ks_statistic == pytest.approx(0.0)
        assert pd_.p_value == pytest.approx(1.0)
        assert not pd_.drifted
        assert pd_.histogram["labels"] == ["setosa", "versicolor", "virginica"]
        assert pd_.reference_stats == pytest.approx(
            {"setosa": 1 / 3, "versicolor": 1 / 3, "virginica": 1 / 3}
        )
        assert result.n_drifted == 0  # prediction drift does not count towards the share

    def test_class_names_and_shift(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        reference = iris_df["species"].tolist()
        current = ["virginica"] * 120 + ["setosa"] * 30
        pd_ = compute_drift(
            iris_df, iris_df, iris_schema, None, reference, current
        ).prediction_drift
        assert pd_ is not None
        assert pd_.drifted
        assert pd_.p_value < 1e-6
        assert pd_.ks_statistic == pytest.approx(
            0.5 * (abs(1 / 3 - 0.2) + 1 / 3 + abs(1 / 3 - 0.8))
        )
        assert pd_.current_stats["versicolor"] == 0.0
        json.dumps(pd_.to_dict(), allow_nan=False)

    def test_single_shared_class(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        pd_ = compute_drift(iris_df, iris_df, iris_schema, None, [0, 0], [0, 0, 0]).prediction_drift
        assert pd_ is not None
        assert pd_.p_value == 1.0
        assert not pd_.drifted

    def test_only_one_side_given(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        assert (
            compute_drift(iris_df, iris_df, iris_schema, None, [0, 1], None).prediction_drift
            is None
        )

    def test_empty_predictions(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="both samples"):
            compute_drift(iris_df, iris_df, iris_schema, None, [], [0])


def test_to_json_safe() -> None:
    value = {
        "a": np.float32(1.5),
        "b": [np.nan, np.inf, np.int64(2)],
        "c": (np.bool_(True),),
        "d": np.array([1.0, np.nan]),
        1: "x",
    }
    assert to_json_safe(value) == {
        "a": 1.5,
        "b": [None, None, 2],
        "c": [True],
        "d": [1.0, None],
        "1": "x",
    }


def test_feature_drift_from_dict_defaults() -> None:
    fd = FeatureDrift.from_dict({"feature": "x"})
    assert fd.feature == "x"
    assert math.isnan(fd.psi)
    assert fd.histogram == {}
    assert (
        DriftResult.from_dict(
            {
                "dataset_drift": False,
                "drift_share": 0,
                "n_drifted": 0,
                "n_features": 0,
                "n_reference": 2,
                "n_current": 2,
            }
        ).thresholds
        == DriftThresholds()
    )


@pytest.mark.skipif(EVIDENTLY_INSTALLED, reason="checks the error raised when the extra is missing")
def test_evidently_missing_gives_install_hint(
    iris_df: pd.DataFrame, iris_schema: DatasetSchema, tmp_path: object
) -> None:
    with pytest.raises(ImportError, match=r"driftwise\[evidently\]"):
        drift.export_evidently_html(iris_df, iris_df, iris_schema, "unused.html")


def test_evidently_export(iris_df: pd.DataFrame, iris_schema: DatasetSchema, tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("evidently", reason="optional [evidently] extra not installed")
    out = drift.export_evidently_html(iris_df, iris_df, iris_schema, tmp_path / "r" / "drift.html")
    assert out.exists()
    assert out.stat().st_size > 0


def test_evidently_wrapper_with_stubbed_module(
    iris_df: pd.DataFrame,
    iris_schema: DatasetSchema,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,  # type: ignore[no-untyped-def]
) -> None:
    """Exercise the wrapper (validation, paths) without installing the optional extra."""
    import sys
    import types

    calls: list[tuple[list[str], int, object]] = []

    def fake_writer(ref: pd.DataFrame, cur: pd.DataFrame, out: object) -> None:
        calls.append((list(ref.columns), len(cur), out))
        out.write_text("<html></html>", encoding="utf-8")  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "evidently", types.ModuleType("evidently"))
    monkeypatch.setattr(drift, "_write_evidently_report", fake_writer)
    current = iris_df.assign(extra=1).head(20)
    out = drift.export_evidently_html(iris_df, current, iris_schema, tmp_path / "nested" / "r.html")
    assert out.read_text(encoding="utf-8") == "<html></html>"
    assert calls == [(iris_schema.feature_names, 20, out)]
