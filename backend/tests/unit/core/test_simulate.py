"""Tests for driftwise.core.simulate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from driftwise.core.drift import compute_drift, psi
from driftwise.core.schema import DatasetSchema, SchemaError
from driftwise.core.simulate import generate_traffic, label_with_noise


@pytest.fixture
def oracle(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=20, random_state=0)
    return model.fit(iris_df[iris_schema.feature_names], iris_df["species"])


class TestGenerateTraffic:
    def test_shape_and_columns(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 50, seed=1)
        assert list(traffic.columns) == iris_schema.feature_names
        assert len(traffic) == 50
        assert traffic.notna().all().all()
        assert (traffic >= 0).all().all()  # iris measurements are never negative

    def test_reproducible(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        a = generate_traffic(iris_df, iris_schema, 100, drift=0.4, seed=7)
        b = generate_traffic(iris_df, iris_schema, 100, drift=0.4, seed=7)
        pd.testing.assert_frame_equal(a, b)
        c = generate_traffic(iris_df, iris_schema, 100, drift=0.4, seed=8)
        assert not a.equals(c)

    def test_no_drift_is_not_flagged(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 400, seed=3)
        result = compute_drift(iris_df, traffic, iris_schema)
        assert not result.dataset_drift
        assert all(f.psi < 0.2 for f in result.features)

    def test_drift_measurably_increases_psi(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        reference = iris_df["sepal_length"].to_numpy()
        values = [
            psi(
                reference,
                generate_traffic(iris_df, iris_schema, 500, drift=d, seed=11)["sepal_length"],
            )
            for d in (0.0, 0.25, 0.5, 1.0)
        ]
        assert values == sorted(values)
        assert values[0] < 0.1
        assert values[-1] > 1.0

    def test_strong_drift_is_detected(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 300, drift=0.8, seed=5)
        assert compute_drift(iris_df, traffic, iris_schema).dataset_drift

    def test_only_chosen_features_drift(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        traffic = generate_traffic(
            iris_df, iris_schema, 400, drift=1.0, drift_features=["petal_length"], seed=2
        )
        by_name = {f.feature: f for f in compute_drift(iris_df, traffic, iris_schema).features}
        assert by_name["petal_length"].drifted
        assert not by_name["sepal_width"].drifted
        shift = traffic["petal_length"].mean() - iris_df["petal_length"].mean()
        assert shift == pytest.approx(2 * iris_df["petal_length"].std(), rel=0.2)

    def test_empty_drift_features_and_zero_rows(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 200, drift=1.0, drift_features=[], seed=0)
        assert not compute_drift(iris_df, traffic, iris_schema).dataset_drift
        assert generate_traffic(iris_df, iris_schema, 0).shape == (0, 4)

    def test_constant_and_negative_columns(self, tiny_schema: DatasetSchema) -> None:
        ref = pd.DataFrame({"a": [5.0, 5.0, 5.0], "b": [-1.0, 0.0, 1.0]})
        traffic = generate_traffic(ref, tiny_schema, 300, drift=0.5, seed=0)
        assert traffic["a"].std() > 0  # constant column still gets jitter
        assert (traffic["b"] < 0).any()  # columns with negatives are not clipped

    def test_include_target_keeps_true_class(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        traffic = generate_traffic(
            iris_df, iris_schema, 300, drift=0.7, seed=9, include_target=True
        )
        assert list(traffic.columns) == [*iris_schema.feature_names, "species"]
        assert traffic["species"].dtype == np.int64
        assert set(traffic["species"]) == {0, 1, 2}
        # without drift the sampled class still matches the jittered features' neighbourhood
        clean = generate_traffic(iris_df, iris_schema, 300, seed=9, include_target=True)
        setosa = clean[clean["species"] == 0]
        assert setosa["petal_length"].max() < 2.5
        with pytest.raises(SchemaError, match="species"):
            generate_traffic(iris_df.drop(columns="species"), iris_schema, 5, include_target=True)

    def test_single_reference_row(self, tiny_schema: DatasetSchema) -> None:
        traffic = generate_traffic(pd.DataFrame({"a": [1.0], "b": [2.0]}), tiny_schema, 5, seed=0)
        assert len(traffic) == 5

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"n": -1}, ValueError, "n must be"),
            ({"n": 5, "drift": 1.5}, ValueError, "drift must be"),
            ({"n": 5, "drift": -0.1}, ValueError, "drift must be"),
            ({"n": 5, "drift_features": ["nope"]}, SchemaError, "unknown drift features: nope"),
        ],
    )
    def test_invalid_arguments(
        self,
        iris_df: pd.DataFrame,
        iris_schema: DatasetSchema,
        kwargs: dict,
        error: type[Exception],
        match: str,
    ) -> None:
        with pytest.raises(error, match=match):
            generate_traffic(iris_df, iris_schema, **kwargs)

    def test_reference_without_complete_rows(self, tiny_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="no complete rows"):
            generate_traffic(pd.DataFrame({"a": [np.nan], "b": [1.0]}), tiny_schema, 3)


class TestLabelWithNoise:
    def test_no_noise_matches_oracle(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema, oracle: RandomForestClassifier
    ) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 100, seed=0)
        labels = label_with_noise(traffic, oracle, iris_schema, noise=0.0, seed=0)
        assert labels == iris_schema.decode_labels(oracle.predict(traffic))
        assert set(labels) <= set(iris_schema.class_names)

    def test_noise_rate(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema, oracle: RandomForestClassifier
    ) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 2000, seed=1)
        clean = iris_schema.decode_labels(oracle.predict(traffic))
        noisy = label_with_noise(traffic, oracle, iris_schema, noise=0.2, seed=1)
        flipped = np.mean([a != b for a, b in zip(clean, noisy, strict=True)])
        assert flipped == pytest.approx(0.2, abs=0.03)
        assert noisy == label_with_noise(traffic, oracle, iris_schema, noise=0.2, seed=1)

    def test_full_noise_always_changes_label(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema, oracle: RandomForestClassifier
    ) -> None:
        traffic = iris_df[iris_schema.feature_names].head(30)
        clean = iris_schema.decode_labels(oracle.predict(traffic))
        noisy = label_with_noise(traffic, oracle, iris_schema, noise=1.0, seed=0)
        assert all(a != b for a, b in zip(clean, noisy, strict=True))

    def test_oracle_returning_class_names(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        class NameOracle:
            def predict(self, x: pd.DataFrame) -> list[str]:
                return ["virginica"] * len(x)

        labels = label_with_noise(iris_df.head(4), NameOracle(), iris_schema, noise=0.0)
        assert labels == ["virginica"] * 4

    def test_labels_from_target_column(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        traffic = generate_traffic(iris_df, iris_schema, 60, drift=0.5, seed=4, include_target=True)
        labels = label_with_noise(traffic, None, iris_schema, noise=0.0)
        assert labels == iris_schema.decode_labels(traffic["species"])
        with pytest.raises(ValueError, match="no 'species' column"):
            label_with_noise(traffic.drop(columns="species"), None, iris_schema)

    def test_edge_cases(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema, oracle: RandomForestClassifier
    ) -> None:
        assert label_with_noise(iris_df.head(0), oracle, iris_schema) == []
        with pytest.raises(ValueError, match="noise must be"):
            label_with_noise(iris_df, oracle, iris_schema, noise=2.0)
