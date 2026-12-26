"""Tests for driftwise.core.datasets."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from driftwise.core import datasets as ds
from driftwise.core.schema import DatasetSchema, SchemaError


class TestBuiltins:
    @pytest.mark.parametrize(
        ("name", "rows", "n_features", "target", "classes"),
        [
            ("iris", 150, 4, "species", ("setosa", "versicolor", "virginica")),
            ("wine", 178, 13, "cultivar", ("cultivar_a", "cultivar_b", "cultivar_c")),
            ("breast_cancer", 569, 30, "diagnosis", ("malignant", "benign")),
        ],
    )
    def test_shapes_and_names(
        self, name: str, rows: int, n_features: int, target: str, classes: tuple[str, ...]
    ) -> None:
        df, schema = ds.load_builtin(name)
        assert df.shape == (rows, n_features + 1)
        assert schema.target == target
        assert schema.class_names == classes
        assert list(df.columns) == [*schema.feature_names, target]
        assert df[target].dtype == np.int64
        assert set(df[target]) == set(range(len(classes)))
        for feature in schema.features:
            assert feature.name == ds.snake_case(feature.name)
            assert feature.description, f"{name}.{feature.name} has no description"
            assert df[feature.name].dtype == np.float64
        assert name in ds.BUILTIN_DATASETS

    def test_iris_units(self) -> None:
        _, schema = ds.load_builtin("iris")
        assert schema.feature_names == [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
        ]
        assert {f.unit for f in schema.features} == {"cm"}

    def test_wine_and_cancer_names(self) -> None:
        _, wine = ds.load_builtin("wine")
        assert "od280_od315_of_diluted_wines" in wine.feature_names
        assert wine.feature("alcohol").unit == "% vol"
        _, cancer = ds.load_builtin("breast_cancer")
        assert cancer.feature_names[:2] == ["mean_radius", "mean_texture"]
        assert "radius_error" in cancer.feature_names
        assert "worst_concave_points" in cancer.feature_names
        assert cancer.feature("mean_area").unit == "px²"
        assert cancer.feature("radius_error").description.startswith("Standard error")
        assert cancer.feature("worst_radius").description.startswith("Mean of the three largest")

    def test_returns_independent_copies(self) -> None:
        df, _ = ds.load_builtin("iris")
        df.loc[0, "sepal_length"] = -1
        again, _ = ds.load_builtin("iris")
        assert again.loc[0, "sepal_length"] != -1

    def test_unknown(self) -> None:
        with pytest.raises(KeyError, match="unknown builtin dataset"):
            ds.load_builtin("mnist")

    def test_describe(self) -> None:
        info = ds.describe_builtin("breast_cancer")
        payload = info.to_dict()
        assert payload["n_rows"] == 569
        assert payload["n_features"] == 30
        assert payload["class_names"] == ["malignant", "benign"]
        assert payload["title"] == ds.BUILTIN_DATASETS["breast_cancer"]
        json.dumps(payload)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("sepal length (cm)", "sepal_length"),
            ("od280/od315_of_diluted_wines", "od280_od315_of_diluted_wines"),
            ("Mean  Concave--Points", "mean_concave_points"),
        ],
    )
    def test_snake_case(self, raw: str, expected: str) -> None:
        assert ds.snake_case(raw) == expected


class TestInferSchema:
    def test_infers_numeric_features(self) -> None:
        df = pd.DataFrame(
            {"x": [1.0, 2.0], "flag": [True, False], "name": ["a", "b"], "y": ["b", "a"]}
        )
        schema = ds.infer_schema(df, "y")
        assert schema.feature_names == ["x"]
        assert schema.class_names == ("a", "b")

    def test_explicit_classes_and_missing_target(self) -> None:
        df = pd.DataFrame({"x": [1.0], "y": [0]})
        assert ds.infer_schema(df, "y", class_names=["no", "yes"]).class_names == ("no", "yes")
        with pytest.raises(SchemaError, match="not found"):
            ds.infer_schema(df, "label")

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([2, 1, 2], ("1", "2")),
            ([1.0, 2.0, None], ("1", "2")),
            ([10, 9, 3], ("3", "9", "10")),  # numeric order, not "10" < "3"
            (["1", "2"], ("1", "2")),
            (["dog", "cat", " cat"], ("cat", "dog")),
            ([True, False], ("False", "True")),
        ],
    )
    def test_class_names_from_data(self, values: list[object], expected: tuple[str, ...]) -> None:
        df = pd.DataFrame({"x": [float(i) for i in range(len(values))], "y": values})
        assert ds.infer_schema(df, "y").class_names == expected


class TestSplit:
    def test_stratified_and_deterministic(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        train, test = ds.split(iris_df, iris_schema, test_size=0.2, seed=7)
        assert (len(train), len(test)) == (120, 30)
        assert test["species"].value_counts().tolist() == [10, 10, 10]
        _, test2 = ds.split(iris_df, iris_schema, test_size=0.2, seed=7)
        pd.testing.assert_frame_equal(test, test2)
        assert list(train.index) == list(range(120))

    def test_falls_back_when_class_too_rare(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": range(10), "b": range(10), "label": [0] * 9 + [1]})
        train, test = ds.split(df, tiny_schema, test_size=0.3, seed=0)
        assert len(train) + len(test) == 10

    def test_without_target_column(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": range(10), "b": range(10)})
        _, test = ds.split(df, tiny_schema, test_size=0.5)
        assert len(test) == 5

    @pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1])
    def test_invalid_test_size(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema, test_size: float
    ) -> None:
        with pytest.raises(ValueError, match="test_size"):
            ds.split(iris_df, iris_schema, test_size=test_size)

    def test_too_few_rows(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="two rows"):
            ds.split(iris_df.head(1), iris_schema)


def _feedback(df: pd.DataFrame, schema: DatasetSchema, n: int, seed: int = 0) -> pd.DataFrame:
    fb = df.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    fb[schema.target] = schema.decode_labels(fb[schema.target])
    fb["row"] = range(n)  # marks age: higher = newer
    return fb


class TestBuildTrainingFrame:
    def test_reference_only(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        frame = ds.build_training_frame(iris_df, None, iris_schema)
        assert len(frame) == 150
        assert list(frame.columns) == [*iris_schema.feature_names, "species", ds.SOURCE_COLUMN]
        assert set(frame[ds.SOURCE_COLUMN]) == {ds.SOURCE_REFERENCE}

    def test_merges_feedback_with_class_names(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        fb = _feedback(iris_df, iris_schema, 50)
        frame = ds.build_training_frame(iris_df, fb, iris_schema)
        assert (frame[ds.SOURCE_COLUMN] == ds.SOURCE_PRODUCTION).sum() == 50
        # labels leave as class names so the frame can be validated again without ambiguity
        assert set(frame["species"]) == set(iris_schema.class_names)
        assert "row" not in frame.columns

    def test_caps_feedback_keeping_newest(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        fb = _feedback(iris_df, iris_schema, 1000)
        frame = ds.build_training_frame(iris_df, fb, iris_schema, max_feedback_fraction=0.7)
        prod = frame[frame[ds.SOURCE_COLUMN] == ds.SOURCE_PRODUCTION]
        assert len(prod) == 350  # 0.7 * 150 / 0.3
        assert len(prod) / len(frame) == pytest.approx(0.7)
        # newest rows are kept: compare against the tail of the feedback frame
        expected = iris_schema.validate_frame(fb.tail(350), require_target=True)
        np.testing.assert_allclose(
            prod[iris_schema.feature_names].to_numpy(),
            expected[iris_schema.feature_names].to_numpy(),
        )

    def test_orders_by_created_at(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        fb = _feedback(iris_df, iris_schema, 10)
        fb["created_at"] = pd.date_range("2026-01-01", periods=10, freq="h")[::-1]
        frame = ds.build_training_frame(iris_df.head(3), fb, iris_schema, max_feedback_fraction=0.5)
        prod = frame[frame[ds.SOURCE_COLUMN] == ds.SOURCE_PRODUCTION]
        assert len(prod) == 3
        # newest by created_at are the first three rows of fb
        expected = iris_schema.validate_frame(fb.head(3).iloc[::-1], require_target=True)
        np.testing.assert_allclose(
            prod[iris_schema.feature_names].to_numpy(),
            expected[iris_schema.feature_names].to_numpy(),
        )

    def test_drops_unlabeled_feedback(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema
    ) -> None:
        fb = _feedback(iris_df, iris_schema, 10)
        fb.loc[:4, "species"] = None
        frame = ds.build_training_frame(iris_df, fb, iris_schema)
        assert (frame[ds.SOURCE_COLUMN] == ds.SOURCE_PRODUCTION).sum() == 5

    @pytest.mark.parametrize(("fraction", "expected"), [(0.0, 0), (1.0, 1000)])
    def test_fraction_bounds(
        self, iris_df: pd.DataFrame, iris_schema: DatasetSchema, fraction: float, expected: int
    ) -> None:
        fb = _feedback(iris_df, iris_schema, 1000)
        frame = ds.build_training_frame(iris_df, fb, iris_schema, max_feedback_fraction=fraction)
        assert (frame[ds.SOURCE_COLUMN] == ds.SOURCE_PRODUCTION).sum() == expected

    def test_numeric_class_names_survive_a_second_validation(self) -> None:
        schema = ds.infer_schema(pd.DataFrame({"x": [0.0, 1.0], "y": [1, 2]}), "y")
        reference = pd.DataFrame({"x": [0.1, 0.2, 0.9, 1.1], "y": [1, 1, 2, 2]})
        feedback = pd.DataFrame({"x": [1.0], "y": ["2"]})
        frame = ds.build_training_frame(reference, feedback, schema)
        assert frame["y"].tolist() == ["1", "1", "2", "2", "2"]
        again = schema.validate_frame(frame, require_target=True)
        assert again["y"].tolist() == [0, 0, 1, 1, 1]

    def test_errors(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        with pytest.raises(ValueError, match="max_feedback_fraction"):
            ds.build_training_frame(iris_df, None, iris_schema, max_feedback_fraction=1.5)
        with pytest.raises(SchemaError, match="target column"):
            ds.build_training_frame(iris_df, iris_df.drop(columns="species"), iris_schema)
        with pytest.raises(SchemaError):
            ds.build_training_frame(iris_df.drop(columns="species"), None, iris_schema)
        with pytest.raises(ValueError, match="empty"):
            ds.build_training_frame(iris_df.head(0), None, iris_schema)

    def test_empty_feedback_frame(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        frame = ds.build_training_frame(iris_df, iris_df.head(0), iris_schema)
        assert len(frame) == 150


class TestProfile:
    def test_profile_is_json_safe(self, iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
        df = iris_df.copy()
        df.loc[0, "sepal_length"] = np.nan
        result = ds.profile(df, iris_schema)
        json.dumps(result, allow_nan=False)
        assert result["n_rows"] == 150
        assert result["n_cols"] == 5
        sl = result["features"]["sepal_length"]
        assert sl["missing"] == 1
        assert sl["min"] == pytest.approx(4.3)
        assert sum(sl["histogram"]["counts"]) == 149
        assert len(sl["histogram"]["bin_edges"]) == 11
        assert result["target"] == {"setosa": 50, "versicolor": 50, "virginica": 50}

    def test_profile_edge_cases(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": [np.nan, np.nan], "label": ["pos", "unknown"]})
        result = ds.profile(df, tiny_schema)
        assert "b" not in result["features"]
        assert result["features"]["a"]["mean"] is None
        assert result["features"]["a"]["histogram"] == {"bin_edges": [], "counts": []}
        assert result["target"] == {"neg": 0, "pos": 1, "unknown": 1}

    def test_profile_single_row_and_no_target(self, tiny_schema: DatasetSchema) -> None:
        result = ds.profile(pd.DataFrame({"a": [1.0], "b": [np.inf]}), tiny_schema)
        assert result["features"]["a"]["std"] is None
        assert result["features"]["b"]["missing"] == 1
        assert result["target"] is None
        assert ds._finite_or_none("not a number") is None
