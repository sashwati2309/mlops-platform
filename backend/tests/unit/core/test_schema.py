"""Tests for driftwise.core.schema."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from driftwise.core.schema import DatasetSchema, FeatureSpec, SchemaError, canonical_label


class TestConstruction:
    def test_feature_names_and_classes(self, tiny_schema: DatasetSchema) -> None:
        assert tiny_schema.feature_names == ["a", "b"]
        assert tiny_schema.n_classes == 2
        assert tiny_schema.feature("a").unit == "cm"
        with pytest.raises(KeyError):
            tiny_schema.feature("zzz")

    def test_lists_are_normalised_to_tuples(self) -> None:
        schema = DatasetSchema(
            features=[FeatureSpec("x")],  # type: ignore[arg-type]
            target="y",
            class_names=[0, 1],  # type: ignore[list-item]
        )
        assert schema.features == (FeatureSpec("x"),)
        assert schema.class_names == ("0", "1")
        assert hash(schema) == hash(schema)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"features": ()}, "at least one feature"),
            ({"features": (FeatureSpec("a"), FeatureSpec("a"))}, "duplicate feature names: a"),
            ({"target": ""}, "target column name"),
            ({"target": "a"}, "must not also be a feature"),
            ({"class_names": ("only",)}, "at least two classes"),
            ({"class_names": ("x", "x")}, "unique"),
            ({"task": "regression"}, "unsupported task"),
        ],
    )
    def test_invalid_schemas(self, kwargs: dict, message: str) -> None:
        base = {"features": (FeatureSpec("a"),), "target": "y", "class_names": ("n", "p")}
        base.update(kwargs)
        with pytest.raises(SchemaError, match=message):
            DatasetSchema(**base)

    def test_invalid_feature_spec(self) -> None:
        with pytest.raises(SchemaError, match="non-empty"):
            FeatureSpec("")
        with pytest.raises(SchemaError, match="unsupported dtype"):
            FeatureSpec("x", dtype="text")  # type: ignore[arg-type]


class TestSerialisation:
    def test_round_trip(self, iris_schema: DatasetSchema) -> None:
        payload = json.loads(json.dumps(iris_schema.to_dict()))
        assert DatasetSchema.from_dict(payload) == iris_schema
        assert payload["features"][0] == {
            "name": "sepal_length",
            "dtype": "numeric",
            "description": iris_schema.features[0].description,
            "unit": "cm",
        }

    def test_from_dict_accepts_plain_names_and_nulls(self) -> None:
        schema = DatasetSchema.from_dict(
            {
                "features": ["a", {"name": "b", "unit": None, "description": None}],
                "target": "y",
                "class_names": ["n", "p"],
            }
        )
        assert schema.feature_names == ["a", "b"]
        assert schema.feature("b").unit == ""

    def test_from_dict_errors(self) -> None:
        with pytest.raises(SchemaError, match="missing key 'target'"):
            DatasetSchema.from_dict({"features": ["a"], "class_names": ["n", "p"]})
        with pytest.raises(SchemaError, match="invalid feature entry"):
            DatasetSchema.from_dict({"features": [1], "target": "y", "class_names": ["n", "p"]})


class TestValidateFrame:
    def test_orders_coerces_and_drops_extras(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"extra": [1, 2], "b": ["1.5", "2"], "label": ["pos", 0], "a": [1, 2]})
        out = tiny_schema.validate_frame(df)
        assert list(out.columns) == ["a", "b", "label"]
        assert out["b"].dtype == np.float64
        assert out["label"].tolist() == [1, 0]
        assert "extra" in df.columns  # input untouched

    def test_lists_every_missing_and_non_numeric_column(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"b": ["x", "y"]})
        with pytest.raises(SchemaError) as info:
            tiny_schema.validate_frame(df, require_target=True)
        err = info.value
        assert err.missing == ["a", "label"]
        assert err.non_numeric == ["b"]
        assert "missing columns: a, label" in str(err)
        assert "non-numeric columns: b" in str(err)
        assert err.to_dict() == {
            "missing": ["a", "label"],
            "non_numeric": ["b"],
            "invalid_labels": [],
        }

    def test_missing_values_stay_nan(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": [1.0, None], "b": [True, False]})
        out = tiny_schema.validate_frame(df)
        assert np.isnan(out.loc[1, "a"])
        assert out["b"].tolist() == [1.0, 0.0]
        assert "label" not in out.columns

    def test_unlabeled_rows(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "label": ["pos", None, "neg"]})
        out = tiny_schema.validate_frame(df)
        assert str(out["label"].dtype) == "Int64"
        assert out["label"].tolist()[0] == 1
        assert out["label"].isna().tolist() == [False, True, False]
        with pytest.raises(SchemaError, match="1 missing labels"):
            tiny_schema.validate_frame(df, require_target=True)

    def test_all_unlabeled(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": [1], "b": [1], "label": [None]})
        out = tiny_schema.validate_frame(df)
        assert out["label"].isna().all()

    def test_rejects_non_frames(self, tiny_schema: DatasetSchema) -> None:
        with pytest.raises(SchemaError, match="expected a pandas DataFrame"):
            tiny_schema.validate_frame([1, 2])  # type: ignore[arg-type]

    def test_invalid_labels_in_frame(self, tiny_schema: DatasetSchema) -> None:
        df = pd.DataFrame({"a": [1], "b": [1], "label": ["maybe"]})
        with pytest.raises(SchemaError, match="unknown labels"):
            tiny_schema.validate_frame(df)


class TestLabels:
    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("setosa", 0),
            (" virginica ", 2),
            ("1", 1),
            (2, 2),
            (np.int64(1), 1),
            (1.0, 1),
            (np.float32(2.0), 2),
        ],
    )
    def test_encode_accepts_names_and_indices(
        self, iris_schema: DatasetSchema, label: object, expected: int
    ) -> None:
        assert iris_schema.encode_labels([label]).tolist() == [expected]

    @pytest.mark.parametrize("label", ["rose", "7", -1, 3, 1.5, float("nan"), True, None, b"x"])
    def test_encode_rejects_unknown(self, iris_schema: DatasetSchema, label: object) -> None:
        with pytest.raises(SchemaError) as info:
            iris_schema.encode_labels(["setosa", label])
        assert info.value.invalid_labels == [repr(label)]

    def test_all_invalid_labels_reported_once(self, iris_schema: DatasetSchema) -> None:
        with pytest.raises(SchemaError) as info:
            iris_schema.encode_labels(["a", "b", "a"])
        assert info.value.invalid_labels == ["'a'", "'b'"]

    def test_round_trip(self, iris_schema: DatasetSchema) -> None:
        idx = [0, 1, 2, 2, 0]
        names = iris_schema.decode_labels(idx)
        assert names == ["setosa", "versicolor", "virginica", "virginica", "setosa"]
        assert iris_schema.encode_labels(names).tolist() == idx
        assert iris_schema.encode_labels([]).dtype == np.int64

    def test_decode_rejects_out_of_range(self, iris_schema: DatasetSchema) -> None:
        with pytest.raises(SchemaError):
            iris_schema.decode_labels([3])


def _schema(class_names: tuple[str, ...]) -> DatasetSchema:
    return DatasetSchema(features=(FeatureSpec("x"),), target="y", class_names=class_names)


class TestDataLabels:
    """R-04: labels that come from data are matched by name before they are read as positions."""

    def test_zero_one_labels(self) -> None:
        schema = _schema(("0", "1"))
        assert schema.encode_labels([0, 1, "0", "1", 1.0, " 0 "]).tolist() == [0, 1, 0, 1, 1, 0]
        assert schema.accepts_indices is False

    def test_one_two_labels_are_names_not_positions(self) -> None:
        schema = _schema(("1", "2"))
        assert schema.encode_labels([1, 2, "1", "2", 2.0, np.int64(1)]).tolist() == [
            0,
            1,
            0,
            1,
            1,
            0,
        ]
        with pytest.raises(SchemaError) as info:
            schema.encode_labels([0, 3])
        assert info.value.invalid_labels == ["0", "3"]
        assert "expected one of 1, 2)" in str(info.value)
        assert "0..1" not in str(info.value)

    def test_quality_scores(self) -> None:
        schema = _schema(tuple(str(q) for q in range(3, 9)))
        assert schema.encode_labels([3, 8, "5"]).tolist() == [0, 5, 2]
        assert schema.label_names([8, 3]) == ["8", "3"]

    def test_string_labels_still_accept_indices(self) -> None:
        schema = _schema(("cat", "dog"))
        assert schema.accepts_indices is True
        assert schema.encode_labels(["dog", 0, "1"]).tolist() == [1, 0, 1]
        with pytest.raises(SchemaError, match=r"cat, dog or an index 0\.\.1"):
            schema.encode_labels(["bird"])

    def test_mixed_names_disable_positions(self) -> None:
        schema = _schema(("1", "cat"))
        assert schema.encode_labels([1, "cat", "1"]).tolist() == [0, 1, 0]
        with pytest.raises(SchemaError):
            schema.encode_labels([0])

    def test_booleans_are_never_labels(self) -> None:
        with pytest.raises(SchemaError):
            _schema(("0", "1")).encode_labels([True])
        with pytest.raises(SchemaError):
            _schema(("a", "b")).encode_labels([np.bool_(False)])

    def test_indices_are_positions_even_with_numeric_names(self) -> None:
        schema = _schema(("1", "2"))
        assert schema.validate_indices([0, 1, np.int64(1), 1.0]).tolist() == [0, 1, 1, 1]
        assert schema.decode_labels([0, 1]) == ["1", "2"]
        assert schema.indices_of(["2", 0]).tolist() == [1, 0]
        for bad in ([2], [-1], [True], ["x"], [0.5]):
            with pytest.raises(SchemaError):
                schema.indices_of(bad)

    def test_canonical_names_must_be_unique(self) -> None:
        with pytest.raises(SchemaError, match="unique"):
            _schema(("1", "1.0"))

    def test_frame_with_numeric_target(self) -> None:
        schema = _schema(("1", "2"))
        frame = pd.DataFrame({"x": [0.1, 0.2, 0.3], "y": [2, 1, 2]})
        assert schema.validate_frame(frame, require_target=True)["y"].tolist() == [1, 0, 1]
        flags = pd.DataFrame({"x": [0.1, 0.2], "y": [True, False]})
        assert _schema(("False", "True")).validate_frame(flags)["y"].tolist() == [1, 0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, "1"),
        (1.0, "1"),
        (" 1 ", "1"),
        ("2.0", "2"),
        (1.5, "1.5"),
        ("setosa ", "setosa"),
        ("1e3", "1e3"),
        (True, None),
        (float("nan"), None),
        (float("inf"), None),
        (None, None),
        ("", None),
    ],
)
def test_canonical_label(value: object, expected: str | None) -> None:
    assert canonical_label(value) == expected
