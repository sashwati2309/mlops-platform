"""Shared fixtures for driftwise.core unit tests."""

from __future__ import annotations

import pandas as pd
import pytest

from driftwise.core.datasets import load_builtin
from driftwise.core.schema import DatasetSchema, FeatureSpec


@pytest.fixture
def iris() -> tuple[pd.DataFrame, DatasetSchema]:
    return load_builtin("iris")


@pytest.fixture
def iris_df(iris: tuple[pd.DataFrame, DatasetSchema]) -> pd.DataFrame:
    return iris[0]


@pytest.fixture
def iris_schema(iris: tuple[pd.DataFrame, DatasetSchema]) -> DatasetSchema:
    return iris[1]


@pytest.fixture
def tiny_schema() -> DatasetSchema:
    return DatasetSchema(
        features=(FeatureSpec("a", unit="cm"), FeatureSpec("b")),
        target="label",
        class_names=("neg", "pos"),
    )
