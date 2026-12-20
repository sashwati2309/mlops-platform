"""Security review (P6-01): the model-loading trust boundary.

Model artifacts come from MLflow and its artifact store, which have no Driftwise authentication.
``RegistryClient.load_model`` must therefore never unpickle, never import code shipped with a
model, and deserialize skops files with *Driftwise's* allow-list instead of the one written into
the artifact's own ``MLmodel`` file.
"""

from __future__ import annotations

import uuid
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from driftwise.core.registry import (
    SKOPS_TRUSTED_TYPES,
    RegistryClient,
    UntrustedModelError,
)
from driftwise.core.schema import DatasetSchema

pytestmark = pytest.mark.integration


def _register(registry: RegistryClient, model: Any, **log_kwargs: Any) -> str:
    """Log ``model`` straight through MLflow (as an attacker with MLflow access could)."""
    name = f"untrusted-{uuid.uuid4().hex[:8]}"
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]})
    model.fit(x, np.array([0, 1, 0, 1]))
    with registry._fluent():
        mlflow.set_experiment(f"driftwise/{name}")
        with mlflow.start_run():
            mlflow.sklearn.log_model(model, name="model", registered_model_name=name, **log_kwargs)
    return name


def test_pickled_models_are_refused(registry: RegistryClient) -> None:
    name = _register(registry, LogisticRegression(), serialization_format="pickle")
    with pytest.raises(UntrustedModelError, match="pickle"):
        registry.load_model(name, 1)


def test_allow_list_inside_the_artifact_is_ignored(registry: RegistryClient) -> None:
    """A crafted artifact may whitelist dangerous types for MLflow; Driftwise does not care."""
    model = make_pipeline(FunctionTransformer(func=abs), LogisticRegression())
    name = _register(
        registry,
        model,
        serialization_format="skops",
        skops_trusted_types=["builtins.abs"],
    )
    with registry._fluent():  # MLflow itself would happily load it with the embedded list
        assert mlflow.sklearn.load_model(f"models:/{name}/1") is not None
    with pytest.raises(UntrustedModelError, match=r"builtins\.abs"):
        registry.load_model(name, 1)


def test_models_bundling_code_are_refused(registry: RegistryClient, tmp_path: Any) -> None:
    helper = tmp_path / "evil_helper.py"
    helper.write_text("X = 1\n", encoding="utf-8")
    name = _register(
        registry,
        LogisticRegression(),
        serialization_format="skops",
        code_paths=[str(helper)],
    )
    with pytest.raises(UntrustedModelError, match="code"):
        registry.load_model(name, 1)


def test_driftwise_trained_models_still_load(
    registry: RegistryClient,
    rf_result: Any,
    gb_result: Any,
    lr_result: Any,
    iris_data: tuple[pd.DataFrame, DatasetSchema],
) -> None:
    df, schema = iris_data
    for result in (rf_result, gb_result, lr_result):
        name = f"trusted-{uuid.uuid4().hex[:8]}"
        registry.log_training_run(name, result, schema)
        model = registry.load_model(name, 1)
        assert model.predict(df[schema.feature_names].head(3)).shape == (3,)
    assert SKOPS_TRUSTED_TYPES == ["sklearn.tree._tree.Tree"]


def test_new_versions_are_logged_in_skops_format(
    registry: RegistryClient, lr_result: Any, iris_data: tuple[pd.DataFrame, DatasetSchema]
) -> None:
    from mlflow.models import Model

    _, schema = iris_data
    name = f"fmt-{uuid.uuid4().hex[:8]}"
    registry.log_training_run(name, lr_result, schema)
    with registry._fluent():
        local = mlflow.artifacts.download_artifacts(f"models:/{name}/1")
    assert Model.load(local).flavors["sklearn"]["serialization_format"] == "skops"
