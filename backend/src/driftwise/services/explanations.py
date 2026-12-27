"""Explain one prediction (see :mod:`driftwise.core.explain`). Writes nothing."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from driftwise.errors import ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services.models import get_registry_version, schema_of
from driftwise.services.serving import PredictionService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from driftwise.db.models import MLModel
    from driftwise.services.context import AppContext

BACKGROUND_ROWS = 200


@lru_cache(maxsize=32)
def _background(path: Path) -> pd.DataFrame:
    """A fixed random sample of a dataset file. Files are never overwritten, so it stays valid."""
    frame = pd.read_csv(path, encoding="utf-8")
    return frame.sample(min(BACKGROUND_ROWS, len(frame)), random_state=0)


def _load_background(ctx: AppContext, session: Session, model: MLModel) -> pd.DataFrame:
    if model.reference_dataset_id is None:
        raise ValidationFailedError(
            f"Model '{model.name}' has no reference dataset", code="no_reference"
        )
    dataset = dataset_service.get_dataset(session, model.reference_dataset_id)
    return _background(dataset_service.existing_path(ctx, dataset))


def _load(ctx: AppContext, name: str, version: int | None) -> tuple[int, Any]:
    """The champion from the serving cache, or any other version from the registry."""
    if version is None or version == ctx.serving.cached_version(name):
        loaded = ctx.serving.get(name)
        if version in (None, loaded.version):
            return loaded.version, loaded.model
    get_registry_version(ctx, name, int(version))  # 404 for an unknown version
    return int(version), ctx.registry.load_model(name, version)


def explain(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    instance: dict[str, Any],
    version: int | None = None,
) -> dict[str, Any]:
    """Contributions of every input to the prediction of the champion (or of ``version``)."""
    from driftwise.core.evaluation import predict_proba_full
    from driftwise.core.explain import explain_row

    schema = schema_of(model)
    version, estimator = _load(ctx, model.name, version)
    row = PredictionService.prepare_frame(schema, [instance])
    background = _load_background(ctx, session, model)[schema.feature_names]

    def probabilities(frame: pd.DataFrame) -> np.ndarray:
        return predict_proba_full(estimator, frame, schema.n_classes)

    predicted = int(probabilities(row)[0].argmax())
    result = explain_row(lambda frame: probabilities(frame)[:, predicted], row, background)
    return {
        "model_name": model.name,
        "model_version": version,
        "prediction": schema.class_names[predicted],
        "base_value": result.base_value,
        "value": result.value,
        "n_samples": result.n_samples,
        "contributions": sorted(
            (
                {
                    "feature": name,
                    "value": float(row[name].iloc[0]),
                    "contribution": contribution,
                }
                for name, contribution in result.contributions.items()
            ),
            key=lambda item: -abs(item["contribution"]),
        ),
    }
