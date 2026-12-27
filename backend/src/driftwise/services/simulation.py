"""Synthetic production traffic with controllable drift and realistic ground truth.

Each synthetic request is bootstrapped from a row of the model's reference data and jittered; drift
shifts and widens the chosen features (``core.simulate.generate_traffic``). Ground truth is the
**true class of the source row** (plus a little label noise): this models *measurement drift* —
the inputs move but the real class does not — so a champion trained on the old distribution
genuinely loses accuracy, and a retrain on the labelled feedback genuinely wins it back. That is
the behaviour Driftwise exists to demonstrate, measured rather than staged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import MLModel
from driftwise.errors import ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services import models as model_service

if TYPE_CHECKING:
    import pandas as pd

    from driftwise.core.schema import DatasetSchema
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)


def simulate(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    n: int = 200,
    drift: float = 0.0,
    drift_features: Sequence[str] | None = None,
    label_fraction: float = 0.5,
    noise: float = 0.05,
    seed: int | None = None,
    created_at: datetime | None = None,
    batch_size: int = 250,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Send ``n`` synthetic requests through the serving path and label a fraction of them."""
    from driftwise.core.simulate import generate_traffic, label_with_noise
    from driftwise.services import predictions as prediction_service

    if not 1 <= n <= 100_000:
        raise ValidationFailedError("n must be between 1 and 100000", code="invalid_params")
    if not 0.0 <= drift <= 1.0:
        raise ValidationFailedError("drift must be between 0 and 1", code="invalid_params")
    if not 0.0 <= label_fraction <= 1.0:
        raise ValidationFailedError("label_fraction must be between 0 and 1", code="invalid_params")
    schema: DatasetSchema = model_service.schema_of(model)
    unknown = sorted(set(drift_features or ()) - set(schema.feature_names))
    if unknown:
        raise ValidationFailedError(
            "Unknown drift features", code="invalid_params", details={"unknown": unknown}
        )
    reference = dataset_service.load_reference(ctx, session, model)
    traffic: pd.DataFrame = generate_traffic(
        reference,
        schema,
        n,
        drift=drift,
        drift_features=list(drift_features or []) or None,
        seed=seed,
        include_target=True,
    )
    rng = np.random.default_rng(seed)
    stamp = created_at or utcnow()

    served = 0
    labeled = 0
    versions: set[int] = set()
    for start in range(0, len(traffic), batch_size):
        chunk = traffic.iloc[start : start + batch_size]
        outcome = ctx.serving.predict(
            session,
            model,
            [
                {str(k): v for k, v in rec.items()}
                for rec in chunk[schema.feature_names].to_dict("records")
            ],
            source="simulator",
            created_at=stamp,
            commit=False,
        )
        versions.add(outcome.model_version)
        served += len(outcome.rows)
        if label_fraction > 0:
            mask = rng.random(len(chunk)) < label_fraction
            if mask.any():
                truth = label_with_noise(
                    chunk.loc[mask],
                    None,  # ground truth = class of the sampled reference row
                    schema,
                    noise=noise,
                    seed=None if seed is None else seed + start,
                )
                picked = [row for row, keep in zip(outcome.rows, mask, strict=True) if keep]
                for row, label in zip(picked, truth, strict=True):
                    row.label = prediction_service.normalize_label(schema, label)
                    row.label_at = stamp
                labeled += len(picked)
        session.commit()
        ctx.shadow.offer(model, outcome)  # a running shadow test sees simulated traffic too
        if progress is not None:
            progress(min(0.95, served / max(n, 1)))
    logger.info(
        "Simulated %d predictions for %s (drift=%.2f, labelled %d)",
        served,
        model.name,
        drift,
        labeled,
    )
    return {
        "n": served,
        "labeled": labeled,
        "drift": drift,
        "drift_features": list(drift_features or []),
        "model_versions": sorted(versions),
    }
