"""Synthetic production traffic with controllable drift, and noisy ground truth.

The simulator powers the demo and the closed-loop tests: it produces inputs that
look like the reference data, optionally shifted, so drift detection, feedback
collection and retraining can be exercised end to end without real users.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from driftwise.core.schema import DatasetSchema, SchemaError

__all__ = ["JITTER_SCALE", "generate_traffic", "label_with_noise"]

#: Standard deviation of the gaussian jitter, as a fraction of each feature's std.
JITTER_SCALE = 0.1
#: Mean shift at ``drift=1``, in reference standard deviations.
MAX_SHIFT_STD = 2.0


def generate_traffic(
    reference: pd.DataFrame,
    schema: DatasetSchema,
    n: int,
    *,
    drift: float = 0.0,
    drift_features: Sequence[str] | None = None,
    seed: int | None = None,
    include_target: bool = False,
) -> pd.DataFrame:
    """Sample ``n`` rows of feature values that resemble ``reference``.

    Rows are bootstrapped from the reference and jittered with gaussian noise
    (``JITTER_SCALE`` x the feature's std). With ``drift`` in ``[0, 1]`` the chosen
    features (default: all) are shifted by ``drift x 2 std`` and their spread around
    the reference mean is scaled by ``1 + drift``:

    ``x' = mean + (x - mean) * (1 + drift) + drift * 2 * std``

    Features that are never negative in the reference stay non-negative. The
    output has only the feature columns, in schema order, and is reproducible for
    a fixed ``seed``.

    With ``include_target=True`` (and a labeled reference) the target column of each
    sampled source row is appended, as class names. This models *measurement drift*: the inputs
    shift but the true class does not, so a model trained on the reference degrades
    and retraining on labeled production data recovers accuracy.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not 0.0 <= drift <= 1.0:
        raise ValueError(f"drift must be in [0, 1], got {drift}")
    features = schema.feature_names
    chosen = list(features) if drift_features is None else list(drift_features)
    unknown = [name for name in chosen if name not in features]
    if unknown:
        raise SchemaError(f"unknown drift features: {', '.join(unknown)}", missing=unknown)

    validated = schema.validate_frame(reference, require_target=include_target)
    data = validated.dropna(subset=features)
    if data.empty:
        raise ValueError("reference has no complete rows to sample from")
    values = data[features].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)

    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(values.shape[1])
    std = np.where(std > 0, std, np.maximum(np.abs(mean), 1.0) * 0.01)

    rows = rng.integers(0, len(values), size=n)
    sample = values[rows]
    sample = sample + rng.normal(0.0, 1.0, size=sample.shape) * (JITTER_SCALE * std)

    if drift > 0 and chosen:
        mask = np.isin(features, chosen)
        shifted = mean + (sample - mean) * (1.0 + drift) + drift * MAX_SHIFT_STD * std
        sample[:, mask] = shifted[:, mask]

    non_negative = values.min(axis=0) >= 0
    sample[:, non_negative] = np.clip(sample[:, non_negative], 0.0, None)
    traffic = pd.DataFrame(np.round(sample, 4), columns=features)
    if include_target:
        names = np.asarray(schema.class_names, dtype=object)
        traffic[schema.target] = names[data[schema.target].to_numpy(dtype=np.int64)[rows]]
    return traffic


def label_with_noise(
    df: pd.DataFrame,
    true_model: Any | None,
    schema: DatasetSchema,
    *,
    noise: float = 0.05,
    seed: int | None = None,
) -> list[str]:
    """Synthetic ground-truth labels: ``true_model``'s predictions, flipped with prob ``noise``.

    ``true_model`` is an "oracle" fitted on the reference data (any object with
    ``predict``). Pass ``None`` to use the frame's own target column instead (see
    ``generate_traffic(include_target=True)``). A flipped label is replaced by a
    uniformly chosen *different* class. Returns class names.
    """
    if not 0.0 <= noise <= 1.0:
        raise ValueError(f"noise must be in [0, 1], got {noise}")
    if len(df) == 0:
        return []
    if true_model is None:
        if schema.target not in df.columns:
            raise ValueError(
                f"true_model is None but the frame has no {schema.target!r} column to use"
            )
        labels = schema.encode_labels(df[schema.target].tolist())
    else:
        features = schema.validate_frame(df)[schema.feature_names]
        labels = schema.indices_of(list(np.asarray(true_model.predict(features))))
    rng = np.random.default_rng(seed)
    flip = rng.random(len(labels)) < noise
    if flip.any():
        offsets = rng.integers(1, schema.n_classes, size=int(flip.sum()))
        labels[flip] = (labels[flip] + offsets) % schema.n_classes
    return schema.decode_labels(labels.tolist())
