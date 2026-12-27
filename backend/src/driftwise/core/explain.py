"""Why did a model give this answer? Sampled Shapley values for one row.

The method is model-agnostic (Štrumbelj & Kononenko, 2014). Start from a random row of the
background data, replace its inputs one by one, in random order, with the inputs of the row to
explain, and note how far the output moves at each step. The average move of an input over many
orders and background rows is its contribution. Contributions always add up to the difference
between the output for this row and the average output for the background rows.

It says what moved *the model*, not what is true in the world. Correlated inputs share the credit,
and mixing two rows can create combinations that never occur in practice.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Explanation", "explain_row"]

#: Bounds the cost: at most this many rows are scored for one explanation, in chunks.
MAX_ROWS = 20_000
CHUNK_ROWS = 2_000
MAX_SAMPLES = 200
#: No new chunk starts after this time. The first chunk always runs.
TIME_LIMIT_SECONDS = 10.0


@dataclass(frozen=True)
class Explanation:
    """``base_value + sum(contributions.values()) == value`` (up to rounding errors)."""

    base_value: float
    value: float
    contributions: dict[str, float]
    n_samples: int


def explain_row(
    score: Callable[[pd.DataFrame], np.ndarray],
    row: pd.DataFrame,
    background: pd.DataFrame,
    *,
    seed: int = 0,
) -> Explanation:
    """Explain ``score(row)``, where ``row`` is a frame with one row.

    ``score`` returns one number per row, such as the probability of one class or a predicted
    value. ``background`` holds typical rows with the same columns. Columns can have any type and
    missing values, as long as ``score`` accepts them.
    """
    rng = np.random.default_rng(seed)
    n = row.shape[1]
    # Two paths per sample, one the reverse of the other: this cancels much of the noise. They
    # share their first point (the background row) and their last point (the explained row).
    per_sample = 2 * (n - 1) + 1
    samples = max(1, min(MAX_SAMPLES, MAX_ROWS // per_sample))
    per_chunk = max(1, CHUNK_ROWS // per_sample)
    order = rng.permutation(len(background))
    # The explained row sits behind the background rows, so rows are mixed by position and every
    # column keeps its type.
    pool = pd.concat([background, row.astype(background.dtypes.to_dict())], ignore_index=True)
    explained = len(background)
    value = float(score(row)[0])

    steps = np.arange(1, n)[:, None]
    base_total, totals, done = 0.0, np.zeros(n), 0
    deadline = time.monotonic() + TIME_LIMIT_SECONDS
    while done < samples and (done == 0 or time.monotonic() < deadline):
        size = min(per_chunk, samples - done)
        ranks = [rng.permutation(n) for _ in range(size)]
        picks = []
        for i, rank in enumerate(ranks):
            source = order[(done + i) % len(order)]
            replaced = np.vstack([np.zeros((1, n), bool), rank < steps, (n - 1 - rank) < steps])
            picks.append(np.where(replaced, explained, source))
        index = np.vstack(picks)
        mixed = pd.DataFrame(
            {
                name: pool[name].iloc[index[:, j]].reset_index(drop=True)
                for j, name in enumerate(pool.columns)
            }
        )
        scores = np.asarray(score(mixed), dtype=np.float64).reshape(size, per_sample)
        for rank, points in zip(ranks, scores, strict=True):
            base_total += points[0]
            for inner, position in ((points[1:n], rank), (points[n:], n - 1 - rank)):
                path = np.concatenate([points[:1], inner, [value]])
                totals += np.diff(path)[position]
        done += size
    means = totals / (2 * done)
    return Explanation(
        base_value=float(base_total / done),
        value=value,
        contributions={str(name): float(means[j]) for j, name in enumerate(row.columns)},
        n_samples=done,
    )
