"""The promotion gate: should a candidate model replace the current champion?

The gate is a pure function so it can be unit tested exhaustively and reused by
the API ("what would happen if...?") without touching the registry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from driftwise.core.evaluation import METRIC_DIRECTIONS

__all__ = [
    "REASON_CODES",
    "PromotionDecision",
    "PromotionPolicy",
    "PromotionReason",
    "decide",
]

PromotionReason = Literal[
    "no_champion", "beats_champion", "below_floor", "did_not_beat_champion", "metric_missing"
]
REASON_CODES: tuple[PromotionReason, ...] = (
    "no_champion",
    "beats_champion",
    "below_floor",
    "did_not_beat_champion",
    "metric_missing",
)

#: Tolerance for float comparisons so 0.95 - 0.945 >= 0.005 behaves as expected.
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class PromotionPolicy:
    """How candidates are judged.

    ``min_delta`` is the improvement over the champion required for promotion,
    measured in the metric's "better" direction. ``min_metric`` is an absolute
    floor (a ceiling when ``higher_is_better`` is false) that every candidate
    must meet, even when there is no champion yet.
    """

    metric: str = "accuracy"
    min_delta: float = 0.005
    higher_is_better: bool = True
    min_metric: float | None = None

    def __post_init__(self) -> None:
        if not self.metric:
            raise ValueError("metric must be a non-empty string")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError(f"min_delta must be a finite value >= 0, got {self.min_delta}")
        if self.min_metric is not None and not math.isfinite(self.min_metric):
            raise ValueError("min_metric must be finite when set")

    @classmethod
    def for_metric(cls, metric: str, *, min_delta: float = 0.005, **kwargs: Any) -> PromotionPolicy:
        """Policy whose direction comes from the metric name (``log_loss``: lower is better)."""
        return cls(
            metric=metric,
            min_delta=min_delta,
            higher_is_better=METRIC_DIRECTIONS.get(metric, True),
            **kwargs,
        )


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of :func:`decide`. ``reason`` is a stable machine code."""

    promote: bool
    reason: PromotionReason
    message: str
    metric: str
    candidate_value: float | None
    champion_value: float | None
    delta: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _value(metrics: Mapping[str, float] | None, key: str) -> float | None:
    if metrics is None or key not in metrics or metrics[key] is None:
        return None
    try:
        value = float(metrics[key])
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def decide(
    candidate_metrics: Mapping[str, float],
    champion_metrics: Mapping[str, float] | None,
    policy: PromotionPolicy | None = None,
) -> PromotionDecision:
    """Decide whether a candidate should be promoted.

    Order of checks:

    1. ``metric_missing``: the candidate lacks the metric (or it is not finite);
       or a champion exists but lacks it, so the two cannot be compared safely.
    2. ``below_floor``: the candidate misses ``policy.min_metric``.
    3. ``no_champion``: nothing to compare against, promote.
    4. ``beats_champion`` / ``did_not_beat_champion``: the candidate must improve on
       the champion by at least ``min_delta`` (and strictly improve).

    ``delta`` is always expressed so that positive means "candidate is better".
    """
    policy = policy or PromotionPolicy()
    metric = policy.metric
    candidate = _value(candidate_metrics, metric)
    champion = _value(champion_metrics, metric)
    better = "higher" if policy.higher_is_better else "lower"

    def decision(
        promote: bool, reason: PromotionReason, message: str, delta: float | None = None
    ) -> PromotionDecision:
        return PromotionDecision(
            promote=promote,
            reason=reason,
            message=message,
            metric=metric,
            candidate_value=candidate,
            champion_value=champion,
            delta=delta,
        )

    if candidate is None:
        return decision(False, "metric_missing", f"Candidate has no value for '{metric}'.")
    if champion_metrics is not None and champion is None:
        return decision(
            False,
            "metric_missing",
            f"Champion has no value for '{metric}', so the candidate cannot be compared; "
            "promote it manually if intended.",
        )

    if policy.min_metric is not None:
        floor = policy.min_metric
        misses = (
            candidate < floor - _TOLERANCE
            if policy.higher_is_better
            else candidate > floor + _TOLERANCE
        )
        if misses:
            bound = "minimum" if policy.higher_is_better else "maximum"
            return decision(
                False,
                "below_floor",
                f"Candidate {metric} {_fmt(candidate)} misses the {bound} of {_fmt(floor)}.",
            )

    if champion is None:
        return decision(
            True,
            "no_champion",
            f"No champion yet; promoting candidate with {metric} {_fmt(candidate)}.",
        )

    delta = candidate - champion if policy.higher_is_better else champion - candidate
    if delta > 0 and delta >= policy.min_delta - _TOLERANCE:
        return decision(
            True,
            "beats_champion",
            f"Candidate {metric} {_fmt(candidate)} beats champion {_fmt(champion)} by "
            f"{_fmt(delta)} ({better} is better, required {_fmt(policy.min_delta)}).",
            delta,
        )
    return decision(
        False,
        "did_not_beat_champion",
        f"Candidate {metric} {_fmt(candidate)} vs champion {_fmt(champion)}: improvement "
        f"{_fmt(delta)} is below the required {_fmt(policy.min_delta)} ({better} is better).",
        delta,
    )
