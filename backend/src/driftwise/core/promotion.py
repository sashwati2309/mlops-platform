"""The promotion gate: should a candidate model replace the current champion?

The gate is a pure function so it can be unit tested exhaustively and reused by
the API ("what would happen if...?") without touching the registry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from driftwise.core.metrics import higher_is_better as _higher_is_better
from driftwise.core.shadow import ShadowRule, ShadowVerdict

__all__ = [
    "DEFAULT_GUARDRAIL_METRICS",
    "DEFAULT_GUARDRAIL_TOLERANCE",
    "REASON_CODES",
    "Guardrail",
    "GuardrailResult",
    "PromotionDecision",
    "PromotionPolicy",
    "PromotionReason",
    "decide",
]

PromotionReason = Literal[
    "no_champion",
    "beats_champion",
    "below_floor",
    "did_not_beat_champion",
    "metric_missing",
    "guardrail_failed",
    "shadow_not_passed",
]
REASON_CODES: tuple[PromotionReason, ...] = (
    "no_champion",
    "beats_champion",
    "below_floor",
    "did_not_beat_champion",
    "metric_missing",
    "guardrail_failed",
    "shadow_not_passed",
)

#: Guardrails a new policy starts with: calibration (log loss) and ranking quality (ROC AUC) must
#: not get worse while the primary metric improves.
DEFAULT_GUARDRAIL_METRICS: tuple[str, ...] = ("log_loss", "roc_auc_ovr")
#: Largest allowed regression of a guardrail metric, in that metric's own units.
DEFAULT_GUARDRAIL_TOLERANCE = 0.05

#: Tolerance for float comparisons so 0.95 - 0.945 >= 0.005 behaves as expected.
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Guardrail:
    """A secondary metric the candidate may not regress on by more than ``tolerance``.

    ``tolerance`` is absolute, in the metric's own units, measured in its "worse" direction: a
    ``log_loss`` guardrail with tolerance 0.05 rejects a candidate whose log loss is more than
    0.05 above the champion's; a ``roc_auc_ovr`` guardrail rejects a drop of more than 0.05.
    """

    metric: str
    tolerance: float = DEFAULT_GUARDRAIL_TOLERANCE
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        if not self.metric:
            raise ValueError("guardrail metric must be a non-empty string")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError(f"tolerance must be a finite value >= 0, got {self.tolerance}")

    @classmethod
    def for_metric(cls, metric: str, tolerance: float = DEFAULT_GUARDRAIL_TOLERANCE) -> Guardrail:
        """A guardrail whose direction comes from the metric name."""
        return cls(metric=metric, tolerance=tolerance, higher_is_better=_higher_is_better(metric))


@dataclass(frozen=True)
class GuardrailResult:
    """How the candidate fared on one guardrail. Values are ``None`` when either side lacks the
    metric (for example ``roc_auc_ovr`` on a single-class hold-out); such a guardrail passes."""

    metric: str
    candidate: float | None
    champion: float | None
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class PromotionPolicy:
    """How candidates are judged.

    ``min_delta`` is the improvement over the champion required for promotion,
    measured in the metric's "better" direction. ``min_metric`` is an absolute
    floor (a ceiling when ``higher_is_better`` is false) that every candidate
    must meet, even when there is no champion yet. ``shadow``, when set, also requires a passed
    shadow test against the champion (decision ``shadow_not_passed`` otherwise).
    """

    metric: str = "accuracy"
    min_delta: float = 0.005
    higher_is_better: bool = True
    min_metric: float | None = None
    guardrails: tuple[Guardrail, ...] = ()
    shadow: ShadowRule | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "guardrails", tuple(self.guardrails))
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
            higher_is_better=_higher_is_better(metric),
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
    guardrails: tuple[GuardrailResult, ...] = ()
    #: The shadow test the decision looked at (``ShadowVerdict.to_dict()`` plus ``required`` and
    #: ``test_id``), or ``None`` when the policy does not require one.
    shadow: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        # Accept the JSON form (a list of dicts, as stored in a job result) as well.
        object.__setattr__(
            self,
            "guardrails",
            tuple(
                g if isinstance(g, GuardrailResult) else GuardrailResult(**g)
                for g in self.guardrails
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["guardrails"] = [asdict(g) for g in self.guardrails]
        return data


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
    shadow: ShadowVerdict | None = None,
    shadow_test_id: int | None = None,
    shadow_missing: str = "no shadow test of this version has run yet",
) -> PromotionDecision:
    """Decide whether a candidate should be promoted.

    Order of checks:

    1. ``metric_missing``: the candidate lacks the metric (or it is not finite);
       or a champion exists but lacks it, so the two cannot be compared safely.
    2. ``below_floor``: the candidate misses ``policy.min_metric``.
    3. ``no_champion``: nothing to compare against, promote.
    4. ``beats_champion`` / ``did_not_beat_champion``: the candidate must improve on
       the champion by at least ``min_delta`` (and strictly improve).
    5. ``guardrail_failed``: the candidate beat the champion on the primary metric but
       regressed on a guardrail metric by more than its tolerance (say accuracy up, log
       loss 0.13 → 2.40: an overconfident, badly calibrated model).
    6. ``shadow_not_passed``: everything above passed, but the policy requires a passed shadow
       test (``policy.shadow``) and ``shadow`` is missing or failed. Without a champion there is
       nothing to shadow, so the requirement does not apply.

    ``delta`` is always expressed so that positive means "candidate is better". Whenever a
    champion exists, every guardrail is evaluated and reported in ``guardrails``, so a reader
    can see the secondary metrics even when the primary comparison already decided.
    """
    policy = policy or PromotionPolicy()
    metric = policy.metric
    candidate = _value(candidate_metrics, metric)
    champion = _value(champion_metrics, metric)
    better = "higher" if policy.higher_is_better else "lower"

    checks = (
        _check_guardrails(candidate_metrics, champion_metrics, policy.guardrails)
        if champion_metrics is not None
        else ()
    )

    shadow_info: dict[str, Any] | None = None
    if policy.shadow is not None and champion_metrics is not None:
        shadow_info = {
            "required": True,
            "test_id": shadow_test_id,
            "rule": policy.shadow.to_dict(),
            **(shadow.to_dict() if shadow is not None else {"passed": False, "reason": None}),
        }
        if shadow is None:
            shadow_info["message"] = shadow_missing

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
            guardrails=checks,
            shadow=shadow_info,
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
        beats = (
            f"Candidate {metric} {_fmt(candidate)} beats champion {_fmt(champion)} by "
            f"{_fmt(delta)} ({better} is better, required {_fmt(policy.min_delta)})"
        )
        failed = [g for g in checks if not g.passed]
        if failed:
            regressions = "; ".join(
                f"{g.metric} {_fmt(g.champion or 0.0)} -> {_fmt(g.candidate or 0.0)} "
                f"(tolerance {_fmt(g.tolerance)})"
                for g in failed
            )
            return decision(
                False,
                "guardrail_failed",
                f"{beats}, but it regressed on guardrail metrics: {regressions}.",
                delta,
            )
        if shadow_info is not None and not shadow_info["passed"]:
            return decision(
                False,
                "shadow_not_passed",
                f"{beats}, but the policy requires a passed shadow test and "
                f"{shadow_info['message']}.",
                delta,
            )
        return decision(True, "beats_champion", f"{beats}.", delta)
    return decision(
        False,
        "did_not_beat_champion",
        f"Candidate {metric} {_fmt(candidate)} vs champion {_fmt(champion)}: improvement "
        f"{_fmt(delta)} is below the required {_fmt(policy.min_delta)} ({better} is better).",
        delta,
    )


def _check_guardrails(
    candidate_metrics: Mapping[str, float],
    champion_metrics: Mapping[str, float],
    guardrails: tuple[Guardrail, ...],
) -> tuple[GuardrailResult, ...]:
    results = []
    for guard in guardrails:
        candidate = _value(candidate_metrics, guard.metric)
        champion = _value(champion_metrics, guard.metric)
        passed = True
        if candidate is not None and champion is not None:
            regression = champion - candidate if guard.higher_is_better else candidate - champion
            passed = regression <= guard.tolerance + _TOLERANCE
        results.append(
            GuardrailResult(
                metric=guard.metric,
                candidate=candidate,
                champion=champion,
                tolerance=guard.tolerance,
                passed=passed,
            )
        )
    return tuple(results)
