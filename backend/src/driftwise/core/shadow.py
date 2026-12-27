"""Shadow tests: how a challenger compares with the champion on live traffic.

While a shadow test runs, a sample of live requests is scored a second time by the candidate
version, in the background (see :mod:`driftwise.services.shadow`). Each pair of answers is a
:class:`ShadowPair`. This module turns pairs into numbers (:func:`compare`) and numbers into a
verdict against a rule (:func:`judge`). Both are pure functions, so the promotion gate and the
API share them and they can be tested exhaustively.

* **Agreement rate**: the share of rows where both versions predicted the same class. It needs no
  labels, so it is known from the first request on.
* **Accuracy on labelled rows**: once ground truth arrives (``POST /predictions/{id}/feedback``),
  both versions are scored on the same rows; ``accuracy_delta`` is shadow minus champion.
* **Latency**: mean, median and 95th percentile per row for both versions.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

__all__ = [
    "SHADOW_REASONS",
    "LatencySummary",
    "ShadowCheck",
    "ShadowPair",
    "ShadowReason",
    "ShadowRule",
    "ShadowStats",
    "ShadowVerdict",
    "compare",
    "evidence_complete",
    "judge",
    "latency_summary",
]

ShadowReason = Literal[
    "passed", "too_few_samples", "too_few_labels", "low_agreement", "accuracy_dropped"
]
SHADOW_REASONS: tuple[ShadowReason, ...] = (
    "passed",
    "too_few_samples",
    "too_few_labels",
    "low_agreement",
    "accuracy_dropped",
)

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ShadowPair:
    """One request row answered by both versions. ``label`` is the ground truth, if known."""

    champion: str
    shadow: str
    champion_latency_ms: float | None = None
    shadow_latency_ms: float | None = None
    label: str | None = None


@dataclass(frozen=True)
class LatencySummary:
    """Per-row latency in milliseconds; every value is ``None`` without rows."""

    mean_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


def _percentile(ordered: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (NumPy's default), on sorted input."""
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def latency_summary(values: Iterable[float | None]) -> LatencySummary:
    """Mean, median and p95 of the finite values (``None`` and NaN are skipped)."""
    ordered = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not ordered:
        return LatencySummary()
    return LatencySummary(
        mean_ms=round(sum(ordered) / len(ordered), 4),
        p50_ms=round(_percentile(ordered, 0.5), 4),
        p95_ms=round(_percentile(ordered, 0.95), 4),
    )


@dataclass(frozen=True)
class ShadowStats:
    """Counts and latencies of a shadow test. Rates are ``None`` when their base is zero."""

    samples: int = 0
    agreements: int = 0
    labeled: int = 0
    champion_correct: int = 0
    shadow_correct: int = 0
    champion_latency: LatencySummary = field(default_factory=LatencySummary)
    shadow_latency: LatencySummary = field(default_factory=LatencySummary)

    @property
    def agreement_rate(self) -> float | None:
        return self.agreements / self.samples if self.samples else None

    @property
    def champion_accuracy(self) -> float | None:
        return self.champion_correct / self.labeled if self.labeled else None

    @property
    def shadow_accuracy(self) -> float | None:
        return self.shadow_correct / self.labeled if self.labeled else None

    @property
    def accuracy_delta(self) -> float | None:
        """Shadow accuracy minus champion accuracy on the same labelled rows."""
        if not self.labeled:
            return None
        return (self.shadow_correct - self.champion_correct) / self.labeled

    def to_dict(self) -> dict[str, Any]:
        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 6)

        data = asdict(self)
        data.update(
            agreement_rate=rounded(self.agreement_rate),
            champion_accuracy=rounded(self.champion_accuracy),
            shadow_accuracy=rounded(self.shadow_accuracy),
            accuracy_delta=rounded(self.accuracy_delta),
        )
        return data


def compare(pairs: Iterable[ShadowPair]) -> ShadowStats:
    """Agreement, accuracy on labelled rows and latency of both versions."""
    samples = agreements = labeled = champion_correct = shadow_correct = 0
    champion_ms: list[float | None] = []
    shadow_ms: list[float | None] = []
    for pair in pairs:
        samples += 1
        agreements += pair.champion == pair.shadow
        if pair.label is not None:
            labeled += 1
            champion_correct += pair.champion == pair.label
            shadow_correct += pair.shadow == pair.label
        champion_ms.append(pair.champion_latency_ms)
        shadow_ms.append(pair.shadow_latency_ms)
    return ShadowStats(
        samples=samples,
        agreements=agreements,
        labeled=labeled,
        champion_correct=champion_correct,
        shadow_correct=shadow_correct,
        champion_latency=latency_summary(champion_ms),
        shadow_latency=latency_summary(shadow_ms),
    )


@dataclass(frozen=True)
class ShadowRule:
    """What a shadow test must show before the gate lets its version through.

    * ``min_samples``: rows scored by both versions.
    * ``min_agreement``: lowest allowed agreement rate; ``0`` does not check it.
    * ``min_labeled``: labelled rows needed to compare accuracy; ``0`` does not check accuracy.
    * ``min_accuracy_delta``: shadow accuracy minus champion accuracy must be at least this
      (``0``: at least as accurate; ``-0.01``: at most one point worse).
    """

    min_samples: int = 200
    min_agreement: float = 0.9
    min_labeled: int = 0
    min_accuracy_delta: float = 0.0

    def __post_init__(self) -> None:
        if self.min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        if not 0.0 <= self.min_agreement <= 1.0:
            raise ValueError("min_agreement must be between 0 and 1")
        if self.min_labeled < 0:
            raise ValueError("min_labeled must be 0 or more")
        if not -1.0 <= self.min_accuracy_delta <= 1.0:
            raise ValueError("min_accuracy_delta must be between -1 and 1")

    @property
    def checks_accuracy(self) -> bool:
        return self.min_labeled > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShadowCheck:
    """One requirement of a rule, with what the test showed."""

    name: Literal["samples", "labels", "agreement", "accuracy_delta"]
    required: float
    actual: float | None
    passed: bool


@dataclass(frozen=True)
class ShadowVerdict:
    """Outcome of :func:`judge`. ``reason`` is a stable machine code; checks are all reported."""

    passed: bool
    reason: ShadowReason
    message: str
    checks: tuple[ShadowCheck, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "message": self.message,
            "checks": [asdict(c) for c in self.checks],
        }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _pp(value: float) -> str:
    return f"{value * 100:+.1f} pp"


def evidence_complete(stats: ShadowStats, rule: ShadowRule) -> bool:
    """True once the test has seen enough rows (and labels, when accuracy counts) to be judged."""
    return stats.samples >= rule.min_samples and (
        not rule.checks_accuracy or stats.labeled >= rule.min_labeled
    )


def judge(stats: ShadowStats, rule: ShadowRule) -> ShadowVerdict:
    """Does the shadow test meet the rule?

    Order of checks (the first failure names the reason; every check is reported):

    1. ``too_few_samples``: fewer rows scored by both versions than ``min_samples``.
    2. ``too_few_labels``: accuracy counts but fewer labelled rows than ``min_labeled``.
    3. ``low_agreement``: the versions agree on fewer rows than ``min_agreement``.
    4. ``accuracy_dropped``: shadow accuracy minus champion accuracy is below
       ``min_accuracy_delta``.
    """
    agreement = stats.agreement_rate
    delta = stats.accuracy_delta
    checks: list[ShadowCheck] = [
        ShadowCheck("samples", rule.min_samples, stats.samples, stats.samples >= rule.min_samples)
    ]
    if rule.checks_accuracy:
        checks.append(
            ShadowCheck(
                "labels", rule.min_labeled, stats.labeled, stats.labeled >= rule.min_labeled
            )
        )
    if rule.min_agreement > 0:
        checks.append(
            ShadowCheck(
                "agreement",
                rule.min_agreement,
                agreement,
                agreement is not None and agreement >= rule.min_agreement - _TOLERANCE,
            )
        )
    if rule.checks_accuracy:
        checks.append(
            ShadowCheck(
                "accuracy_delta",
                rule.min_accuracy_delta,
                delta,
                delta is not None and delta >= rule.min_accuracy_delta - _TOLERANCE,
            )
        )
    by_name = {c.name: c for c in checks}

    def verdict(reason: ShadowReason, message: str) -> ShadowVerdict:
        return ShadowVerdict(reason == "passed", reason, message, tuple(checks))

    if not by_name["samples"].passed:
        return verdict(
            "too_few_samples",
            f"the shadow test has {stats.samples} of the {rule.min_samples} rows it needs",
        )
    if "labels" in by_name and not by_name["labels"].passed:
        return verdict(
            "too_few_labels",
            f"the shadow test has {stats.labeled} of the {rule.min_labeled} labelled rows "
            "it needs to compare accuracy",
        )
    if "agreement" in by_name and not by_name["agreement"].passed:
        return verdict(
            "low_agreement",
            f"the versions agree on {_pct(agreement or 0.0)} of {stats.samples} rows, "
            f"below the required {_pct(rule.min_agreement)}",
        )
    if "accuracy_delta" in by_name and not by_name["accuracy_delta"].passed:
        return verdict(
            "accuracy_dropped",
            f"on {stats.labeled} labelled rows the shadow is {_pp(delta or 0.0)} against the "
            f"champion, below the required {_pp(rule.min_accuracy_delta)}",
        )
    parts = [f"{stats.samples} rows"]
    if agreement is not None:
        parts.append(f"agreement {_pct(agreement)}")
    if delta is not None:
        parts.append(f"accuracy {_pp(delta)} on {stats.labeled} labelled rows")
    return verdict("passed", "the shadow test passed: " + ", ".join(parts))
