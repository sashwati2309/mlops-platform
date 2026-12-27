"""Model quality: has live accuracy fallen too far? (PLAN §X-10, "model quality monitoring")

Drift checks look at the inputs; this looks at the answers. Live accuracy is the share of
labelled predictions of the champion that were right. A check is *low* when it falls below the
threshold, which is the stricter of two rules:

* ``floor`` — an absolute minimum, for example 0.80;
* ``drop`` — the largest allowed fall below the champion's accuracy on its hold-out data, in
  accuracy points (0.05 = 5 points: 0.92 offline means low below 0.87).

Too few labels decide nothing: a handful of wrong answers says little about a model. Pure
functions only; the service layer reads the database and the registry.
"""

from __future__ import annotations

from dataclasses import dataclass

#: What happens when accuracy falls: an alert, a retrain, or both.
ACTIONS = ("alert", "retrain", "both")
#: Check results that decide the model's state.
DECISIVE = ("ok", "low")
#: Every check result. ``no_champion`` is set by the service (nothing to measure).
STATUSES = (*DECISIVE, "insufficient_labels", "no_threshold", "no_champion")
#: Thresholds are rounded so that 0.90 - 0.05 is 0.85 and not 0.8500000000000001.
_DIGITS = 6


@dataclass(frozen=True)
class AccuracyRule:
    """When live accuracy counts as too low."""

    floor: float | None = None
    drop: float | None = 0.05
    min_labels: int = 30

    def __post_init__(self) -> None:
        if self.floor is not None and not 0.0 <= self.floor <= 1.0:
            raise ValueError("floor must be between 0 and 1")
        if self.drop is not None and not 0.0 <= self.drop <= 1.0:
            raise ValueError("drop must be between 0 and 1")
        if self.min_labels < 1:
            raise ValueError("min_labels must be at least 1")

    def threshold(self, baseline: float | None) -> float | None:
        """The accuracy below which a check is low, or ``None`` when no rule applies.

        ``drop`` needs the champion's hold-out accuracy (``baseline``); without it only the floor
        counts. With both rules the higher threshold wins, so neither can be undercut.
        """
        candidates: list[float] = []
        if self.floor is not None:
            candidates.append(self.floor)
        if self.drop is not None and baseline is not None:
            candidates.append(max(0.0, baseline - self.drop))
        return round(max(candidates), _DIGITS) if candidates else None


@dataclass(frozen=True)
class AccuracyDecision:
    """The outcome of one check."""

    status: str
    n_labeled: int
    n_correct: int
    accuracy: float | None
    baseline: float | None
    threshold: float | None

    @property
    def decisive(self) -> bool:
        return self.status in DECISIVE


def decide(
    rule: AccuracyRule, *, n_labeled: int, n_correct: int, baseline: float | None
) -> AccuracyDecision:
    """Judge ``n_correct`` right answers out of ``n_labeled`` against ``rule``."""
    if n_labeled < 0 or not 0 <= n_correct <= n_labeled:
        raise ValueError("need 0 <= n_correct <= n_labeled")
    accuracy = round(n_correct / n_labeled, _DIGITS) if n_labeled else None
    threshold = rule.threshold(baseline)
    if threshold is None:
        status = "no_threshold"
    elif n_labeled < rule.min_labels:
        status = "insufficient_labels"
    elif accuracy is not None and accuracy < threshold:
        status = "low"
    else:
        status = "ok"
    return AccuracyDecision(status, n_labeled, n_correct, accuracy, baseline, threshold)


def transition(previous: str | None, current: str) -> str | None:
    """``"dropped"``, ``"recovered"`` or ``None``: events fire only when the state changes.

    ``previous`` is the status of the last *decisive* check (``ok`` or ``low``), ``None`` when
    there was none. A check that decides nothing keeps the state as it was.
    """
    if current == "low" and previous != "low":
        return "dropped"
    if current == "ok" and previous == "low":
        return "recovered"
    return None


def actions(action: str) -> tuple[bool, bool]:
    """``(alert, retrain)`` for a policy's ``accuracy_action``."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    return action in ("alert", "both"), action in ("retrain", "both")
