"""Tests for driftwise.core.quality: when live accuracy counts as too low."""

from __future__ import annotations

import pytest

from driftwise.core.quality import (
    ACTIONS,
    DECISIVE,
    STATUSES,
    AccuracyRule,
    actions,
    decide,
    transition,
)


# --------------------------------------------------------------------------- thresholds
@pytest.mark.parametrize(
    ("floor", "drop", "baseline", "expected"),
    [
        (None, 0.05, 0.92, 0.87),  # relative only
        (0.80, None, 0.92, 0.80),  # absolute only
        (0.80, 0.05, 0.92, 0.87),  # both: the higher (stricter) threshold wins
        (0.90, 0.05, 0.92, 0.90),
        (None, 0.05, None, None),  # relative rule without a baseline cannot apply
        (0.75, 0.05, None, 0.75),  # ... but the floor still does
        (None, None, 0.92, None),
        (None, 0.5, 0.3, 0.0),  # never below zero
    ],
)
def test_threshold_takes_the_stricter_rule(
    floor: float | None, drop: float | None, baseline: float | None, expected: float | None
) -> None:
    assert AccuracyRule(floor=floor, drop=drop).threshold(baseline) == expected


def test_threshold_is_rounded_so_equal_accuracy_is_not_low() -> None:
    # 0.9 - 0.05 is 0.8500000000000001 in floating point; 85 of 100 right must still be ok.
    rule = AccuracyRule(drop=0.05, min_labels=10)
    assert rule.threshold(0.9) == 0.85
    assert decide(rule, n_labeled=100, n_correct=85, baseline=0.9).status == "ok"
    assert decide(rule, n_labeled=100, n_correct=84, baseline=0.9).status == "low"


@pytest.mark.parametrize(
    "kwargs",
    [{"floor": 1.2}, {"floor": -0.1}, {"drop": 1.5}, {"drop": -0.01}, {"min_labels": 0}],
)
def test_rule_rejects_values_out_of_range(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        AccuracyRule(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- decisions
def test_low_accuracy_with_enough_labels_is_low() -> None:
    d = decide(AccuracyRule(drop=0.05, min_labels=30), n_labeled=40, n_correct=30, baseline=0.95)
    assert d.status == "low"
    assert d.decisive
    assert d.accuracy == 0.75
    assert d.threshold == 0.9
    assert d.baseline == 0.95
    assert (d.n_labeled, d.n_correct) == (40, 30)


def test_good_accuracy_is_ok() -> None:
    d = decide(AccuracyRule(floor=0.7, drop=None), n_labeled=50, n_correct=45, baseline=None)
    assert d.status == "ok"
    assert d.decisive
    assert d.accuracy == 0.9


def test_too_few_labels_decide_nothing_even_when_all_are_wrong() -> None:
    d = decide(AccuracyRule(drop=0.05, min_labels=30), n_labeled=29, n_correct=0, baseline=0.95)
    assert d.status == "insufficient_labels"
    assert not d.decisive
    assert d.accuracy == 0.0  # still reported, so the console can show the partial picture
    assert d.threshold == 0.9


def test_no_labels_have_no_accuracy() -> None:
    d = decide(AccuracyRule(), n_labeled=0, n_correct=0, baseline=0.95)
    assert d.status == "insufficient_labels"
    assert d.accuracy is None


def test_exactly_min_labels_is_enough() -> None:
    d = decide(AccuracyRule(floor=0.9, drop=None, min_labels=10), n_labeled=10, n_correct=8,
               baseline=None)  # fmt: skip
    assert d.status == "low"


def test_without_any_applicable_rule_nothing_is_judged() -> None:
    d = decide(AccuracyRule(drop=0.05), n_labeled=100, n_correct=10, baseline=None)
    assert d.status == "no_threshold"
    assert not d.decisive


@pytest.mark.parametrize(("n", "right"), [(-1, 0), (5, 6), (5, -1)])
def test_impossible_counts_are_refused(n: int, right: int) -> None:
    with pytest.raises(ValueError, match="n_correct"):
        decide(AccuracyRule(), n_labeled=n, n_correct=right, baseline=0.9)


# --------------------------------------------------------------------------- state changes
@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (None, "low", "dropped"),
        ("ok", "low", "dropped"),
        ("low", "low", None),  # still low: no second alert
        ("low", "ok", "recovered"),
        (None, "ok", None),  # the first good check is not news
        ("ok", "ok", None),
        ("low", "insufficient_labels", None),  # undecided checks keep the state
        ("ok", "no_threshold", None),
        ("low", "no_champion", None),
    ],
)
def test_events_fire_only_on_a_change_of_state(
    previous: str | None, current: str, expected: str | None
) -> None:
    assert transition(previous, current) == expected


def test_actions() -> None:
    assert actions("alert") == (True, False)
    assert actions("retrain") == (False, True)
    assert actions("both") == (True, True)
    with pytest.raises(ValueError, match="action must be"):
        actions("page")
    assert set(ACTIONS) == {"alert", "retrain", "both"}
    assert set(DECISIVE) <= set(STATUSES)
