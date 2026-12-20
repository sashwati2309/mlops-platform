"""Tests for driftwise.core.promotion."""

from __future__ import annotations

import json

import pytest

from driftwise.core.promotion import REASON_CODES, PromotionDecision, PromotionPolicy, decide


def test_no_champion_promotes() -> None:
    d = decide({"accuracy": 0.9}, None)
    assert d.promote is True
    assert d.reason == "no_champion"
    assert d.candidate_value == 0.9
    assert d.champion_value is None
    assert d.delta is None
    assert "No champion" in d.message


def test_beats_champion() -> None:
    d = decide({"accuracy": 0.95}, {"accuracy": 0.90})
    assert (d.promote, d.reason) == (True, "beats_champion")
    assert d.delta == pytest.approx(0.05)
    assert "beats champion" in d.message


def test_exact_min_delta_is_enough() -> None:
    d = decide({"accuracy": 0.95}, {"accuracy": 0.945})  # float delta 0.00499999...
    assert d.promote is True


@pytest.mark.parametrize(("candidate", "champion"), [(0.902, 0.9), (0.9, 0.9), (0.85, 0.9)])
def test_did_not_beat_champion(candidate: float, champion: float) -> None:
    d = decide({"accuracy": candidate}, {"accuracy": champion})
    assert (d.promote, d.reason) == (False, "did_not_beat_champion")
    assert d.delta == pytest.approx(candidate - champion)


def test_zero_min_delta_requires_strict_improvement() -> None:
    policy = PromotionPolicy(min_delta=0.0)
    assert decide({"accuracy": 0.9}, {"accuracy": 0.9}, policy).promote is False
    assert decide({"accuracy": 0.9001}, {"accuracy": 0.9}, policy).promote is True


class TestFloor:
    def test_below_floor_without_champion(self) -> None:
        d = decide({"accuracy": 0.6}, None, PromotionPolicy(min_metric=0.8))
        assert (d.promote, d.reason) == (False, "below_floor")
        assert "minimum" in d.message

    def test_floor_beats_improvement(self) -> None:
        d = decide({"accuracy": 0.7}, {"accuracy": 0.5}, PromotionPolicy(min_metric=0.8))
        assert d.reason == "below_floor"

    def test_on_the_floor_passes(self) -> None:
        assert decide({"accuracy": 0.8}, None, PromotionPolicy(min_metric=0.8)).promote

    def test_lower_is_better_ceiling(self) -> None:
        policy = PromotionPolicy(metric="log_loss", higher_is_better=False, min_metric=0.5)
        d = decide({"log_loss": 0.7}, None, policy)
        assert d.reason == "below_floor"
        assert "maximum" in d.message
        assert decide({"log_loss": 0.4}, None, policy).reason == "no_champion"


class TestMetricMissing:
    @pytest.mark.parametrize(
        "candidate", [{}, {"accuracy": None}, {"accuracy": float("nan")}, {"accuracy": "x"}]
    )
    def test_candidate_missing(self, candidate: dict) -> None:
        d = decide(candidate, {"accuracy": 0.9})
        assert (d.promote, d.reason) == (False, "metric_missing")
        assert d.candidate_value is None
        assert "Candidate" in d.message

    def test_champion_missing(self) -> None:
        d = decide({"accuracy": 0.9}, {"f1_macro": 0.9})
        assert (d.promote, d.reason) == (False, "metric_missing")
        assert "Champion" in d.message


class TestLowerIsBetter:
    policy = PromotionPolicy(metric="log_loss", min_delta=0.01, higher_is_better=False)

    def test_lower_wins(self) -> None:
        d = decide({"log_loss": 0.20}, {"log_loss": 0.30}, self.policy)
        assert (d.promote, d.reason) == (True, "beats_champion")
        assert d.delta == pytest.approx(0.10)
        assert "lower is better" in d.message

    def test_higher_loses(self) -> None:
        d = decide({"log_loss": 0.35}, {"log_loss": 0.30}, self.policy)
        assert (d.promote, d.reason) == (False, "did_not_beat_champion")
        assert d.delta == pytest.approx(-0.05)

    def test_for_metric_infers_direction(self) -> None:
        assert PromotionPolicy.for_metric("log_loss").higher_is_better is False
        assert PromotionPolicy.for_metric("accuracy", min_delta=0.0).higher_is_better is True
        assert PromotionPolicy.for_metric("custom_score", min_metric=0.1).min_metric == 0.1


def test_all_reason_codes_covered() -> None:
    seen = {
        decide({"accuracy": 0.9}, None).reason,
        decide({"accuracy": 0.99}, {"accuracy": 0.9}).reason,
        decide({"accuracy": 0.1}, None, PromotionPolicy(min_metric=0.5)).reason,
        decide({"accuracy": 0.9}, {"accuracy": 0.9}).reason,
        decide({}, None).reason,
    }
    assert seen == set(REASON_CODES)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metric": ""}, "metric"),
        ({"min_delta": -0.1}, "min_delta"),
        ({"min_delta": float("inf")}, "min_delta"),
        ({"min_metric": float("nan")}, "min_metric"),
    ],
)
def test_policy_validation(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PromotionPolicy(**kwargs)


def test_decision_to_dict_is_json() -> None:
    d = decide({"accuracy": 0.95}, {"accuracy": 0.9})
    payload = d.to_dict()
    assert json.loads(json.dumps(payload))["reason"] == "beats_champion"
    assert PromotionDecision(**payload) == d
