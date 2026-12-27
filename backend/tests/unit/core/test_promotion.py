"""Tests for driftwise.core.promotion."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from driftwise.core.promotion import (
    DEFAULT_GUARDRAIL_METRICS,
    DEFAULT_GUARDRAIL_TOLERANCE,
    REASON_CODES,
    Guardrail,
    PromotionDecision,
    PromotionPolicy,
    decide,
)
from driftwise.core.shadow import ShadowRule, ShadowStats, judge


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
        decide(
            {"accuracy": 0.99, "log_loss": 2.0},
            {"accuracy": 0.9, "log_loss": 0.1},
            PromotionPolicy(guardrails=(Guardrail.for_metric("log_loss"),)),
        ).reason,
        decide({"accuracy": 0.99}, {"accuracy": 0.9}, PromotionPolicy(shadow=ShadowRule())).reason,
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
    assert payload["guardrails"] == []
    assert PromotionDecision(**payload) == d


# ------------------------------------------------------------------------------ guardrails
DEFAULT_GUARDS = tuple(Guardrail.for_metric(m) for m in DEFAULT_GUARDRAIL_METRICS)


def test_reported_case_is_rejected_by_the_guardrails() -> None:
    """R-09: accuracy up 0.0375 but log loss 0.127 -> 2.399 (and ROC AUC 0.995 -> 0.926)."""
    candidate = {"accuracy": 0.9625, "log_loss": 2.399, "roc_auc_ovr": 0.926}
    champion = {"accuracy": 0.925, "log_loss": 0.127, "roc_auc_ovr": 0.995}
    decision = decide(candidate, champion, PromotionPolicy(guardrails=DEFAULT_GUARDS))
    assert decision.promote is False
    assert decision.reason == "guardrail_failed"
    assert decision.delta == pytest.approx(0.0375)
    assert "log_loss 0.1270 -> 2.3990" in decision.message
    assert "roc_auc_ovr 0.9950 -> 0.9260" in decision.message
    assert [asdict(g) for g in decision.guardrails] == [
        {
            "metric": "log_loss",
            "candidate": 2.399,
            "champion": 0.127,
            "tolerance": DEFAULT_GUARDRAIL_TOLERANCE,
            "passed": False,
        },
        {
            "metric": "roc_auc_ovr",
            "candidate": 0.926,
            "champion": 0.995,
            "tolerance": DEFAULT_GUARDRAIL_TOLERANCE,
            "passed": False,
        },
    ]
    payload = decision.to_dict()
    assert json.loads(json.dumps(payload))["guardrails"][0]["passed"] is False
    # without guardrails the same numbers would have been promoted
    assert decide(candidate, champion).reason == "beats_champion"


def test_small_regressions_within_tolerance_pass() -> None:
    decision = decide(
        {"accuracy": 0.95, "log_loss": 0.16, "roc_auc_ovr": 0.97},
        {"accuracy": 0.90, "log_loss": 0.12, "roc_auc_ovr": 0.99},
        PromotionPolicy(guardrails=DEFAULT_GUARDS),
    )
    assert decision.reason == "beats_champion"
    assert all(g.passed for g in decision.guardrails)
    # exactly at the tolerance still passes (float noise included)
    edge = decide(
        {"accuracy": 0.95, "log_loss": 0.15},
        {"accuracy": 0.90, "log_loss": 0.10},
        PromotionPolicy(guardrails=(Guardrail.for_metric("log_loss", 0.05),)),
    )
    assert edge.promote is True


def test_guardrails_are_reported_even_when_the_primary_metric_decides() -> None:
    decision = decide(
        {"accuracy": 0.80, "log_loss": 0.9},
        {"accuracy": 0.90, "log_loss": 0.1},
        PromotionPolicy(guardrails=DEFAULT_GUARDS),
    )
    assert decision.reason == "did_not_beat_champion"
    log_loss, roc_auc = decision.guardrails
    assert log_loss.passed is False
    # a metric missing on either side cannot be compared: reported, and it passes
    assert (roc_auc.candidate, roc_auc.champion, roc_auc.passed) == (None, None, True)
    # no champion: nothing to compare, no guardrails
    assert (
        decide({"accuracy": 0.9}, None, PromotionPolicy(guardrails=DEFAULT_GUARDS)).guardrails == ()
    )


def test_guardrail_on_a_lower_is_better_primary_metric() -> None:
    policy = PromotionPolicy.for_metric(
        "log_loss", guardrails=(Guardrail.for_metric("accuracy", 0.01),)
    )
    decision = decide(
        {"log_loss": 0.10, "accuracy": 0.80}, {"log_loss": 0.20, "accuracy": 0.90}, policy
    )
    assert decision.reason == "guardrail_failed"
    assert Guardrail.for_metric("log_loss").higher_is_better is False


@pytest.mark.parametrize("tolerance", [-0.1, float("nan"), float("inf")])
def test_guardrail_validation(tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        Guardrail("log_loss", tolerance)
    with pytest.raises(ValueError, match="metric"):
        Guardrail("")


# ------------------------------------------------------------------------------ shadow test
SHADOW = PromotionPolicy(shadow=ShadowRule(min_samples=100, min_agreement=0.9))
PASSED = judge(ShadowStats(samples=150, agreements=145), SHADOW.shadow)  # type: ignore[arg-type]
LOW = judge(ShadowStats(samples=150, agreements=100), SHADOW.shadow)  # type: ignore[arg-type]


class TestShadowRequirement:
    def test_no_test_yet_holds_a_winner_back(self) -> None:
        d = decide({"accuracy": 0.99}, {"accuracy": 0.9}, SHADOW)
        assert (d.promote, d.reason) == (False, "shadow_not_passed")
        assert d.delta == pytest.approx(0.09)
        assert "beats champion" in d.message
        assert "requires a passed shadow test" in d.message
        assert "no shadow test of this version has run yet" in d.message
        assert d.shadow is not None
        assert (d.shadow["required"], d.shadow["passed"], d.shadow["test_id"]) == (
            True,
            False,
            None,
        )
        assert d.shadow["rule"]["min_samples"] == 100

    def test_a_failed_test_names_its_reason(self) -> None:
        d = decide({"accuracy": 0.99}, {"accuracy": 0.9}, SHADOW, shadow=LOW, shadow_test_id=7)
        assert (d.promote, d.reason) == (False, "shadow_not_passed")
        assert "agree on 66.7% of 150 rows" in d.message
        assert d.shadow is not None
        assert (d.shadow["reason"], d.shadow["test_id"]) == ("low_agreement", 7)

    def test_a_passed_test_lets_the_winner_through(self) -> None:
        d = decide({"accuracy": 0.99}, {"accuracy": 0.9}, SHADOW, shadow=PASSED, shadow_test_id=3)
        assert (d.promote, d.reason) == (True, "beats_champion")
        assert d.shadow is not None
        assert d.shadow["passed"] is True

    def test_a_passed_test_does_not_rescue_a_loser(self) -> None:
        d = decide({"accuracy": 0.9}, {"accuracy": 0.9}, SHADOW, shadow=PASSED)
        assert d.reason == "did_not_beat_champion"

    def test_guardrails_come_first(self) -> None:
        policy = PromotionPolicy(
            guardrails=(Guardrail.for_metric("log_loss"),), shadow=ShadowRule()
        )
        d = decide({"accuracy": 0.99, "log_loss": 2.0}, {"accuracy": 0.9, "log_loss": 0.1}, policy)
        assert d.reason == "guardrail_failed"

    def test_without_a_champion_there_is_nothing_to_shadow(self) -> None:
        d = decide({"accuracy": 0.9}, None, SHADOW)
        assert (d.promote, d.reason, d.shadow) == (True, "no_champion", None)

    def test_custom_note_when_no_test_can_run(self) -> None:
        d = decide(
            {"accuracy": 0.99},
            {"accuracy": 0.9},
            SHADOW,
            shadow_missing="shadow testing is switched off in this workspace",
        )
        assert d.message.endswith("shadow testing is switched off in this workspace.")

    def test_not_required_means_not_reported(self) -> None:
        assert decide({"accuracy": 0.99}, {"accuracy": 0.9}, shadow=LOW).shadow is None

    def test_round_trips_through_json(self) -> None:
        d = decide({"accuracy": 0.99}, {"accuracy": 0.9}, SHADOW, shadow=LOW, shadow_test_id=7)
        payload = json.loads(json.dumps(d.to_dict()))
        assert PromotionDecision(**payload) == d
