"""Tests for driftwise.core.shadow: comparison numbers and the shadow rule."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from driftwise.core.shadow import (
    SHADOW_REASONS,
    LatencySummary,
    ShadowPair,
    ShadowRule,
    ShadowStats,
    compare,
    evidence_complete,
    judge,
    latency_summary,
)


def pairs(spec: list[tuple[str, str, str | None]]) -> list[ShadowPair]:
    return [ShadowPair(champion=c, shadow=s, label=y) for c, s, y in spec]


# ------------------------------------------------------------------------------ latency
def test_latency_summary_matches_numpy() -> None:
    values = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    summary = latency_summary(values)
    assert summary.mean_ms == pytest.approx(np.mean(values))
    assert summary.p50_ms == pytest.approx(np.percentile(values, 50))
    assert summary.p95_ms == pytest.approx(np.percentile(values, 95))


def test_latency_summary_skips_missing_values() -> None:
    assert latency_summary([None, float("nan"), 2.0]) == LatencySummary(2.0, 2.0, 2.0)
    assert latency_summary([]) == LatencySummary(None, None, None)
    assert latency_summary([None]) == LatencySummary()


# ------------------------------------------------------------------------------ compare
def test_compare_counts_agreement_and_labelled_accuracy() -> None:
    stats = compare(
        pairs(
            [
                ("a", "a", "a"),  # both right
                ("a", "b", "b"),  # shadow right
                ("b", "b", "a"),  # both wrong
                ("a", "a", None),  # unlabelled agreement
                ("b", "a", None),  # unlabelled disagreement
            ]
        )
    )
    assert (stats.samples, stats.agreements, stats.labeled) == (5, 3, 3)
    assert (stats.champion_correct, stats.shadow_correct) == (1, 2)
    assert stats.agreement_rate == pytest.approx(0.6)
    assert stats.champion_accuracy == pytest.approx(1 / 3)
    assert stats.shadow_accuracy == pytest.approx(2 / 3)
    assert stats.accuracy_delta == pytest.approx(1 / 3)


def test_compare_latency_of_both_versions() -> None:
    stats = compare(
        [
            ShadowPair("a", "a", champion_latency_ms=1.0, shadow_latency_ms=10.0),
            ShadowPair("a", "a", champion_latency_ms=3.0, shadow_latency_ms=30.0),
        ]
    )
    assert stats.champion_latency.mean_ms == pytest.approx(2.0)
    assert stats.shadow_latency.mean_ms == pytest.approx(20.0)


def test_empty_comparison_has_no_rates() -> None:
    stats = compare([])
    assert stats == ShadowStats()
    assert (stats.agreement_rate, stats.champion_accuracy, stats.accuracy_delta) == (
        None,
        None,
        None,
    )


def test_stats_to_dict_is_json_with_rates() -> None:
    payload = compare(pairs([("a", "a", "a"), ("a", "b", "a"), ("b", "b", None)])).to_dict()
    data = json.loads(json.dumps(payload))
    assert data["agreement_rate"] == pytest.approx(0.666667)
    assert data["accuracy_delta"] == pytest.approx(-0.5)
    assert data["champion_latency"] == {"mean_ms": None, "p50_ms": None, "p95_ms": None}


# ------------------------------------------------------------------------------ rule
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_samples": 0}, "min_samples"),
        ({"min_agreement": 1.5}, "min_agreement"),
        ({"min_labeled": -1}, "min_labeled"),
        ({"min_accuracy_delta": -2}, "min_accuracy_delta"),
    ],
)
def test_rule_validation(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ShadowRule(**kwargs)


def stats_of(samples: int, agreements: int, labeled: int = 0, champ: int = 0, shadow: int = 0):
    return ShadowStats(
        samples=samples,
        agreements=agreements,
        labeled=labeled,
        champion_correct=champ,
        shadow_correct=shadow,
    )


class TestJudge:
    def test_too_few_samples_comes_first(self) -> None:
        verdict = judge(stats_of(10, 0), ShadowRule(min_samples=50))
        assert (verdict.passed, verdict.reason) == (False, "too_few_samples")
        assert verdict.message == "the shadow test has 10 of the 50 rows it needs"
        assert [c.name for c in verdict.checks] == ["samples", "agreement"]

    def test_too_few_labels_when_accuracy_counts(self) -> None:
        rule = ShadowRule(min_samples=10, min_labeled=20)
        verdict = judge(stats_of(30, 30, labeled=5, champ=5, shadow=5), rule)
        assert verdict.reason == "too_few_labels"
        assert "5 of the 20 labelled rows" in verdict.message

    def test_low_agreement(self) -> None:
        verdict = judge(stats_of(100, 80), ShadowRule(min_samples=50, min_agreement=0.9))
        assert verdict.reason == "low_agreement"
        assert verdict.message == (
            "the versions agree on 80.0% of 100 rows, below the required 90.0%"
        )
        agreement = next(c for c in verdict.checks if c.name == "agreement")
        assert (agreement.actual, agreement.required, agreement.passed) == (0.8, 0.9, False)

    def test_exact_agreement_is_enough(self) -> None:
        assert judge(stats_of(10, 9), ShadowRule(min_samples=10, min_agreement=0.9)).passed

    def test_accuracy_dropped(self) -> None:
        rule = ShadowRule(min_samples=10, min_agreement=0.5, min_labeled=10)
        verdict = judge(stats_of(40, 30, labeled=20, champ=18, shadow=15), rule)
        assert verdict.reason == "accuracy_dropped"
        assert "-15.0 pp" in verdict.message
        assert "+0.0 pp" in verdict.message

    def test_a_small_allowed_drop(self) -> None:
        rule = ShadowRule(
            min_samples=10, min_agreement=0, min_labeled=100, min_accuracy_delta=-0.01
        )
        assert judge(stats_of(200, 150, labeled=100, champ=90, shadow=89), rule).passed
        assert not judge(stats_of(200, 150, labeled=100, champ=90, shadow=88), rule).passed

    def test_passed_lists_what_it_saw(self) -> None:
        rule = ShadowRule(min_samples=10, min_agreement=0.8, min_labeled=10)
        verdict = judge(stats_of(50, 48, labeled=10, champ=9, shadow=10), rule)
        assert (verdict.passed, verdict.reason) == (True, "passed")
        assert verdict.message == (
            "the shadow test passed: 50 rows, agreement 96.0%, accuracy +10.0 pp on 10 "
            "labelled rows"
        )
        assert [c.name for c in verdict.checks] == [
            "samples",
            "labels",
            "agreement",
            "accuracy_delta",
        ]
        assert all(c.passed for c in verdict.checks)

    def test_zero_agreement_threshold_is_not_checked(self) -> None:
        verdict = judge(stats_of(20, 0), ShadowRule(min_samples=10, min_agreement=0))
        assert verdict.passed
        assert [c.name for c in verdict.checks] == ["samples"]

    def test_every_reason_is_reachable(self) -> None:
        rule = ShadowRule(min_samples=10, min_agreement=0.9, min_labeled=10)
        seen = {
            judge(stats_of(1, 1), rule).reason,
            judge(stats_of(10, 10, labeled=1, champ=1, shadow=1), rule).reason,
            judge(stats_of(10, 1, labeled=10, champ=5, shadow=5), rule).reason,
            judge(stats_of(10, 10, labeled=10, champ=9, shadow=5), rule).reason,
            judge(stats_of(10, 10, labeled=10, champ=5, shadow=5), rule).reason,
        }
        assert seen == set(SHADOW_REASONS)

    def test_verdict_to_dict_is_json(self) -> None:
        verdict = judge(stats_of(100, 80), ShadowRule(min_samples=50))
        data = json.loads(json.dumps(verdict.to_dict()))
        assert data["reason"] == "low_agreement"
        assert data["checks"][1] == {
            "name": "agreement",
            "required": 0.9,
            "actual": 0.8,
            "passed": False,
        }


def test_evidence_complete_needs_rows_and_labels_when_accuracy_counts() -> None:
    plain = ShadowRule(min_samples=10)
    assert not evidence_complete(stats_of(9, 9), plain)
    assert evidence_complete(stats_of(10, 0), plain)  # agreement is judged, not awaited
    with_labels = ShadowRule(min_samples=10, min_labeled=5)
    assert not evidence_complete(stats_of(10, 10, labeled=4), with_labels)
    assert evidence_complete(stats_of(10, 10, labeled=5), with_labels)


def test_nan_latency_never_reaches_the_summary() -> None:
    assert not math.isnan(latency_summary([float("nan"), 1.0]).mean_ms or 0.0)
