"""Search spaces, candidates, selection with guardrails and the bounded, seeded search."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from driftwise.core.promotion import Guardrail
from driftwise.core.schema import DatasetSchema
from driftwise.core.training import resolve_hyperparams, split_for_training, validate_hyperparams
from driftwise.core.tuning import (
    SEARCH_SPACES,
    Param,
    Trial,
    candidate_params,
    select_best,
    tune,
)

ALGOS = tuple(SEARCH_SPACES)


@pytest.mark.parametrize("algorithm", ALGOS)
@pytest.mark.parametrize("search", ["grid", "random"])
def test_candidates_start_with_defaults_and_are_valid_and_distinct(
    algorithm: str, search: str
) -> None:
    params = candidate_params(algorithm, 8, search=search, seed=5)
    assert params[0] == {}
    assert 2 <= len(params) <= 8
    resolved = [
        tuple(sorted(resolve_hyperparams(algorithm, dict(p)).items(), key=str)) for p in params
    ]
    assert len(set(map(repr, resolved))) == len(resolved)  # no setting twice, defaults included
    for p in params:
        validate_hyperparams(algorithm, dict(p))  # scikit-learn accepts every value


@pytest.mark.parametrize("algorithm", ALGOS)
def test_random_values_stay_in_their_ranges(algorithm: str) -> None:
    for params in candidate_params(algorithm, 20, search="random", seed=9)[1:]:
        for spec in SEARCH_SPACES[algorithm]:
            value = params[spec.name]
            if spec.low is None:
                assert value in spec.grid
            else:
                assert spec.low <= value <= spec.high  # type: ignore[operator]
                assert isinstance(value, int) is spec.integer


def test_candidates_are_seeded() -> None:
    assert candidate_params("random_forest", 6, seed=1) == candidate_params(
        "random_forest", 6, seed=1
    )
    assert candidate_params("gradient_boosting", 6, search="random", seed=1) != candidate_params(
        "gradient_boosting", 6, search="random", seed=2
    )


def test_a_small_grid_is_tried_whole() -> None:
    space = SEARCH_SPACES["logistic_regression"]
    size = len(list(itertools.product(*(p.grid for p in space))))
    params = candidate_params("logistic_regression", size + 5)
    # Every grid point resolves to a distinct setting, and C=1/no class weight equals the defaults.
    assert len(params) == size  # the defaults count once, as the first trial


def test_bounds_are_checked() -> None:
    with pytest.raises(ValueError, match="unknown algorithm"):
        candidate_params("svm", 3)
    with pytest.raises(ValueError, match="search"):
        candidate_params("random_forest", 3, search="bayes")
    with pytest.raises(ValueError, match="max_trials"):
        candidate_params("random_forest", 0)
    assert candidate_params("random_forest", 1) == [{}]


def test_param_sampling_on_a_log_scale() -> None:
    import random

    spec = Param("C", (1.0,), 0.01, 100.0, log=True)
    rng = random.Random(0)
    values = [spec.sample(rng) for _ in range(400)]
    assert min(values) >= 0.01
    assert max(values) <= 100.0
    assert sum(v < 1.0 for v in values) > 120  # about half below the geometric middle


def trial(index: int, accuracy: float, log_loss: float, status: str = "ok") -> Trial:
    return Trial(
        index,
        "random_forest",
        {},
        status=status,  # type: ignore[arg-type]
        metrics={"accuracy": accuracy, "log_loss": log_loss} if status == "ok" else {},
    )


def test_selection_respects_guardrails_and_breaks_ties_deterministically() -> None:
    trials = [
        trial(0, 0.90, 0.20),
        trial(1, 0.95, 0.60),  # best accuracy, but log loss 0.4 worse than the best trial's
        trial(2, 0.93, 0.25),
        trial(3, 0.93, 0.22),  # same accuracy as 2, better log loss
        trial(4, 0.0, 0.0, status="failed"),
    ]
    guard = [Guardrail.for_metric("log_loss", 0.05)]
    selection = select_best(trials, "accuracy", guard)
    assert selection.best == 3
    assert selection.notes == ()
    assert [t.eligible for t in trials] == [True, False, True, True, False]
    assert [t.rank for t in trials] == [3, 4, 2, 1, None]  # eligible first, the failed one unranked
    # Without guardrails the primary metric alone decides.
    assert select_best(trials, "accuracy").best == 1
    # Lower is better for log loss.
    assert select_best(trials, "log_loss").best == 0


def test_selection_without_an_eligible_trial_says_so() -> None:
    trials = [trial(0, 0.9, 0.2), trial(1, 0.95, 0.9)]
    guards = [Guardrail.for_metric("log_loss", 0.0), Guardrail.for_metric("accuracy", 0.0)]
    selection = select_best(trials, "accuracy", guards)
    assert selection.best == 1
    assert "No trial stayed within every guardrail" in selection.notes[0]
    assert select_best([trial(0, 0, 0, status="failed")], "accuracy").best is None


def test_tune_is_bounded_seeded_and_never_sees_the_holdout(
    iris_df: pd.DataFrame, iris_schema: DatasetSchema
) -> None:
    seen: list[tuple[int, int]] = []
    kwargs = {"algorithms": ["logistic_regression", "random_forest"], "max_trials": 2, "seed": 11}
    result = tune(iris_df, iris_schema, on_trial=lambda t, d, n: seen.append((d, n)), **kwargs)  # type: ignore[arg-type]
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert [t.algorithm for t in result.trials] == [
        "logistic_regression",
        "random_forest",
        "logistic_regression",
        "random_forest",
    ]
    assert all(t.status == "ok" and "accuracy" in t.metrics for t in result.trials)
    train_rows, holdout = split_for_training(iris_df, iris_schema, seed=11)
    assert result.n_fit + result.n_validation == len(train_rows)
    assert len(holdout) == len(iris_df) - len(train_rows)
    assert result.best is not None
    assert not result.budget_exhausted

    again = tune(iris_df, iris_schema, **kwargs)  # type: ignore[arg-type]
    assert [t.metrics for t in again.trials] == [t.metrics for t in result.trials]
    assert again.best == result.best


def test_budget_skips_the_rest(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    ticks = iter(range(0, 1000, 4))
    result = tune(
        iris_df,
        iris_schema,
        algorithms=["logistic_regression"],
        max_trials=5,
        time_budget_s=10,
        clock=lambda: float(next(ticks)),
    )
    statuses = [t.status for t in result.trials]
    assert statuses[0] == "ok"
    assert statuses[-1] == "skipped"
    assert result.budget_exhausted
    assert all(t.error == "time budget used up" for t in result.trials if t.status == "skipped")


def test_a_failing_setting_does_not_stop_the_search(
    iris_df: pd.DataFrame, iris_schema: DatasetSchema, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.core import tuning

    real = tuning.build_pipeline

    def flaky(algorithm: str, hyperparams: dict, *, seed: int) -> object:
        if hyperparams:
            raise ValueError("boom")
        return real(algorithm, hyperparams, seed=seed)

    monkeypatch.setattr(tuning, "build_pipeline", flaky)
    result = tune(iris_df, iris_schema, algorithms=["random_forest"], max_trials=3)
    assert [t.status for t in result.trials] == ["ok", "failed", "failed"]
    assert result.trials[1].error == "ValueError: boom"
    assert result.best == 0


def test_tune_rejects_bad_input(iris_df: pd.DataFrame, iris_schema: DatasetSchema) -> None:
    with pytest.raises(ValueError, match="at least one"):
        tune(iris_df, iris_schema, algorithms=[])
    with pytest.raises(ValueError, match="unknown algorithms"):
        tune(iris_df, iris_schema, algorithms=["svm"])
    with pytest.raises(ValueError, match="validation_size"):
        tune(iris_df, iris_schema, validation_size=1.0)
    trials = tune(iris_df, iris_schema, algorithms=["logistic_regression"], max_trials=1).trials
    assert trials[0].to_dict()["hyperparams"] == {}
