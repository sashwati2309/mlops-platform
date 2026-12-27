"""Try every algorithm with several settings and pick the best ("try all algorithms").

The search never looks at the hold-out rows. :func:`tune` splits the training frame exactly as
:func:`~driftwise.core.training.train` does (same ``seed``, same ``test_size``), sets the
hold-out aside, and splits the remaining training rows once more into *fit* and *validation*
rows. Every trial is fitted on the fit rows and scored on the validation rows. The caller then
trains the winning settings with :func:`~driftwise.core.training.train`, which scores them on the
untouched hold-out — the same rows the promotion gate re-scores the champion on.

* **Bounded:** at most ``max_trials`` per algorithm, and no new trial starts after
  ``time_budget_s`` seconds.
* **Deterministic:** the candidates come from :class:`random.Random` seeded with the job's seed and
  the algorithm's name, and every model gets the same ``random_state``. The same data and seed
  give the same trials and the same winner.
* **Fair under a budget:** trials run round-robin over the algorithms, each algorithm's defaults
  first, so a short budget still compares every algorithm.
* **Guardrails:** a trial wins only when each guardrail metric is within the tolerance of the best
  value any trial reached for it; then the primary metric decides (ties: the guardrail metrics in
  order, then the earlier trial, so the defaults win a dead heat).
"""

from __future__ import annotations

import itertools
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from driftwise.core.datasets import split
from driftwise.core.evaluation import score_encoded
from driftwise.core.metrics import higher_is_better
from driftwise.core.promotion import Guardrail
from driftwise.core.schema import DatasetSchema
from driftwise.core.training import (
    ALGORITHMS,
    Algorithm,
    build_pipeline,
    resolve_hyperparams,
    split_for_training,
)

__all__ = [
    "MAX_TRIALS_PER_ALGORITHM",
    "SEARCH_MODES",
    "SEARCH_SPACES",
    "Param",
    "SearchMode",
    "Selection",
    "Trial",
    "TuningResult",
    "candidate_params",
    "select_best",
    "tune",
]

SearchMode = Literal["grid", "random"]
SEARCH_MODES: tuple[SearchMode, ...] = get_args(SearchMode)
#: Upper bound of ``max_trials`` (per algorithm) accepted by the API.
MAX_TRIALS_PER_ALGORITHM = 20


@dataclass(frozen=True)
class Param:
    """One hyperparameter of a search space.

    ``grid`` lists the values a grid search combines. With ``low``/``high`` a random search
    draws from that range (``log``: evenly on a log scale; ``integer``: whole numbers);
    without them it picks one of the ``grid`` values.
    """

    name: str
    grid: tuple[Any, ...]
    low: float | None = None
    high: float | None = None
    log: bool = False
    integer: bool = False

    def sample(self, rng: random.Random) -> Any:
        if self.low is None or self.high is None:
            return rng.choice(self.grid)
        if self.log:
            value = math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
        else:
            value = rng.uniform(self.low, self.high)
        return round(value) if self.integer else float(f"{value:.4g}")


#: Small spaces: enough to matter, small enough for a laptop (each trial takes well under a
#: second on the built-in datasets).
SEARCH_SPACES: dict[Algorithm, tuple[Param, ...]] = {
    "random_forest": (
        Param("n_estimators", (100, 300), 50, 400, integer=True),
        Param("max_depth", (None, 4, 8)),
        Param("min_samples_leaf", (1, 3), 1, 8, integer=True),
        Param("max_features", ("sqrt", 0.6)),
    ),
    "gradient_boosting": (
        Param("n_estimators", (100, 200), 50, 300, integer=True),
        Param("learning_rate", (0.05, 0.1, 0.2), 0.02, 0.3, log=True),
        Param("max_depth", (2, 3, 4), 2, 5, integer=True),
        Param("subsample", (1.0, 0.8), 0.6, 1.0),
    ),
    "logistic_regression": (
        Param("C", (0.1, 0.3, 1.0, 3.0, 10.0), 0.01, 100.0, log=True),
        Param("class_weight", (None, "balanced")),
    ),
}


def _key(params: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, repr(v)) for k, v in params.items()))


def candidate_params(
    algorithm: str, max_trials: int, *, search: str = "grid", seed: int = 42
) -> list[dict[str, Any]]:
    """The settings to try for ``algorithm``: its defaults first, then up to ``max_trials - 1``
    distinct others.

    ``grid`` takes the whole grid when it fits and otherwise a seeded sample of it, kept in grid
    order; ``random`` draws each parameter from its range. Settings that resolve to the defaults
    are not repeated.
    """
    if algorithm not in SEARCH_SPACES:
        raise ValueError(f"unknown algorithm {algorithm!r}; choose from {', '.join(ALGORITHMS)}")
    if search not in SEARCH_MODES:
        raise ValueError(f"search must be one of {', '.join(SEARCH_MODES)}, got {search!r}")
    if max_trials < 1:
        raise ValueError(f"max_trials must be at least 1, got {max_trials}")
    space = SEARCH_SPACES[algorithm]
    # Seeded sampling of hyperparameters, not security: a plain PRNG is right here.
    rng = random.Random(f"{seed}:{algorithm}:{search}")  # nosec B311
    defaults = resolve_hyperparams(algorithm, {})
    seen = {_key(defaults)}
    out: list[dict[str, Any]] = [{}]

    def add(params: dict[str, Any]) -> None:
        resolved = _key(resolve_hyperparams(algorithm, dict(params)))
        if resolved not in seen:
            seen.add(resolved)
            out.append(params)

    wanted = max_trials - 1
    if search == "grid":
        grid = [
            dict(zip((p.name for p in space), values, strict=True))
            for values in itertools.product(*(p.grid for p in space))
        ]
        if len(grid) > wanted:
            picked = sorted(rng.sample(range(len(grid)), k=min(len(grid), wanted * 2)))
            grid = [grid[i] for i in picked]
        for params in grid:
            if len(out) > wanted:
                break
            add(params)
    else:
        attempts = 0
        while len(out) <= wanted and attempts < wanted * 20:
            attempts += 1
            add({p.name: p.sample(rng) for p in space})
    return out[:max_trials]


# --------------------------------------------------------------------------- trials
TrialStatus = Literal["ok", "failed", "skipped"]


@dataclass
class Trial:
    """One setting of one algorithm, scored on the validation rows."""

    index: int
    algorithm: str
    hyperparams: dict[str, Any]
    status: TrialStatus = "skipped"
    metrics: dict[str, float] = field(default_factory=dict)
    fit_s: float | None = None
    error: str | None = None
    #: Set by :func:`select_best`.
    eligible: bool = False
    rank: int | None = None
    #: Filled in by the caller that logs trials (for example the MLflow run id).
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "algorithm": self.algorithm,
            "hyperparams": self.hyperparams,
            "status": self.status,
            "metrics": {k: round(float(v), 6) for k, v in self.metrics.items()},
            "fit_s": None if self.fit_s is None else round(self.fit_s, 4),
            "error": self.error,
            "eligible": self.eligible,
            "rank": self.rank,
            "run_id": self.run_id,
        }


@dataclass(frozen=True)
class Selection:
    best: int | None
    notes: tuple[str, ...] = ()


def _better_first(
    metric: str, tie_breakers: Sequence[str] = ()
) -> Callable[[Trial], tuple[float, ...]]:
    """Sort key: the primary metric, then the tie-breaking metrics, then the trial order.

    Fit times are never compared: they vary between runs and would break determinism.
    """
    names = [metric, *(m for m in tie_breakers if m != metric)]
    signs = [-1.0 if higher_is_better(m) else 1.0 for m in names]

    def key(trial: Trial) -> tuple[float, ...]:
        values = [
            s * trial.metrics[m] if m in trial.metrics else math.inf
            for m, s in zip(names, signs, strict=True)
        ]
        return (*values, float(trial.index))

    return key


def select_best(
    trials: Sequence[Trial], metric: str, guardrails: Sequence[Guardrail] = ()
) -> Selection:
    """Mark eligible trials, rank the scored ones and return the index of the winner.

    A trial is eligible when, for every guardrail it reports, it is no more than the tolerance
    worse than the best trial on that metric. When no trial is eligible on every guardrail the
    best by the primary metric wins, and a note says so. Ranks count eligible trials first; ties
    on the primary metric go to the better guardrail metrics, then to the earlier trial.
    """
    for trial in trials:
        trial.eligible, trial.rank = False, None
    scored = [t for t in trials if t.status == "ok" and metric in t.metrics]
    if not scored:
        return Selection(None, ("No trial produced the primary metric.",))
    best_values: dict[str, float] = {}
    for g in guardrails:
        values = [t.metrics[g.metric] for t in scored if g.metric in t.metrics]
        if values:
            best_values[g.metric] = max(values) if g.higher_is_better else min(values)

    def within(trial: Trial) -> bool:
        for g in guardrails:
            if g.metric not in trial.metrics or g.metric not in best_values:
                continue
            gap = best_values[g.metric] - trial.metrics[g.metric]
            if not g.higher_is_better:
                gap = -gap
            if gap > g.tolerance + 1e-9:
                return False
        return True

    for trial in scored:
        trial.eligible = within(trial)
    eligible = [t for t in scored if t.eligible]
    notes: list[str] = []
    if not eligible:
        notes.append(
            "No trial stayed within every guardrail of the best trial; "
            "the best by the primary metric was chosen."
        )
    key = _better_first(metric, [g.metric for g in guardrails])
    ordered = sorted(eligible, key=key) + sorted((t for t in scored if not t.eligible), key=key)
    for rank, trial in enumerate(ordered, start=1):
        trial.rank = rank
    return Selection(ordered[0].index, tuple(notes))


@dataclass
class TuningResult:
    trials: list[Trial]
    best: int | None
    metric: str
    notes: list[str]
    n_fit: int
    n_validation: int
    elapsed_s: float
    budget_exhausted: bool

    @property
    def best_trial(self) -> Trial | None:
        return None if self.best is None else self.trials[self.best]


def tune(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    *,
    algorithms: Sequence[str] = ALGORITHMS,
    max_trials: int = 4,
    search: str = "grid",
    seed: int = 42,
    time_budget_s: float = 300.0,
    metric: str = "accuracy",
    guardrails: Sequence[Guardrail] = (),
    test_size: float = 0.2,
    validation_size: float = 0.25,
    on_trial: Callable[[Trial, int, int], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> TuningResult:
    """Run the search on ``frame`` (as given to :func:`~driftwise.core.training.train`).

    ``on_trial(trial, done, total)`` runs after each trial, also for skipped ones; it may raise
    to stop the search (a cancelled job). Failed fits are recorded, never raised.
    """
    if not algorithms:
        raise ValueError("choose at least one algorithm")
    unknown = sorted(set(algorithms) - set(ALGORITHMS))
    if unknown:
        raise ValueError(f"unknown algorithms: {', '.join(unknown)}")
    if not 0.0 < validation_size < 1.0:
        raise ValueError(f"validation_size must be in (0, 1), got {validation_size}")
    clock = clock or time.monotonic
    started = clock()
    train_df, _holdout = split_for_training(frame, schema, test_size=test_size, seed=seed)
    fit_df, val_df = split(train_df, schema, test_size=validation_size, seed=seed)
    if fit_df[schema.target].nunique() < 2:
        raise ValueError("too few rows to tune: the fit rows hold a single class")
    features = schema.feature_names
    x_fit, y_fit = fit_df[features], fit_df[schema.target].to_numpy(dtype=np.int64)
    x_val, y_val = val_df[features], val_df[schema.target].to_numpy(dtype=np.int64)

    per_algorithm = [
        candidate_params(a, max_trials, search=search, seed=seed) for a in dict.fromkeys(algorithms)
    ]
    order = [
        (algo, params)
        for round_ in itertools.zip_longest(*per_algorithm)
        for algo, params in zip(dict.fromkeys(algorithms), round_, strict=True)
        if params is not None
    ]
    trials = [Trial(i, algo, params) for i, (algo, params) in enumerate(order)]
    exhausted = False
    for done, trial in enumerate(trials, start=1):
        if clock() - started >= time_budget_s:
            exhausted = True
            trial.status, trial.error = "skipped", "time budget used up"
        else:
            t0 = clock()
            try:
                model = build_pipeline(trial.algorithm, trial.hyperparams, seed=seed)
                model.fit(x_fit, y_fit)
                trial.metrics = score_encoded(model, x_val, y_val, schema)
                trial.status = "ok"
            except Exception as exc:  # a setting that cannot fit must not end the search
                trial.status, trial.error = "failed", f"{type(exc).__name__}: {exc}"[:300]
            trial.fit_s = clock() - t0
        if on_trial is not None:
            on_trial(trial, done, len(trials))
    selection = select_best(trials, metric, guardrails)
    return TuningResult(
        trials=trials,
        best=selection.best,
        metric=metric,
        notes=list(selection.notes),
        n_fit=len(fit_df),
        n_validation=len(val_df),
        elapsed_s=clock() - started,
        budget_exhausted=exhausted,
    )
