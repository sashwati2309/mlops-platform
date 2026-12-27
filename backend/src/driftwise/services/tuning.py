"""The ``tune`` job: try every algorithm with several settings, then train and gate the best.

1. Load and check the training data once (the same rows and checks as a ``train`` job).
2. Search (:func:`driftwise.core.tuning.tune`): each trial is fitted on part of the training rows
   and scored on the rest, never on the hold-out. Every trial is logged as an MLflow run nested
   under one parent run in the model's experiment (tags ``driftwise.kind`` and
   ``driftwise.job_id``), with metrics prefixed ``val_``.
3. Train the winner with :func:`driftwise.services.training.run_training` on the same frame: it is
   registered as a candidate and goes through the normal promotion gate against the champion,
   on the hold-out rows.

The job result is the normal ``train`` result plus ``tuning`` (every trial, the winner, the
budget). While the search runs, ``tuning`` is published on the job as it grows.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from driftwise.db.models import MLModel
from driftwise.errors import ValidationFailedError
from driftwise.services import features, policies, training
from driftwise.services import jobs as job_service
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.core.tuning import Trial
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

FEATURE = "tuning"
DEFAULT_MAX_TRIALS = 4
DEFAULT_TIME_BUDGET_S = 300

_MLFLOW_STATUS = {"ok": "FINISHED", "failed": "FAILED", "skipped": "KILLED"}


def _noop(_: float) -> None:
    return None


def run_tuning(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    params: dict[str, Any],
    *,
    job_id: int | None = None,
    trigger: str = "manual",
    actor: str | None = None,
    progress: Callable[[float], None] = _noop,
) -> dict[str, Any]:
    """Run a tune job (see the module docstring) and return its result."""
    from driftwise.core.registry import TAG_ALGORITHM, TAG_JOB_ID, TAG_RUN_KIND, TAG_TRIGGER
    from driftwise.core.training import ALGORITHMS, resolve_hyperparams
    from driftwise.core.tuning import tune

    # The switch may have been turned off after the job was queued.
    features.ensure_enabled(session, ctx.settings, FEATURE)
    actor = actor or "system"
    algorithms = list(dict.fromkeys(params.get("algorithms") or ALGORITHMS))
    max_trials = int(params.get("max_trials") or DEFAULT_MAX_TRIALS)
    budget = float(params.get("time_budget_s") or DEFAULT_TIME_BUDGET_S)
    search = str(params.get("search") or "grid")
    seed = int(params.get("seed", 42))

    data = training.load_training_data(
        ctx,
        session,
        model,
        include_feedback=params.get("include_feedback"),
        job_id=job_id,
        actor=actor,
    )
    progress(0.05)
    gate = policies.promotion_policy(policies.get_policy(session, model.name))
    logger.info(
        "Tuning %s: %s, up to %d trial(s) each, %s search, %ds budget, seed %d, by %s",
        model.name,
        ", ".join(algorithms),
        max_trials,
        search,
        budget,
        seed,
        gate.metric,
    )
    job_tags = {TAG_JOB_ID: str(job_id)} if job_id is not None else {}
    parent = ctx.registry.start_run(
        model.name,
        run_name=f"{model.name}-tune" + (f"-{job_id}" if job_id is not None else ""),
        tags={**job_tags, TAG_RUN_KIND: "tuning", TAG_TRIGGER: trigger, "driftwise.actor": actor},
        params={
            "algorithms": ",".join(algorithms),
            "search": search,
            "max_trials": max_trials,
            "time_budget_s": budget,
            "seed": seed,
            "metric": gate.metric,
            "guardrails": ",".join(g.metric for g in gate.guardrails) or "none",
        },
    )
    finished: list[dict[str, Any]] = []

    def summary(**extra: Any) -> dict[str, Any]:
        return {
            "metric": gate.metric,
            "search": search,
            "seed": seed,
            "algorithms": algorithms,
            "max_trials": max_trials,
            "time_budget_s": budget,
            "parent_run_id": parent,
            "trials": finished,
            **extra,
        }

    def on_trial(trial: Trial, done: int, total: int) -> None:
        resolved = resolve_hyperparams(trial.algorithm, dict(trial.hyperparams))
        run_id = ctx.registry.start_run(
            model.name,
            run_name=f"{trial.algorithm}-trial-{trial.index + 1}",
            tags={
                **job_tags,
                TAG_RUN_KIND: "tuning_trial",
                TAG_ALGORITHM: trial.algorithm,
                "driftwise.trial": str(trial.index + 1),
            },
            params={"algorithm": trial.algorithm, **resolved, "seed": seed},
            parent_run_id=parent,
        )
        ctx.registry.finish_run(
            run_id,
            status=_MLFLOW_STATUS[trial.status],
            metrics={f"val_{k}": v for k, v in trial.metrics.items()}
            | ({"fit_seconds": trial.fit_s} if trial.fit_s is not None else {}),
            tags={"driftwise.trial_status": trial.status}
            | ({"driftwise.error": trial.error} if trial.error else {}),
        )
        trial.run_id = run_id
        finished.append(trial.to_dict())
        score = trial.metrics.get(gate.metric)
        logger.info(
            "Trial %d/%d %s %s: %s",
            done,
            total,
            trial.algorithm,
            trial.hyperparams or "defaults",
            (
                f"{gate.metric} {score:.4f}"
                if score is not None
                else trial.status + (f" ({trial.error})" if trial.error else "")
            ),
        )
        if job_id is not None:
            with ctx.db.session() as s:
                job_service.set_partial_result(
                    s, job_id, {"tuning": summary(running=True, n_trials=total)}
                )
        progress(0.05 + 0.65 * done / total)

    try:
        outcome = tune(
            data.frame,
            model_service.schema_of(model),
            algorithms=algorithms,
            max_trials=max_trials,
            search=search,
            seed=seed,
            time_budget_s=budget,
            metric=gate.metric,
            guardrails=gate.guardrails,
            on_trial=on_trial,
        )
    except BaseException:
        ctx.registry.finish_run(parent, status="KILLED")
        raise
    trials = [t.to_dict() for t in outcome.trials]  # now with ranks and eligibility
    best = outcome.best_trial
    if best is None:
        ctx.registry.finish_run(parent, status="FAILED")
        raise ValidationFailedError(
            "No trial could be trained, so there is nothing to register",
            code="tuning_failed",
            details={"errors": sorted({t["error"] for t in trials if t["error"]})},
        )
    ctx.registry.finish_run(
        parent,
        metrics={f"best_val_{k}": v for k, v in best.metrics.items()},
        tags={
            "driftwise.best_trial": str(best.index + 1),
            "driftwise.best_run_id": best.run_id or "",
            TAG_ALGORITHM: best.algorithm,
        },
    )
    for note in outcome.notes:
        logger.info(note)
    logger.info(
        "Best: %s %s (trial %d, %s %.4f on validation rows); training it on all training rows",
        best.algorithm,
        best.hyperparams or "defaults",
        best.index + 1,
        gate.metric,
        best.metrics[gate.metric],
    )
    progress(0.72)
    result = training.run_training(
        ctx,
        session,
        model,
        algorithm=best.algorithm,
        hyperparams=best.hyperparams,
        auto_promote=params.get("auto_promote"),
        trigger=trigger,
        actor=actor,
        seed=seed,
        progress=lambda v: progress(0.72 + 0.28 * v),
        job_id=job_id,
        data=data,
        extra_tags={"driftwise.tuning_run_id": parent},
    )
    finished[:] = trials
    return {
        **result,
        "tuning": summary(
            running=False,
            n_trials=len(trials),
            n_succeeded=sum(t["status"] == "ok" for t in trials),
            n_failed=sum(t["status"] == "failed" for t in trials),
            n_skipped=sum(t["status"] == "skipped" for t in trials),
            best_index=best.index,
            best_run_id=best.run_id,
            notes=outcome.notes,
            n_fit_rows=outcome.n_fit,
            n_validation_rows=outcome.n_validation,
            search_s=round(outcome.elapsed_s, 3),
            budget_exhausted=outcome.budget_exhausted,
        ),
    }
