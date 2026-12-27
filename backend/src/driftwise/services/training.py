"""Training and the promotion gate (SPEC §8 steps 1 and 4).

``run_training`` merges the model's reference data with labelled production rows, trains a
candidate, logs it to MLflow (``challenger`` alias), then asks the promotion policy whether it beats
the champion. The champion is re-scored on **the candidate's own hold-out set** so the comparison
is apples to apples — after drift, the hold-out contains production rows the old champion has never
seen, which is exactly the question the gate must answer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
from sqlalchemy.orm import Session

from driftwise.db.models import MLModel
from driftwise.errors import ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services import events, features, policies
from driftwise.services import models as model_service
from driftwise.services import predictions as prediction_service
from driftwise.services import shadow as shadow_service

if TYPE_CHECKING:
    from driftwise.core.promotion import PromotionDecision, PromotionPolicy
    from driftwise.core.registry import ModelVersionInfo
    from driftwise.core.schema import DatasetSchema
    from driftwise.core.training import Algorithm, TrainResult
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

ProgressFn = Callable[[float], None]


def _noop(_: float) -> None:
    return None


def _round_metrics(values: dict[str, float] | None) -> dict[str, float] | None:
    if values is None:
        return None
    return {k: round(float(v), 6) for k, v in values.items()}


@dataclass(frozen=True)
class TrainingData:
    """The frame a training uses, how it was made, and the data checks run on it."""

    frame: pd.DataFrame
    n_reference_rows: int
    n_feedback_rows: int
    include_feedback: bool
    data_checks: dict[str, Any] | None


def load_training_data(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    include_feedback: bool | None = None,
    job_id: int | None = None,
    actor: str | None = None,
    event_time: datetime | None = None,
) -> TrainingData:
    """Reference rows plus labelled production rows, checked (feature ``data_checks``).

    Raises :class:`~driftwise.services.data_checks.DataChecksFailed` when the checks found
    problems and the model's policy blocks training; the report is stored on the job first.
    """
    from driftwise.core.datasets import build_training_frame
    from driftwise.services import data_checks

    policy = policies.get_policy(session, model.name)
    use_feedback = policy.include_feedback if include_feedback is None else include_feedback
    schema = model_service.schema_of(model)
    reference = dataset_service.load_reference(ctx, session, model)
    feedback = (
        prediction_service.labeled_feedback_frame(session, model, schema) if use_feedback else None
    )
    checks = data_checks.check_training_data(
        ctx, session, model, reference, feedback, job_id=job_id, actor=actor, event_time=event_time
    )
    session.commit()  # release the read transaction before the long computation
    return TrainingData(
        frame=build_training_frame(reference, feedback, schema),
        n_reference_rows=len(reference),
        n_feedback_rows=0 if feedback is None else len(feedback),
        include_feedback=bool(use_feedback),
        data_checks=checks,
    )


def run_training(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    algorithm: str | None = None,
    hyperparams: dict[str, Any] | None = None,
    include_feedback: bool | None = None,
    auto_promote: bool | None = None,
    trigger: str = "manual",
    actor: str | None = None,
    seed: int = 42,
    progress: ProgressFn = _noop,
    event_time: datetime | None = None,
    decision_time: datetime | None = None,
    extra_tags: dict[str, str] | None = None,
    job_id: int | None = None,
    data: TrainingData | None = None,
) -> dict[str, Any]:
    """Train, register and gate a new version. Returns the ``train`` job result (SPEC §7.6).

    ``event_time`` / ``decision_time`` backdate the ``model.trained`` event (and the version's
    creation tag) and the promotion or rejection that follows; the demo seed uses them to replay
    history. Both default to "now"; ``decision_time`` defaults to ``event_time``.

    ``job_id`` tags the run and the version with the job that made them (lineage) and receives
    the data checks. ``data`` reuses a frame that was already loaded and checked (tuning).
    """
    from driftwise.core.registry import CHAMPION, TAG_JOB_ID
    from driftwise.core.training import TrainConfig, train

    policy = policies.get_policy(session, model.name)
    promote_automatically = policy.auto_promote if auto_promote is None else auto_promote
    algo = algorithm or "random_forest"
    if algo not in model_service.ALGORITHMS:
        raise ValidationFailedError(
            f"Unknown algorithm '{algo}'",
            code="invalid_algorithm",
            details={"allowed": list(model_service.ALGORITHMS)},
        )
    schema = model_service.schema_of(model)
    actor = actor or "system"

    if data is None:
        data = load_training_data(
            ctx,
            session,
            model,
            include_feedback=include_feedback,
            job_id=job_id,
            actor=actor,
            event_time=event_time,
        )
    frame = data.frame
    logger.info(
        "Training %s with %s on %d reference rows + %d labelled production rows",
        model.name,
        algo,
        data.n_reference_rows,
        data.n_feedback_rows,
    )
    progress(0.15)

    config = TrainConfig(
        algorithm=cast("Algorithm", algo), hyperparams=hyperparams or {}, seed=seed
    )
    result = train(frame, schema, config)
    logger.info(
        "Trained %s: %s (n_train=%d, n_test=%d, production rows=%d)",
        algo,
        ", ".join(f"{k}={v:.4f}" for k, v in sorted(result.metrics.items())),
        result.n_train,
        result.n_test,
        result.n_production_rows,
    )
    progress(0.5)

    tags = {
        model_service.TAG_TRIGGER: trigger,
        "driftwise.algorithm": algo,
        "driftwise.n_train": str(result.n_train),
        "driftwise.n_production_rows": str(result.n_production_rows),
        "driftwise.actor": actor,
    }
    if event_time is not None:
        tags[model_service.TAG_CREATED_AT] = event_time.isoformat()
    if job_id is not None:
        tags[TAG_JOB_ID] = str(job_id)
    tags.update(extra_tags or {})
    dataset_info = {
        "reference_dataset_id": model.reference_dataset_id,
        "n_reference_rows": data.n_reference_rows,
        "n_feedback_rows": data.n_feedback_rows,
        "n_production_rows": result.n_production_rows,
        "include_feedback": data.include_feedback,
        "source": model.dataset,
    }
    candidate = ctx.registry.log_training_run(
        model.name,
        result,
        schema,
        tags=tags,
        dataset_info=dataset_info,
        run_name=f"{model.name}-{algo}-{trigger}",
    )
    logger.info("Registered %s v%s as challenger", model.name, candidate.version)
    progress(0.75)

    # ---- promotion gate: champion re-scored on the candidate's hold-out set
    gate = policies.promotion_policy(policy)
    verdict = _judge(ctx, session, model, candidate, result, schema, gate)

    # Last checkpoint: a cancel stops the job here, before production changes. Nothing below may
    # raise JobCancelled, or a job that promoted a version would be reported as cancelled.
    progress(0.95)

    display = model.display_name
    trained_message = f"{algo} · {gate.metric} {result.metrics.get(gate.metric, float('nan')):.4f}"
    if result.n_production_rows:
        trained_message += f" · {result.n_production_rows} production rows"

    # Scoring happens outside the lock because it can be slow. If a promotion, a rollback or
    # another training changed the champion meanwhile, that verdict is about the wrong version.
    with ctx.model_lock(model.name):
        current = ctx.registry.get_alias(model.name, CHAMPION)
        if _version(current) != _version(verdict.champion):
            logger.info(
                "The champion changed to v%s during the comparison; judging again",
                _version(current),
            )
            verdict = _judge(ctx, session, model, candidate, result, schema, gate)
        champion, decision = verdict.champion, verdict.decision

        promoted = False
        shadow_test_id: int | None = None
        trained_payload = {
            "version": candidate.version,
            "algorithm": algo,
            "metrics": _round_metrics(result.metrics),
            "n_production_rows": result.n_production_rows,
            "trigger": trigger,
        }
        events.emit(
            session,
            "model.trained",
            f"{display} v{candidate.version} trained",
            message=trained_message,
            severity="info",
            model_name=model.name,
            payload=trained_payload,
            actor=actor,
            created_at=event_time,
        )
        if decision.promote and promote_automatically:
            model_service.promote(
                ctx,
                session,
                model,
                candidate.version,
                actor=actor,
                reason=f"auto: {decision.message}",
                created_at=decision_time or event_time,
            )
            promoted = True
        elif decision.reason == "shadow_not_passed":
            # Not rejected: the candidate beat the champion and waits as the challenger for a
            # shadow test, which promotes it (auto-promote on) or rejects it when it ends.
            test = shadow_service.start_for_gate(
                ctx, session, model, candidate.version, auto_promote=promote_automatically
            )
            shadow_test_id = test.id if test is not None else None
            logger.info(
                "v%s waits for a shadow test (%s)",
                candidate.version,
                f"#{shadow_test_id}" if test is not None else "shadow testing is switched off",
            )
        elif not decision.promote:
            ctx.registry.reject(model.name, candidate.version, reason=decision.message)
            events.emit(
                session,
                "model.rejected",
                f"{display} v{candidate.version} rejected by the promotion gate",
                message=decision.message,
                severity="warning",
                model_name=model.name,
                payload={"version": candidate.version, "decision": decision.to_dict()},
                actor=actor,
                created_at=decision_time or event_time,
            )
        else:
            logger.info(
                "v%s passed the gate but auto_promote is off; left as challenger", candidate.version
            )

    return {
        "version": candidate.version,
        "algorithm": algo,
        "metrics": _round_metrics(result.metrics),
        "champion_version": champion.version if champion else None,
        "champion_metrics": _round_metrics(verdict.champion_metrics),
        "champion_metrics_source": verdict.champion_metrics_source,
        "decision": decision.to_dict(),
        "promoted": promoted,
        "shadow_test_id": shadow_test_id,
        "n_train": result.n_train,
        "n_test": result.n_test,
        "n_production_rows": result.n_production_rows,
        "trigger": trigger,
    }


@dataclass(frozen=True)
class _Verdict:
    """A promotion decision and the champion it was made against."""

    champion: ModelVersionInfo | None
    champion_metrics: dict[str, float] | None
    champion_metrics_source: str | None
    decision: PromotionDecision


def _version(info: ModelVersionInfo | None) -> int | None:
    return None if info is None else info.version


def _judge(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    candidate: ModelVersionInfo,
    result: TrainResult,
    schema: DatasetSchema,
    gate: PromotionPolicy,
) -> _Verdict:
    """Compare the candidate with the current champion (and its shadow test, if required)."""
    from driftwise.core.promotion import decide
    from driftwise.core.registry import CHAMPION

    champion = ctx.registry.get_alias(model.name, CHAMPION)
    metrics: dict[str, float] | None = None
    source = None
    if champion is not None and champion.version != candidate.version:
        metrics, source = _champion_metrics(ctx, model, champion, result, schema)
    shadow: dict[str, Any] = {}
    if gate.shadow is not None and champion is not None:
        if not features.is_enabled(session, ctx.settings, shadow_service.FEATURE):
            shadow["shadow_missing"] = (
                "shadow testing is switched off in this workspace (switch it on, or turn off "
                "the shadow requirement in the policy)"
            )
        else:
            test, found = shadow_service.gate_evidence(
                session, model.name, candidate.version, int(champion.version), gate.shadow
            )
            shadow.update(shadow=found, shadow_test_id=test.id if test else None)
    decision = decide(result.metrics, metrics, gate, **shadow)
    logger.info(
        "Promotion decision for v%s: %s — %s", candidate.version, decision.reason, decision.message
    )
    return _Verdict(champion, metrics, source, decision)


def _champion_metrics(
    ctx: AppContext, model: MLModel, champion: Any, result: Any, schema: Any
) -> tuple[dict[str, float], str]:
    """Score the champion on the candidate's hold-out; fall back to its logged metrics."""
    from driftwise.core.evaluation import evaluate

    try:
        champion_model = ctx.registry.load_model(model.name, champion.version)
        test_df = result.test_df
        if "_source" in getattr(test_df, "columns", []):
            test_df = test_df.drop(columns=["_source"])
        return evaluate(champion_model, test_df, schema), "holdout"
    except Exception as exc:
        logger.warning(
            "Could not re-score champion v%s on the hold-out (%s); using its logged metrics",
            champion.version,
            exc,
        )
        # Empty, not None: None means "no champion" and would promote the candidate unchecked.
        return dict(champion.metrics), "logged"
