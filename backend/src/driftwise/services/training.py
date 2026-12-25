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

from sqlalchemy.orm import Session

from driftwise.db.models import MLModel
from driftwise.errors import ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services import events, policies
from driftwise.services import models as model_service
from driftwise.services import predictions as prediction_service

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
) -> dict[str, Any]:
    """Train, register and gate a new version. Returns the ``train`` job result (SPEC §7.6).

    ``event_time`` / ``decision_time`` backdate the ``model.trained`` event (and the version's
    creation tag) and the promotion or rejection that follows; the demo seed uses them to replay
    history. Both default to "now"; ``decision_time`` defaults to ``event_time``.
    """
    from driftwise.core.datasets import build_training_frame
    from driftwise.core.registry import CHAMPION
    from driftwise.core.training import TrainConfig, train

    policy = policies.get_policy(session, model.name)
    use_feedback = policy.include_feedback if include_feedback is None else include_feedback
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

    reference = dataset_service.load_reference(ctx, session, model)
    feedback = (
        prediction_service.labeled_feedback_frame(session, model, schema) if use_feedback else None
    )
    session.commit()  # release the read transaction before the long computation
    logger.info(
        "Training %s with %s on %d reference rows + %d labelled production rows",
        model.name,
        algo,
        len(reference),
        0 if feedback is None else len(feedback),
    )
    frame = build_training_frame(reference, feedback, schema)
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
    tags.update(extra_tags or {})
    dataset_info = {
        "reference_dataset_id": model.reference_dataset_id,
        "n_reference_rows": len(reference),
        "n_feedback_rows": 0 if feedback is None else len(feedback),
        "n_production_rows": result.n_production_rows,
        "include_feedback": bool(use_feedback),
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
    verdict = _judge(ctx, model, candidate, result, schema, gate)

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
            verdict = _judge(ctx, model, candidate, result, schema, gate)
        champion, decision = verdict.champion, verdict.decision

        promoted = False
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
    model: MLModel,
    candidate: ModelVersionInfo,
    result: TrainResult,
    schema: DatasetSchema,
    gate: PromotionPolicy,
) -> _Verdict:
    """Compare the candidate with the current champion."""
    from driftwise.core.promotion import decide
    from driftwise.core.registry import CHAMPION

    champion = ctx.registry.get_alias(model.name, CHAMPION)
    metrics: dict[str, float] | None = None
    source = None
    if champion is not None and champion.version != candidate.version:
        metrics, source = _champion_metrics(ctx, model, champion, result, schema)
    decision = decide(result.metrics, metrics, gate)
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
