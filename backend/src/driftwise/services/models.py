"""Model catalogue: the ``ml_models`` table joined with the MLflow registry.

The database owns what MLflow does not know about (display name, dataset, schema, policy,
monitoring state); MLflow owns versions, metrics and aliases. This module assembles the
``ModelSummary`` / ``ModelDetail`` / ``ModelVersion`` shapes of the REST API (SPEC §7.4).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import DriftReport, MLModel, Prediction
from driftwise.errors import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    ValidationFailedError,
)
from driftwise.services import datasets as dataset_service
from driftwise.services import events, jobs, policies

if TYPE_CHECKING:
    from driftwise.core.registry import ModelVersionInfo
    from driftwise.core.schema import DatasetSchema
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")
#: Tag that overrides a version's creation time (used by the demo seed to backdate history).
TAG_CREATED_AT = "driftwise.created_at"
TAG_TRIGGER = "driftwise.trigger"
ALGORITHMS = ("random_forest", "gradient_boosting", "logistic_regression")
#: A feature PSI above this marks a model as "warning" even when no feature crossed its threshold.
WARNING_PSI = 0.1
LIVE_ACCURACY_DAYS = 7


# ------------------------------------------------------------------------------ lookups
def get_model(session: Session, name: str) -> MLModel:
    model = session.scalar(select(MLModel).where(MLModel.name == name))
    if model is None:
        raise NotFoundError(f"Model '{name}' not found", details={"model": name})
    return model


def ensure_active(model: MLModel) -> None:
    """409 ``model_archived`` unless the model is in use."""
    if model.archived_at is not None:
        raise ConflictError(
            f"Model '{model.name}' is archived. Restore it first.",
            code="model_archived",
            details={"model": model.name},
        )


def get_active_model(session: Session, name: str) -> MLModel:
    model = get_model(session, name)
    ensure_active(model)
    return model


def list_model_rows(session: Session, *, archived: bool | None = False) -> list[MLModel]:
    """Models in creation order: those in use, the archived ones (``True``) or all (``None``)."""
    query = select(MLModel).order_by(MLModel.created_at, MLModel.id)
    if archived is not None:
        query = query.where(
            MLModel.archived_at.is_not(None) if archived else MLModel.archived_at.is_(None)
        )
    return list(session.scalars(query).all())


def schema_of(model: MLModel) -> DatasetSchema:
    from driftwise.core.schema import DatasetSchema

    return DatasetSchema.from_dict(model.schema)


def _is_missing_model_error(exc: Exception) -> bool:
    from driftwise.core.registry import RegistryNotFoundError

    if isinstance(exc, RegistryNotFoundError):
        return True
    return "RESOURCE_DOES_NOT_EXIST" in str(getattr(exc, "error_code", "")) or (
        "RESOURCE_DOES_NOT_EXIST" in str(exc)
    )


def _unavailable(exc: Exception) -> ServiceUnavailableError:
    return ServiceUnavailableError(
        "The model registry (MLflow) is unavailable",
        code="registry_unavailable",
        details={"reason": str(exc)[:300]},
    )


def registry_versions(ctx: AppContext, name: str) -> list[ModelVersionInfo]:
    """Versions of ``name`` newest first; empty when the model was never trained."""
    try:
        return ctx.registry.list_versions(name)
    except Exception as exc:
        if _is_missing_model_error(exc):
            return []
        logger.warning("MLflow registry unavailable while listing %s: %s", name, exc)
        raise _unavailable(exc) from exc


def get_registry_version(ctx: AppContext, name: str, version: int) -> ModelVersionInfo:
    try:
        return ctx.registry.get_version(name, version)
    except Exception as exc:
        if _is_missing_model_error(exc):
            raise NotFoundError(
                f"Version {version} of '{name}' not found",
                details={"model": name, "version": version},
            ) from exc
        raise _unavailable(exc) from exc


# --------------------------------------------------------------------------- shapes
def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        from datetime import UTC

        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _int_or_none(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def version_dict(info: ModelVersionInfo) -> dict[str, Any]:
    """``ModelVersion`` (SPEC §7.4) from a registry record."""
    from driftwise.core.registry import TAG_PROMOTED_AT, TAG_PROMOTED_BY, TAG_REASON

    tags = dict(info.tags)
    params = {k: str(v) for k, v in info.params.items()}
    created_at = _parse_ts(tags.get(TAG_CREATED_AT)) or info.created_at
    return {
        "version": int(info.version),
        "run_id": info.run_id,
        "aliases": list(info.aliases),
        "status": info.status,
        "metrics": {k: float(v) for k, v in info.metrics.items()},
        "params": params,
        "tags": tags,
        "algorithm": params.get("algorithm") or tags.get("driftwise.algorithm"),
        "created_at": created_at,
        "promoted_at": _parse_ts(tags.get(TAG_PROMOTED_AT)),
        "promoted_by": tags.get(TAG_PROMOTED_BY),
        "reason": tags.get(TAG_REASON),
        "n_train": _int_or_none(params.get("n_train", tags.get("driftwise.n_train"))),
        "n_production_rows": _int_or_none(
            params.get("n_production_rows", tags.get("driftwise.n_production_rows"))
        )
        or 0,
        "trigger": tags.get(TAG_TRIGGER),
        "description": info.description,
    }


def version_ref(info: ModelVersionInfo | None) -> dict[str, Any] | None:
    if info is None:
        return None
    data = version_dict(info)
    return {
        "version": data["version"],
        "metrics": data["metrics"],
        "promoted_at": data["promoted_at"],
        "algorithm": data["algorithm"],
    }


def version_detail(ctx: AppContext, model: MLModel, version: int) -> dict[str, Any]:
    """``ModelVersionDetail``: version + confusion matrix, class names, feature importance."""
    info = get_registry_version(ctx, model.name, version)
    data = version_dict(info)
    try:
        artifacts = ctx.registry.get_version_artifacts(model.name, version)
    except Exception as exc:  # artifact store hiccup: degrade to "no data"
        logger.warning("Could not read artifacts of %s v%s: %s", model.name, version, exc)
        artifacts = {}
    data["confusion_matrix"] = artifacts.get("confusion_matrix") or []
    data["class_names"] = list(artifacts.get("class_names") or model.schema.get("class_names", []))
    data["feature_importance"] = {
        k: float(v) for k, v in (artifacts.get("feature_importance") or {}).items()
    }
    return data


# ------------------------------------------------------------------------- monitoring
@dataclass(frozen=True)
class DriftState:
    status: str
    drift_share: float | None
    last_check_at: datetime | None
    n_drifted: int | None
    n_features: int | None


def drift_state(report: DriftReport | None) -> DriftState:
    """``healthy`` / ``warning`` / ``drifting`` / ``unknown`` from the latest drift report."""
    if report is None:
        return DriftState("unknown", None, None, None, None)
    if report.dataset_drift:
        status = "drifting"
    else:
        features = (report.result or {}).get("features") or []
        high_psi = any(float(f.get("psi") or 0.0) > WARNING_PSI for f in features)
        status = "warning" if report.drift_share > 0 or high_psi else "healthy"
    return DriftState(
        status, report.drift_share, report.created_at, report.n_drifted, report.n_features
    )


def latest_reports(session: Session, names: Iterable[str] | None = None) -> dict[str, DriftReport]:
    latest_ids = select(func.max(DriftReport.id)).group_by(DriftReport.model_name)
    query = select(DriftReport).where(DriftReport.id.in_(latest_ids))
    if names is not None:
        query = query.where(DriftReport.model_name.in_(list(names)))
    return {r.model_name: r for r in session.scalars(query)}


def _prediction_stats(session: Session, now: datetime) -> tuple[dict[str, int], dict[str, float]]:
    from driftwise.services.predictions import rolling_window

    day_ago, now = rolling_window(now, 24)  # the window /models/{name}/traffic sums up to
    counts = dict(
        session.execute(
            select(Prediction.model_name, func.count())
            .where(Prediction.created_at >= day_ago, Prediction.created_at <= now)
            .group_by(Prediction.model_name)
        ).all()
    )
    since = now - timedelta(days=LIVE_ACCURACY_DAYS)
    correct = func.sum(case((Prediction.label == Prediction.prediction, 1), else_=0))
    accuracy: dict[str, float] = {}
    for name, n_labeled, n_correct in session.execute(
        select(Prediction.model_name, func.count(), correct)
        .where(Prediction.label.is_not(None), Prediction.created_at >= since)
        .group_by(Prediction.model_name)
    ):
        if n_labeled:
            accuracy[name] = round(float(n_correct or 0) / float(n_labeled), 4)
    return counts, accuracy


# ---------------------------------------------------------------------------- summaries
def summarize_many(
    ctx: AppContext, session: Session, models: list[MLModel]
) -> list[dict[str, Any]]:
    """``ModelSummary`` for each model (batched DB aggregates, one registry call per model)."""
    now = utcnow()
    counts, accuracy = _prediction_stats(session, now)
    reports = latest_reports(session, [m.name for m in models])
    return [
        _summary(ctx, m, reports.get(m.name), counts.get(m.name, 0), accuracy.get(m.name))
        for m in models
    ]


def _summary(
    ctx: AppContext,
    model: MLModel,
    report: DriftReport | None,
    predictions_24h: int,
    live_accuracy: float | None,
) -> dict[str, Any]:
    from driftwise.core.registry import CHALLENGER, CHAMPION

    versions = registry_versions(ctx, model.name)
    champion = next((v for v in versions if CHAMPION in v.aliases), None)
    challenger = next((v for v in versions if CHALLENGER in v.aliases), None)
    state = drift_state(report)
    schema = model.schema or {}
    return {
        "name": model.name,
        "display_name": model.display_name,
        "description": model.description,
        "task": model.task,
        "dataset": model.dataset,
        "n_features": len(schema.get("features", [])),
        "class_names": list(schema.get("class_names", [])),
        "champion": version_ref(champion),
        "challenger": version_ref(challenger),
        "latest_version": versions[0].version if versions else None,
        "n_versions": len(versions),
        "drift_status": state.status,
        "last_drift_check_at": state.last_check_at,
        "drift_share": state.drift_share,
        "predictions_24h": predictions_24h,
        "live_accuracy": live_accuracy,
        "archived_at": model.archived_at,
        "created_at": model.created_at,
        "updated_at": model.updated_at,
    }


def summarize(ctx: AppContext, session: Session, model: MLModel) -> dict[str, Any]:
    return summarize_many(ctx, session, [model])[0]


def policy_dict(policy: Any) -> dict[str, Any]:
    return {field: getattr(policy, field) for field in (*policies.EDITABLE_FIELDS,)} | {
        "model_name": policy.model_name,
        "updated_at": policy.updated_at,
        "updated_by": policy.updated_by,
    }


def detail(ctx: AppContext, session: Session, model: MLModel) -> dict[str, Any]:
    """``ModelDetail`` = summary + schema + policy (+ reference dataset id)."""
    data = summarize(ctx, session, model)
    schema = model.schema or {}
    data["schema"] = {
        "features": [
            {
                "name": f.get("name"),
                "dtype": f.get("dtype", "numeric"),
                "description": f.get("description", ""),
                "unit": f.get("unit", ""),
            }
            for f in schema.get("features", [])
        ],
        "target": schema.get("target"),
        "class_names": list(schema.get("class_names", [])),
    }
    data["policy"] = policy_dict(policies.get_policy(session, model.name))
    data["reference_dataset_id"] = model.reference_dataset_id
    data["ignored_columns"] = dataset_service.ignored_columns(session, model)
    return data


# ---------------------------------------------------------------------------- mutations
def create_model(
    ctx: AppContext,
    session: Session,
    *,
    name: str,
    display_name: str,
    description: str = "",
    dataset: str,
    train_now: bool = True,
    algorithm: str | None = None,
    target: str | None = None,
    actor: str | None = None,
    trigger: str = "manual",
) -> tuple[MLModel, int | None]:
    """Register a model backed by a built-in dataset (``iris``) or an upload (``dataset:<id>``).

    The model's reference data is materialised as its own CSV under ``DATA_DIR`` so later uploads
    can never overwrite it. Returns ``(model, initial_job_id)``.
    """
    from driftwise.core.datasets import BUILTIN_DATASETS

    if not NAME_RE.match(name):
        raise ValidationFailedError(
            "Model names must be 2-63 characters of lowercase letters, digits, '.', '_' or '-'",
            code="invalid_name",
            details={"field": "name"},
        )
    if session.scalar(select(MLModel.id).where(MLModel.name == name)) is not None:
        raise ConflictError(f"Model '{name}' already exists", code="model_exists")
    if algorithm is not None and algorithm not in ALGORITHMS:
        raise ValidationFailedError(
            f"Unknown algorithm '{algorithm}'",
            code="invalid_algorithm",
            details={"allowed": list(ALGORITHMS)},
        )

    if dataset in BUILTIN_DATASETS:
        reference, schema = dataset_service.materialize_builtin_reference(
            ctx, session, model_name=name, builtin=dataset, actor=actor
        )
    elif dataset.startswith("dataset:"):
        reference, schema = dataset_service.reference_from_upload(
            ctx, session, model_name=name, dataset_ref=dataset, target=target, actor=actor
        )
    else:
        raise ValidationFailedError(
            f"Unknown dataset '{dataset}'",
            code="invalid_dataset",
            details={"allowed": [*BUILTIN_DATASETS, "dataset:<id>"]},
        )

    reference_path = dataset_service.dataset_path(ctx, reference)
    try:
        model = MLModel(
            name=name,
            display_name=display_name or name,
            description=description or "",
            task="classification",
            dataset=dataset,
            schema=schema.to_dict(),
            reference_dataset_id=reference.id,
        )
        session.add(model)
        session.add(policies.default_policy(name, actor))
        session.flush()
        events.emit(
            session,
            "model.created",
            f"Model {display_name or name} created",
            message=f"Dataset {dataset}, {len(schema.features)} features, "
            f"{len(schema.class_names)} classes",
            severity="info",
            model_name=name,
            payload={"dataset": dataset, "reference_dataset_id": reference.id},
            actor=actor,
            commit=False,
        )
        session.commit()
    except IntegrityError as exc:  # the same name was created after the check above
        session.rollback()
        dataset_service.remove_file(reference_path)
        raise ConflictError(f"Model '{name}' already exists", code="model_exists") from exc
    except BaseException:
        session.rollback()
        dataset_service.remove_file(reference_path)  # the snapshot written above
        raise

    initial_job_id: int | None = None
    if train_now:
        params: dict[str, Any] = {}
        if algorithm:
            params["algorithm"] = algorithm
        job = jobs.enqueue(
            session, "train", model_name=name, params=params, trigger=trigger, created_by=actor
        )
        initial_job_id = job.id
    return model, initial_job_id


def update_model(
    session: Session, model: MLModel, *, display_name: str | None, description: str | None
) -> MLModel:
    if display_name is not None:
        if not display_name.strip():
            raise ValidationFailedError("display_name must not be empty", code="invalid_name")
        model.display_name = display_name.strip()
    if description is not None:
        model.description = description
    model.updated_at = utcnow()
    session.commit()
    return model


def set_archived(
    ctx: AppContext, session: Session, model: MLModel, archived: bool, *, actor: str
) -> MLModel:
    """Archive a model or bring it back. Asking for the state it is already in changes nothing.

    Everything stays stored. A model with queued or running jobs cannot be archived, so that no
    job finishes, or promotes a version, after the model was put away.
    """
    with ctx.model_lock(model.name):
        session.refresh(model)
        if (model.archived_at is not None) == archived:
            return model
        if archived:
            busy = jobs.find_active(session, model.name, jobs.JOB_TYPES)
            if busy is not None:
                raise ConflictError(
                    f"Job #{busy.id} of this model is still {busy.status}. "
                    "Wait for it or cancel it, then archive the model.",
                    code="model_busy",
                    details={"model": model.name, "job_id": busy.id},
                )
        model.archived_at = utcnow() if archived else None
        if archived:
            from driftwise.services import shadow

            running = shadow.running_test(session, model.name)
            if running is not None:
                shadow.finish(ctx, session, running, "archived", actor=actor)
        events.emit(
            session,
            "model.archived" if archived else "model.restored",
            f"{model.display_name} {'archived' if archived else 'restored'}",
            model_name=model.name,
            actor=actor,
        )
    return model


def promote(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    version: int,
    *,
    actor: str,
    reason: str | None = None,
    event_type: str = "model.promoted",
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Point ``champion`` at ``version``; the serving cache picks it up immediately."""
    from driftwise.core.registry import CHAMPION

    ensure_active(model)
    # The lock spans reading the old champion, moving the alias and recording the event, so racing
    # promotions (also from other API processes and workers) each tell one consistent "v2 -> v3"
    # story.
    with ctx.model_lock(model.name):
        current = get_registry_version(ctx, model.name, version)
        if current.status == "rejected" and event_type == "model.promoted" and not reason:
            reason = "manual override of a rejected candidate"
        previous = ctx.registry.get_alias(model.name, CHAMPION)
        info = ctx.registry.promote(
            model.name, version, actor=actor, reason=reason or "manual promotion"
        )
        ctx.serving.invalidate(model.name)
        if previous is not None and previous.version == version:
            return version_dict(info)
        verb = "rolled back to" if event_type == "model.rolled_back" else "promoted"
        events.emit(
            session,
            event_type,
            f"{model.display_name} {verb} v{version}",
            message=reason or "",
            severity="success" if event_type == "model.promoted" else "warning",
            model_name=model.name,
            payload={
                "version": version,
                "previous_version": previous.version if previous else None,
                "reason": reason,
            },
            actor=actor,
            created_at=created_at,
        )
        from driftwise.services import shadow

        shadow.on_promoted(ctx, session, model.name, version)
    return version_dict(info)


def rollback(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    version: int | None,
    actor: str,
    reason: str | None,
) -> dict[str, Any]:
    """Return production to ``version`` (default: the version holding the ``previous`` alias)."""
    with ctx.model_lock(model.name):
        if version is None:
            previous = ctx.registry.get_alias(model.name, "previous")
            if previous is None:
                raise ConflictError(
                    "There is no previous champion to roll back to", code="no_previous_version"
                )
            version = previous.version
        return promote(
            ctx,
            session,
            model,
            version,
            actor=actor,
            reason=reason or "rollback",
            event_type="model.rolled_back",
        )


def compare(ctx: AppContext, model: MLModel, versions: list[int]) -> list[dict[str, Any]]:
    if not 1 <= len(versions) <= 6:
        raise ValidationFailedError(
            "Pass between 1 and 6 versions to compare", code="invalid_versions"
        )
    return [version_detail(ctx, model, v) for v in versions]
