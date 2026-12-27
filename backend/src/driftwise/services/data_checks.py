"""Data checks before training and on datasets (feature ``data_checks``).

``check_training_data`` runs inside training jobs (``train``, ``retrain_pipeline``, ``tune``): it
checks the rows the training is about to use — the reference file and the labelled production
rows that :func:`~driftwise.core.datasets.build_training_frame` keeps — against the stored profile
of the model's reference dataset. The report goes on the job and on the reference dataset. Under
the model's policy ``block``, a report with problems stops the job with a clear reason.

``check_dataset`` checks one stored dataset against its model's reference, for the dataset page.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd
from sqlalchemy import update
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Dataset, Job, MLModel
from driftwise.errors import ConflictError, DriftwiseError
from driftwise.services import datasets as dataset_service
from driftwise.services import events, features, policies
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

FEATURE = "data_checks"


class DataChecksFailed(DriftwiseError):  # noqa: N818 - reads naturally at raise sites
    """Raised when data checks found problems and the model's policy is ``block``."""

    status_code = 422
    code = "data_checks_failed"


def enabled(ctx: AppContext, session: Session) -> bool:
    return features.is_enabled(session, ctx.settings, FEATURE)


def _reference_profile(
    ctx: AppContext, session: Session, model: MLModel, reference: pd.DataFrame | None = None
) -> tuple[Dataset | None, dict[str, Any] | None]:
    """The model's reference dataset and its stored profile (computed when it is missing)."""
    if model.reference_dataset_id is None:
        return None, None
    dataset = session.get(Dataset, model.reference_dataset_id)
    if dataset is None:
        return None, None
    profile = dataset.profile
    if not profile or not profile.get("features"):
        frame = reference if reference is not None else dataset_service.read_frame(ctx, dataset)
        profile = dataset_service.profile_frame(frame, model_service.schema_of(model))
    return dataset, profile


def check_training_data(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    reference: pd.DataFrame,
    feedback: pd.DataFrame | None,
    *,
    job_id: int | None = None,
    actor: str | None = None,
    event_time: datetime | None = None,
) -> dict[str, Any] | None:
    """Check the rows a training will use; store and return the report.

    Returns ``None`` when the feature is switched off. Raises :class:`DataChecksFailed` (after
    storing the report) when problems were found and the model's policy is ``block``.
    """
    from driftwise.core.data_checks import run_checks, summarize
    from driftwise.core.datasets import feedback_cap

    if not enabled(ctx, session):
        return None
    schema = model_service.schema_of(model)
    policy = policies.get_policy(session, model.name).data_check_policy or "warn"
    production = feedback if feedback is not None else pd.DataFrame()
    if len(production):
        production = production[production[schema.target].notna()]
        keep = feedback_cap(len(reference), available=len(production))
        production = production.iloc[len(production) - keep :] if keep else production.iloc[0:0]
    columns = [c for c in (*schema.feature_names, schema.target) if c in reference.columns]
    parts = [reference[columns]]
    if len(production):
        parts.append(production[[c for c in columns if c in production.columns]])
    frame = pd.concat(parts, ignore_index=True)

    dataset, profile = _reference_profile(ctx, session, model, reference)
    report = summarize(
        run_checks(frame, schema, profile),
        policy=policy,
        source="training",
        checked_at=(event_time or utcnow()).isoformat(),
        job_id=job_id,
        model_name=model.name,
        dataset_id=dataset.id if dataset else None,
        reference_dataset_id=dataset.id if dataset else None,
        n_rows=len(frame),
        n_reference_rows=len(reference),
        n_production_rows=len(production),
    )
    _store(session, report, job_id=job_id, dataset=dataset)
    logger.info("Data checks: %s %s", report["status"], report["summary"])
    for check in report["checks"]:
        for issue in check["issues"]:
            logger.warning("Data check %s: %s", check["key"], issue["message"])
    if report["status"] != "passed":
        failed = report["status"] == "failed"
        events.emit(
            session,
            "data_checks.failed",
            f"Data checks {'stopped' if failed else 'warned about'} a training of "
            f"{model.display_name}",
            message=report["summary"],
            severity="error" if failed else "warning",
            model_name=model.name,
            payload={"job_id": job_id, "status": report["status"], "n_issues": report["n_issues"]},
            actor=actor,
            created_at=event_time,
        )
    if report["status"] == "failed":
        raise DataChecksFailed(
            f"Data checks failed and the policy blocks training: {report['summary']} "
            "See the data checks on this job, or set the model's data check policy to warn.",
            details={"n_issues": report["n_issues"]},
        )
    return report


def _store(
    session: Session, report: dict[str, Any], *, job_id: int | None, dataset: Dataset | None
) -> None:
    if job_id is not None:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(data_checks=report)
            .execution_options(synchronize_session=False)
        )
    if dataset is not None:
        dataset.checks = report
    session.commit()


def check_dataset(ctx: AppContext, session: Session, dataset: Dataset) -> dict[str, Any]:
    """Check a stored dataset against the reference of its model; store and return the report."""
    from driftwise.core.data_checks import run_checks, summarize

    if not dataset.model_name:
        raise ConflictError(
            "This dataset belongs to no model, so there is no reference to check it against",
            code="no_model",
        )
    model = model_service.get_model(session, dataset.model_name)
    reference, profile = _reference_profile(ctx, session, model)
    if reference is None:
        raise ConflictError(
            f"Model '{model.name}' has no reference dataset to check against", code="no_reference"
        )
    frame = dataset_service.read_frame(ctx, dataset)
    schema = model_service.schema_of(model)
    report = summarize(
        run_checks(frame, schema, profile),
        policy=policies.get_policy(session, model.name).data_check_policy or "warn",
        source="dataset",
        checked_at=utcnow().isoformat(),
        job_id=None,
        model_name=model.name,
        dataset_id=dataset.id,
        reference_dataset_id=reference.id,
        n_rows=len(frame),
        n_reference_rows=reference.n_rows,
        n_production_rows=0,
    )
    dataset.checks = report
    session.commit()
    return report
