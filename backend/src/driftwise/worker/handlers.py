"""Job handlers: one function per job type (SPEC §6, §7.6, §8).

A handler receives a :class:`~driftwise.worker.context.JobContext`, does its work through the
service layer and returns the JSON result stored on the job. Raising marks the job failed;
raising :class:`~driftwise.worker.context.JobCancelled` marks it cancelled.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from driftwise.errors import NotFoundError, ValidationFailedError
from driftwise.services import batch, monitoring, simulation, training
from driftwise.services import models as model_service
from driftwise.worker.context import JobContext

Handler = Callable[[JobContext], dict[str, Any]]


def _model(job: JobContext, session: Any) -> Any:
    if not job.model_name:
        raise ValidationFailedError(f"Job type {job.type} needs a model_name")
    return model_service.get_active_model(session, job.model_name)


def handle_train(job: JobContext) -> dict[str, Any]:
    p = job.params
    with job.session() as session:
        model = _model(job, session)
        job.check_cancelled()
        return training.run_training(
            job.app,
            session,
            model,
            algorithm=p.get("algorithm"),
            hyperparams=p.get("hyperparams") or {},
            include_feedback=p.get("include_feedback"),
            auto_promote=p.get("auto_promote"),
            trigger=job.trigger,
            actor=job.created_by,
            seed=int(p.get("seed", 42)),
            progress=job.progress,
        )


def handle_drift_check(job: JobContext) -> dict[str, Any]:
    p = job.params
    with job.session() as session:
        model = _model(job, session)
        outcome = monitoring.run_drift_check(
            job.app,
            session,
            model,
            window_hours=p.get("window_hours"),
            min_samples=p.get("min_samples"),
            job_id=job.job_id,
            actor=job.created_by,
        )
        return outcome.as_result()


def handle_retrain_pipeline(job: JobContext) -> dict[str, Any]:
    """Drift check (or reuse the report that triggered us) → retrain if drifting or forced."""
    p = job.params
    force = bool(p.get("force", False))
    with job.session() as session:
        model = _model(job, session)
        report_id = p.get("drift_report_id")
        if report_id is not None:
            try:
                report = monitoring.get_report(session, int(report_id))
            except NotFoundError:
                report = None
            drift_result: dict[str, Any] = (
                monitoring.DriftCheckOutcome(report, report.n_current).as_result()
                if report is not None
                else {"report_id": None, "skipped": True, "reason": "report_missing"}
            )
            job.logger.info("Using drift report %s that triggered this retrain", report_id)
        else:
            outcome = monitoring.run_drift_check(
                job.app,
                session,
                model,
                window_hours=p.get("window_hours"),
                min_samples=p.get("min_samples"),
                job_id=job.job_id,
                actor=job.created_by,
                allow_auto_retrain=False,
            )
            drift_result = outcome.as_result()
        job.progress(0.2)
        drifting = bool(drift_result.get("dataset_drift"))
        if not (drifting or force):
            job.logger.info("No drift detected and force is off: nothing to retrain")
            return {**drift_result, "retrained": False}
        job.logger.info("Retraining %s (%s)", model.name, "drift" if drifting else "forced")
        train_result = training.run_training(
            job.app,
            session,
            model,
            algorithm=p.get("algorithm"),
            hyperparams=p.get("hyperparams") or {},
            include_feedback=p.get("include_feedback"),
            auto_promote=p.get("auto_promote"),
            trigger=job.trigger,
            actor=job.created_by,
            progress=lambda v: job.progress(0.2 + 0.8 * v),
        )
        return {**drift_result, **train_result, "retrained": True}


def handle_simulate_traffic(job: JobContext) -> dict[str, Any]:
    p = job.params
    with job.session() as session:
        model = _model(job, session)
        return simulation.simulate(
            job.app,
            session,
            model,
            n=int(p.get("n", 200)),
            drift=float(p.get("drift", 0.0)),
            drift_features=p.get("drift_features") or None,
            label_fraction=float(p.get("label_fraction", 0.5)),
            noise=float(p.get("noise", 0.05)),
            seed=p.get("seed"),
            progress=job.progress,
        )


def handle_seed_demo(job: JobContext) -> dict[str, Any]:
    from driftwise.services import seed

    return seed.seed_demo(job.app, progress=job.progress, log=job.logger.info)


def handle_batch_predict(job: JobContext) -> dict[str, Any]:
    with job.session() as session:
        model = _model(job, session)
    return batch.run(job.app, model, job.params, progress=job.progress, log=job.logger.info)


HANDLERS: dict[str, Handler] = {
    "train": handle_train,
    "drift_check": handle_drift_check,
    "retrain_pipeline": handle_retrain_pipeline,
    "simulate_traffic": handle_simulate_traffic,
    "seed_demo": handle_seed_demo,
    "batch_predict": handle_batch_predict,
}
