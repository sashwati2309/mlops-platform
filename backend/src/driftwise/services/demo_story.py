"""The demo story: simulated drift that a viewer can follow from detection to recovery (X-05).

One click (``POST /models/{name}/demo-story``) queues a ``demo_story`` job. The job

1. sends made-up drifted traffic through the normal serving path and labels part of it,
2. runs a drift check over exactly that traffic, and
3. leaves the rest to the normal loop: the model's policy queues the retrain, and the promotion gate
   decides. When the policy would not retrain (auto-retrain off, or a drift retrain ran recently),
   the story queues the retrain itself, unless the caller asked it not to.

The job does not wait for the retrain: a single worker runs one job at a time, and waiting would
block it. :func:`view` puts the story job and the retrain job it started together as four steps,
which is what the console and ``scripts/demo-story.sh`` show.

Everything it creates is marked as simulated: the predictions have the source ``simulator``, the
drift report and its events say so, and the story writes an event ``demo.started``. The retrain and
the version it trains are real, because that is what is being demonstrated.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Job, MLModel
from driftwise.errors import (
    ConflictError,
    NotFoundError,
    RateLimitedError,
    ValidationFailedError,
)
from driftwise.services import events, jobs, monitoring, policies, simulation
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

JOB_TYPE = "demo_story"
#: Defaults chosen so that a model trained on its reference data clearly drifts and a retrain on
#: the labelled answers clearly wins, on every built-in dataset.
DEFAULT_N = 600
DEFAULT_DRIFT = 0.7
LABEL_FRACTION = 0.6
MAX_N = 5_000

STEP_LABELS = {
    "traffic": "Send simulated drifted traffic",
    "check": "Run a drift check",
    "retrain": "Retrain on the labelled answers",
    "gate": "Approval gate",
}


# ------------------------------------------------------------------------------------- start
def start(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    n: int = DEFAULT_N,
    drift: float = DEFAULT_DRIFT,
    drift_features: Sequence[str] | None = None,
    retrain: bool = True,
    seed: int | None = None,
    actor: str,
    trigger: str = "manual",
) -> Job:
    """Queue a demo story for ``model`` after the checks; returns the job.

    ``409 demo_story_running`` while one runs for this model, ``429 demo_story_cooldown`` (with
    ``Retry-After``) within ``DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS`` of the previous one, and
    ``409 no_champion`` when there is nothing to serve the traffic.
    """
    model_service.ensure_active(model)
    if not 1 <= n <= MAX_N:
        raise ValidationFailedError(f"n must be between 1 and {MAX_N}", code="invalid_params")
    if not 0.1 <= drift <= 1.0:
        raise ValidationFailedError("drift must be between 0.1 and 1", code="invalid_params")
    names = model_service.schema_of(model).feature_names
    chosen = list(dict.fromkeys(drift_features or []))
    unknown = sorted(set(chosen) - set(names))
    if unknown:
        raise ValidationFailedError(
            "Unknown drift features", code="invalid_params", details={"unknown": unknown}
        )

    active = jobs.find_active(session, model.name, (JOB_TYPE,))
    if active is not None:
        raise ConflictError(
            f"A demo story for {model.display_name} is already running (job {active.id})",
            code="demo_story_running",
            details={"job_id": active.id},
        )
    wait = cooldown_left(ctx, session, model.name)
    if wait:
        raise RateLimitedError(
            f"A demo story ran for {model.display_name} a moment ago; try again in {wait} s",
            retry_after=wait,
            code="demo_story_cooldown",
        )
    ctx.serving.get(model.name)  # 409 no_champion: nothing would answer the traffic

    params: dict[str, Any] = {
        "n": n,
        "drift": drift,
        "drift_features": chosen,
        "retrain": retrain,
        "simulated": True,
    }
    if seed is not None:
        params["seed"] = seed
    job = jobs.enqueue(
        session,
        JOB_TYPE,
        model_name=model.name,
        params=params,
        trigger=trigger,
        created_by=actor,
        commit=False,
    )
    events.emit(
        session,
        "demo.started",
        f"Simulated drift started for {model.display_name}",
        message=f"{n} made-up requests with drift {drift:.0%}"
        + (f" on {', '.join(chosen)}" if chosen else " on every input")
        + ". Nothing here comes from real users.",
        severity="info",
        model_name=model.name,
        payload={"job_id": job.id, "simulated": True, "n": n, "drift": drift},
        actor=actor,
        commit=False,
    )
    session.commit()
    return job


def cooldown_left(ctx: AppContext, session: Session, model_name: str) -> int:
    """Seconds until the next story may start for ``model_name`` (0 = now)."""
    cooldown = ctx.settings.demo_story_cooldown_seconds
    if cooldown <= 0:
        return 0
    last = session.scalar(
        select(Job.created_at)
        .where(Job.model_name == model_name, Job.type == JOB_TYPE)
        .order_by(Job.id.desc())
        .limit(1)
    )
    if last is None:
        return 0
    left = (last + timedelta(seconds=cooldown) - utcnow()).total_seconds()
    return max(0, math.ceil(left))


# ------------------------------------------------------------------------------------ the job
def run(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    params: dict[str, Any],
    *,
    job_id: int,
    actor: str,
    progress: Callable[[float], None],
    log: Callable[..., None] = logger.info,
) -> dict[str, Any]:
    """Body of the ``demo_story`` job. Returns the job result."""
    policy = policies.get_policy(session, model.name)
    n = int(params.get("n", DEFAULT_N))
    if n < policy.min_samples:
        log(
            "The policy needs %d predictions for a drift check; sending %d instead of %d",
            policy.min_samples,
            policy.min_samples,
            n,
        )
        n = policy.min_samples
    drift = float(params.get("drift", DEFAULT_DRIFT))
    features = list(params.get("drift_features") or [])
    seed = params.get("seed")

    # 1. traffic. The check compares exactly this traffic, so older calm traffic cannot hide it.
    started = utcnow().replace(microsecond=0)
    log(
        "Step 1 of 4: sending %d simulated requests to %s (drift %.0f%% on %s, %.0f%% labelled)",
        n,
        model.name,
        drift * 100,
        ", ".join(features) or "every input",
        LABEL_FRACTION * 100,
    )
    traffic = simulation.simulate(
        ctx,
        session,
        model,
        n=n,
        drift=drift,
        drift_features=features or None,
        label_fraction=LABEL_FRACTION,
        seed=seed,
        created_at=started,
        progress=lambda v: progress(0.7 * v),
    )
    progress(0.7)

    # 2. drift check over the simulated window; the policy may queue the retrain.
    log("Step 2 of 4: checking the simulated traffic for drift")
    outcome = monitoring.run_drift_check(
        ctx,
        session,
        model,
        window_start=started - timedelta(seconds=1),
        min_samples=min(policy.min_samples, n),
        job_id=job_id,
        actor=actor,
        simulated=True,
    )
    check = outcome.as_result()
    progress(0.9)

    # 3. retrain: the normal path first, the story's own only when the normal path declined.
    retrain_job_id: int | None = outcome.retrain_job_id
    retrain_reason = "policy" if retrain_job_id else None
    if outcome.report is None:
        retrain_reason = "no_check"
        log("Too few predictions for a drift check; the story ends here")
    elif not outcome.report.dataset_drift:
        retrain_reason = "no_drift"
        log("No drift found: try a stronger drift or other inputs")
    elif retrain_job_id is None:
        active = jobs.find_active(session, model.name, ("retrain_pipeline",))
        if active is not None:
            retrain_job_id, retrain_reason = active.id, "already_running"
            log("A retrain is already queued or running (job %d); following it", active.id)
        elif bool(params.get("retrain", True)):
            retrain_job_id, retrain_reason = (
                _queue_retrain(session, model, outcome.report.id, job_id, actor),
                "story" if policy.auto_retrain else "story_policy_off",
            )
            log(
                "The policy did not queue a retrain (%s); the demo story queued job %d",
                "auto-retrain is on, but a drift retrain ran recently"
                if policy.auto_retrain
                else "auto-retrain is off",
                retrain_job_id,
            )
        else:
            retrain_reason = "declined"
            log("The policy did not queue a retrain, and the story was asked not to")
    else:
        log("Step 3 of 4: the policy queued retrain job %d", retrain_job_id)
    progress(1.0)
    return {
        "simulated": True,
        "n": traffic["n"],
        "labeled": traffic["labeled"],
        "drift": drift,
        "drift_features": features,
        "window_start": started.isoformat(),
        "report_id": check.get("report_id"),
        "dataset_drift": check.get("dataset_drift"),
        "drift_share": check.get("drift_share"),
        "n_drifted": check.get("n_drifted"),
        "n_features": check.get("n_features"),
        "retrain_job_id": retrain_job_id,
        "retrain_reason": retrain_reason,
    }


def _queue_retrain(
    session: Session, model: MLModel, report_id: int, story_job_id: int, actor: str
) -> int:
    job = jobs.enqueue(
        session,
        "retrain_pipeline",
        model_name=model.name,
        params={"drift_report_id": report_id, "demo_story_job_id": story_job_id},
        trigger="manual",
        created_by=actor,
        commit=False,
    )
    events.emit(
        session,
        "retrain.triggered",
        f"Retraining triggered for {model.display_name} (simulated drift)",
        message="Queued by a demo story",
        severity="info",
        model_name=model.name,
        payload={"job_id": job.id, "report_id": report_id, "simulated": True},
        actor=actor,
        commit=False,
    )
    session.commit()
    return job.id


# --------------------------------------------------------------------------------- the view
def latest(session: Session, model_name: str) -> Job:
    job = session.scalar(
        select(Job)
        .where(Job.model_name == model_name, Job.type == JOB_TYPE)
        .order_by(Job.id.desc())
        .limit(1)
    )
    if job is None:
        raise NotFoundError(f"No demo story has run for {model_name}", code="no_demo_story")
    return job


def view(ctx: AppContext, session: Session, story: Job) -> dict[str, Any]:
    """The story job and the retrain it led to, as four steps."""
    result = story.result or {}
    retrain = None
    if (retrain_id := result.get("retrain_job_id")) is not None:
        retrain = session.get(Job, int(retrain_id))
    steps = _steps(story, result, retrain)
    gate = (retrain.result or {}) if retrain is not None and retrain.status == "succeeded" else {}
    finished = all(s["state"] in ("done", "skipped", "failed") for s in steps)
    failed = any(s["state"] == "failed" for s in steps)
    return {
        "job_id": story.id,
        "model_name": story.model_name,
        "simulated": True,
        "status": _status(story, failed=failed, finished=finished),
        "created_at": story.created_at,
        "created_by": story.created_by,
        "params": {k: story.params.get(k) for k in ("n", "drift", "drift_features", "retrain")},
        "steps": steps,
        "report_id": result.get("report_id"),
        "retrain_job_id": retrain.id if retrain is not None else None,
        "new_version": gate.get("version"),
        "promoted": gate.get("promoted") if gate else None,
        "cooldown_s": cooldown_left(ctx, session, story.model_name or ""),
    }


def _status(story: Job, *, failed: bool, finished: bool) -> str:
    if failed:
        return "failed"
    if story.status == "cancelled":
        return "cancelled"
    return "finished" if finished else "running"


def _step(
    key: str, state: str, detail: str | None = None, job_id: int | None = None
) -> dict[str, Any]:
    return {
        "key": key,
        "label": STEP_LABELS[key],
        "state": state,
        "detail": detail,
        "job_id": job_id,
    }


def _steps(story: Job, result: dict[str, Any], retrain: Job | None) -> list[dict[str, Any]]:
    """Each step is ``waiting``, ``running``, ``done``, ``skipped`` or ``failed``."""
    status, progress = story.status, story.progress or 0.0
    if status in ("queued", "running"):
        checking = status == "running" and progress >= 0.7
        sending = "done" if checking else ("running" if status == "running" else "waiting")
        return [
            _step("traffic", sending, None, story.id),
            _step("check", "running" if checking else "waiting", None, story.id),
            _step("retrain", "waiting"),
            _step("gate", "waiting"),
        ]
    if status != "succeeded":
        stopped = "failed" if status == "failed" else "skipped"
        sent = progress >= 0.7
        return [
            _step("traffic", "done" if sent else stopped, None if sent else story.error, story.id),
            _step("check", stopped if sent else "skipped", story.error if sent else None, story.id),
            _step("retrain", "skipped"),
            _step("gate", "skipped"),
        ]

    traffic = _step(
        "traffic",
        "done",
        f"{result.get('n', 0)} requests, {result.get('labeled', 0)} with the right answer",
        story.id,
    )
    if result.get("report_id") is None:
        return [
            traffic,
            _step("check", "skipped", "Too few predictions for a check", story.id),
            _step("retrain", "skipped"),
            _step("gate", "skipped"),
        ]
    share = result.get("drift_share") or 0.0
    drifting = bool(result.get("dataset_drift"))
    check = _step(
        "check",
        "done",
        (
            f"Drift found: {result.get('n_drifted')} of {result.get('n_features')} inputs "
            f"({share:.0%})"
            if drifting
            else f"No drift found ({share:.0%} of inputs moved)"
        ),
        story.id,
    )
    reason = result.get("retrain_reason")
    if retrain is None:
        why = {
            "no_drift": "Nothing to retrain",
            "declined": "The policy did not retrain, and the story was asked not to",
        }.get(str(reason), "No retrain")
        return [traffic, check, _step("retrain", "skipped", why), _step("gate", "skipped")]

    who = {
        "policy": "Queued by the model's policy",
        "already_running": "A retrain was already running",
        "story": "Queued by the demo story: a drift retrain ran recently",
        "story_policy_off": "Queued by the demo story: auto-retrain is off for this model",
    }.get(str(reason), "Queued")
    if retrain.status in ("queued", "running"):
        state = "running" if retrain.status == "running" else "waiting"
        return [
            traffic,
            check,
            _step("retrain", state, who, retrain.id),
            _step("gate", "waiting"),
        ]
    if retrain.status != "succeeded":
        return [
            traffic,
            check,
            _step(
                "retrain",
                "failed" if retrain.status == "failed" else "skipped",
                retrain.error or f"The retrain was {retrain.status}",
                retrain.id,
            ),
            _step("gate", "skipped"),
        ]
    out = retrain.result or {}
    if not out.get("retrained", True):
        return [
            traffic,
            check,
            _step("retrain", "skipped", "The retrain found nothing to do", retrain.id),
            _step("gate", "skipped"),
        ]
    version = out.get("version")
    decision = out.get("decision") or {}
    if out.get("promoted"):
        gate = f"v{version} passed and now serves the traffic"
    elif decision.get("promote"):
        gate = f"v{version} passed and waits for a person to promote it"
    else:
        gate = f"v{version} was held back: {decision.get('message') or 'it did not win'}"
    return [
        traffic,
        check,
        _step("retrain", "done", f"{who}; trained v{version}", retrain.id),
        _step("gate", "done", gate, retrain.id),
    ]
