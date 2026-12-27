"""Demo seed: two weeks of realistic history for two models (P2-17).

``seed_demo`` replays a timeline instead of inserting canned rows: it trains real versions, serves
real predictions with the champion of the moment, labels a share of them with their true class,
runs the real drift engine once a day and reacts to drift exactly like the worker would —
just with backdated timestamps. The result is a console that tells a coherent story:

* **Iris classifier** — v1 random forest promoted, v2 (an under-regularised logistic regression)
  rejected by the gate, then three days ago the petal measurements start drifting; the daily
  check flags it, a drift-triggered retrain learns from labelled production data and is promoted.
* **Breast cancer screening** — logistic regression champion beaten by a random forest, a gradient
  boosting candidate rejected, mild recent drift that shows as a *warning*.

Idempotent: models that already exist are skipped, users are only created when missing.
"""

from __future__ import annotations

import bisect
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import func, select, update

from driftwise.db.base import utcnow
from driftwise.db.models import Dataset, Event, Job, MLModel, ModelCardText, Policy, User
from driftwise.services import accuracy, events, monitoring, policies, training, users
from driftwise.services import datasets as dataset_service
from driftwise.services import models as model_service
from driftwise.services import predictions as prediction_service

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

DEMO_ACTOR = "seed"
HISTORY_DAYS = 14
#: Offsets inside a seeded training job: ``model.trained`` and then the gate's decision.
TRAINED_AFTER_S = 30
DECIDED_AFTER_S = 40
#: The labelled sample dataset is "uploaded" this many minutes before seeding time.
SAMPLE_UPLOAD_MINUTES = 2


@dataclass(frozen=True)
class Training:
    day: int  # days before today (14 = two weeks ago)
    hour: int
    algorithm: str
    hyperparams: dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class DemoModel:
    name: str
    display_name: str
    description: str
    dataset: str
    trainings: tuple[Training, ...]
    daily_traffic: int
    drift_from_day: int | None = None  # drift starts this many days ago
    drift_features: tuple[str, ...] = ()
    drift_start: float = 0.0
    drift_end: float = 0.0
    label_fraction: float = 0.4
    policy: dict[str, Any] = field(default_factory=dict)
    card: dict[str, str] = field(default_factory=dict)


DEMO_POLICY = {
    # Demo windows are one day of traffic; slightly stricter statistics keep small-sample noise
    # from raising false alarms while the real drift episodes are far above these thresholds.
    "psi_threshold": 0.25,
    "ks_pvalue_threshold": 0.01,
    "window_hours": 24,
}

DEMO_MODELS: tuple[DemoModel, ...] = (
    DemoModel(
        name="iris-classifier",
        display_name="Iris classifier",
        description="Classifies iris flowers into three species from sepal and petal "
        "measurements. The demo's drift story: petal measurements shift three days ago.",
        dataset="iris",
        trainings=(
            Training(14, 9, "random_forest", note="initial model"),
            Training(11, 15, "logistic_regression", {"C": 0.02}, "heavily regularised challenger"),
        ),
        daily_traffic=320,
        drift_from_day=3,
        drift_features=("petal_length", "petal_width"),
        drift_start=0.6,
        drift_end=0.7,
        policy={**DEMO_POLICY, "drift_check_interval_minutes": 60, "min_samples": 100},
        card={
            "purpose": "Shows the closed loop on a small, well-known dataset.",
            "intended_use": "Demo and training only. Not for real plant identification.",
            "limitations": "Learned from 150 flowers of three species. A flower of any other "
            "species still gets one of the three names.",
        },
    ),
    DemoModel(
        name="breast-cancer-screening",
        display_name="Breast cancer screening",
        description="Flags malignant tumours from 30 cell-nucleus measurements (Wisconsin "
        "diagnostic dataset). Upgraded from a quick boosting baseline to logistic regression.",
        dataset="breast_cancer",
        trainings=(
            Training(
                13, 10, "gradient_boosting", {"n_estimators": 15, "max_depth": 1}, "quick baseline"
            ),
            Training(9, 14, "logistic_regression", note="linear model"),
            Training(
                5,
                11,
                "random_forest",
                {"n_estimators": 50, "max_depth": 3},
                "shallow forest experiment",
            ),
        ),
        daily_traffic=420,
        drift_from_day=2,
        drift_features=("mean_radius", "mean_perimeter", "mean_area", "mean_concavity"),
        drift_start=0.12,
        drift_end=0.2,
        policy={**DEMO_POLICY, "drift_check_interval_minutes": 120, "min_samples": 100},
        card={
            "purpose": "Shows a two-class model on measurements of breast tissue samples.",
            "intended_use": "Demo and training only. Not a medical device: never use it for a "
            "diagnosis or a treatment decision.",
            "limitations": "Learned from 569 samples collected in one US hospital in the early "
            "1990s. Not tested on data from anywhere else.",
        },
    ),
)


def _midnight(ts: datetime) -> datetime:
    return ts.replace(hour=0, minute=0, second=0, microsecond=0)


def _record_job(
    session: Session,
    *,
    type: str,
    model_name: str | None,
    trigger: str,
    started: datetime,
    duration_s: float,
    params: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    logs: str = "",
    status: str = "succeeded",
) -> Job:
    """A finished, backdated job row so the Jobs page has history."""
    job = Job(
        type=type,
        model_name=model_name,
        status=status,
        trigger=trigger,
        params=params or {},
        result=result,
        logs=logs,
        progress=1.0 if status == "succeeded" else 0.0,
        created_by=DEMO_ACTOR,  # one actor for everything the seed writes
        created_at=started - timedelta(seconds=2),
        started_at=started,
        finished_at=started + timedelta(seconds=duration_s),
        worker_id="demo-worker",
    )
    session.add(job)
    session.flush()
    return job


def _backdate_promotion(ctx: AppContext, name: str, version: int, ts: datetime) -> None:
    """Rewrite the registry's promotion timestamp tag to the simulated time."""
    from driftwise.core.registry import TAG_PROMOTED_AT

    try:
        client = _mlflow_client(ctx)
        client.set_model_version_tag(name, str(version), TAG_PROMOTED_AT, ts.isoformat())
    except Exception:  # pragma: no cover - cosmetic only
        logger.debug("Could not backdate promotion tag", exc_info=True)


def _mlflow_client(ctx: AppContext) -> Any:
    client = getattr(ctx.registry, "client", None)
    if client is not None:
        return client
    from mlflow.tracking import MlflowClient

    return MlflowClient(ctx.settings.mlflow_tracking_uri, ctx.settings.registry_uri)


def _train(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    when: datetime,
    algorithm: str,
    hyperparams: dict[str, Any],
    trigger: str,
    params: dict[str, Any] | None = None,
    job_type: str = "train",
    extra_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    # A plausible job timeline: started at `when`, trained 30 s later, gate decision at 40 s.
    trained_at = when + timedelta(seconds=TRAINED_AFTER_S)
    decided_at = when + timedelta(seconds=DECIDED_AFTER_S)
    data = training.load_training_data(ctx, session, model, actor=DEMO_ACTOR, event_time=when)
    result = training.run_training(
        ctx,
        session,
        model,
        algorithm=algorithm,
        hyperparams=hyperparams,
        trigger=trigger,
        actor=DEMO_ACTOR,
        event_time=trained_at,
        decision_time=decided_at,
        data=data,
    )
    if result["promoted"]:
        _backdate_promotion(ctx, model.name, result["version"], decided_at)
    duration = DECIDED_AFTER_S + max(time.perf_counter() - started, 1.0)
    decision = result["decision"]
    logs = (
        f"Training {model.name} with {algorithm}\n"
        f"n_train={result['n_train']} n_test={result['n_test']} "
        f"production_rows={result['n_production_rows']}\n"
        + "\n".join(f"{k}={v:.4f}" for k, v in sorted(result["metrics"].items()))
        + f"\nRegistered v{result['version']} as challenger\n"
        f"Promotion decision: {decision['reason']} — {decision['message']}\n"
    )
    job = _record_job(
        session,
        type=job_type,
        model_name=model.name,
        trigger=trigger,
        started=when,
        duration_s=duration,
        params=params or {"algorithm": algorithm, "hyperparams": hyperparams},
        result={**(extra_result or {}), **result},
        logs=logs,
    )
    if data.data_checks is not None:
        job.data_checks = {**data.data_checks, "job_id": job.id}
        reference = session.get(Dataset, model.reference_dataset_id)
        if reference is not None:
            reference.checks = job.data_checks
    session.commit()
    return result


def _serve(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    schema: Any,
    frame: Any,
    stamps: list[datetime],
    *,
    label_fraction: float,
    rng: np.random.Generator,
    label_cutoff: datetime,
) -> tuple[int, int]:
    """Serve ``frame`` (features + true target) with the current champion at ``stamps``."""
    from driftwise.core.simulate import label_with_noise

    if len(frame) == 0:
        return 0, 0
    records = [
        {str(k): v for k, v in r.items()} for r in frame[schema.feature_names].to_dict("records")
    ]
    outcome = ctx.serving.predict(
        session, model, records, source="simulator", created_at=stamps[0], commit=False
    )
    # Batch inference amortises latency to ~0.05 ms per row; record what a single request costs
    # (measured once on this champion) with realistic jitter instead.
    loaded = ctx.serving.get(model.name)
    started = time.perf_counter()
    ctx.serving.infer(loaded, schema, frame[schema.feature_names].iloc[:1].astype("float64"))
    single_ms = (time.perf_counter() - started) * 1000
    jitter = rng.lognormal(0.0, 0.35, size=len(frame))
    for row, stamp, factor in zip(outcome.rows, stamps, jitter, strict=True):
        row.created_at = stamp
        row.latency_ms = round(single_ms * float(factor), 4)
    mask = rng.random(len(frame)) < label_fraction
    labeled = 0
    if mask.any():
        # Ground truth = the true class of the sampled reference row, with 3% label noise.
        truth = label_with_noise(
            frame.loc[mask], None, schema, noise=0.03, seed=int(rng.integers(0, 2**31 - 1))
        )
        picked = [row for row, keep in zip(outcome.rows, mask, strict=True) if keep]
        for row, label in zip(picked, truth, strict=True):
            row.label = label
            delay = timedelta(minutes=float(rng.uniform(5, 240)))
            # Ground truth arrives later, but never after "now" (or the sample upload below).
            row.label_at = max(row.created_at, min(row.created_at + delay, label_cutoff))
        labeled = len(picked)
    session.commit()
    return len(frame), labeled


def _day_traffic(
    spec: DemoModel, day_start: datetime, now: datetime, rng: np.random.Generator
) -> list[datetime]:
    """Sorted request timestamps for one day with a diurnal pattern (full hours before ``now``)."""
    hours = [h for h in range(24) if day_start + timedelta(hours=h + 1) <= now]
    if not hours:
        return []
    weights = np.array([0.55 + 0.45 * math.sin((h - 6) / 24 * 2 * math.pi) for h in hours])
    expected = spec.daily_traffic / 24 / 0.55 * weights.sum()
    n = int(rng.poisson(expected))
    picked = rng.choice(hours, size=n, p=weights / weights.sum())
    seconds = np.sort(picked * 3600 + rng.uniform(0, 3600, size=n))
    return [day_start + timedelta(seconds=float(x)) for x in seconds]


def _drift_strength(spec: DemoModel, day: int, hour: int) -> float:
    if spec.drift_from_day is None or day > spec.drift_from_day:
        return 0.0
    span = max(spec.drift_from_day, 1)
    progress = ((spec.drift_from_day - day) * 24 + hour) / (span * 24 + 24)
    return round(spec.drift_start + (spec.drift_end - spec.drift_start) * min(progress, 1.0), 3)


def _seed_model(
    ctx: AppContext, spec: DemoModel, *, now: datetime, log: Callable[[str], None], seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    today = _midnight(now)
    created_at = today - timedelta(days=HISTORY_DAYS, hours=-8)
    stats: dict[str, Any] = {
        "model": spec.name,
        "versions": 0,
        "predictions": 0,
        "labeled": 0,
        "reports": 0,
    }

    with ctx.db.session() as session:
        model, _ = model_service.create_model(
            ctx,
            session,
            name=spec.name,
            display_name=spec.display_name,
            description=spec.description,
            dataset=spec.dataset,
            train_now=False,
            actor=DEMO_ACTOR,
            trigger="seed",
        )
        model.created_at = model.updated_at = created_at
        for dataset in session.scalars(select(Dataset).where(Dataset.model_name == spec.name)):
            dataset.created_at = created_at
        for event in session.scalars(select(Event).where(Event.model_name == spec.name)):
            event.created_at = created_at
        session.add(
            ModelCardText(
                model_name=spec.name, **spec.card, updated_at=created_at, updated_by=DEMO_ACTOR
            )
        )
        policies.update_policy(session, spec.name, spec.policy, actor=DEMO_ACTOR)
        for row in session.scalars(
            select(Event).where(Event.model_name == spec.name, Event.type == "policy.updated")
        ):
            row.created_at = created_at + timedelta(minutes=5)
        policy = session.scalar(select(Policy).where(Policy.model_name == spec.name))
        if policy is not None:
            policy.updated_at = created_at + timedelta(minutes=5)
            # Paused while the back-dated history is written (resumed by seed_demo): with no
            # check jobs yet, the worker's scheduler would queue real, empty checks.
            policy.enabled = False
            policy.accuracy_enabled = False
        session.commit()

        reference = dataset_service.load_reference(ctx, session, model)
        pending = sorted(spec.trainings, key=lambda t: (-t.day, t.hour))
        drift_retrained = False
        has_champion = False

        from driftwise.core.simulate import generate_traffic

        schema = model_service.schema_of(model)
        for day in range(HISTORY_DAYS, -1, -1):
            day_start = today - timedelta(days=day)
            stamps = _day_traffic(spec, day_start, now, rng)
            drift = _drift_strength(spec, day, 12)
            frame = generate_traffic(
                reference,
                schema,
                len(stamps),
                drift=drift,
                drift_features=list(spec.drift_features) if drift > 0 else None,
                seed=int(rng.integers(0, 2**31 - 1)),
                include_target=True,
            ).reset_index(drop=True)
            cursor = 0
            day_count = 0
            boundaries = [t for t in pending if t.day == day]
            for t in [*boundaries, None]:
                cut = len(stamps)
                if t is not None:
                    when = day_start + timedelta(hours=t.hour)
                    cut = bisect.bisect_left(stamps, when)
                if has_champion and cut > cursor:
                    served, labeled = _serve(
                        ctx,
                        session,
                        model,
                        schema,
                        frame.iloc[cursor:cut],
                        stamps[cursor:cut],
                        label_fraction=spec.label_fraction,
                        rng=rng,
                        label_cutoff=now - timedelta(minutes=SAMPLE_UPLOAD_MINUTES + 1),
                    )
                    day_count += served
                    stats["predictions"] += served
                    stats["labeled"] += labeled
                cursor = max(cursor, cut)
                if t is None:
                    break
                pending.remove(t)
                if day_start + timedelta(hours=t.hour) > now:
                    continue
                result = _train(
                    ctx,
                    session,
                    model,
                    when=day_start + timedelta(hours=t.hour),
                    algorithm=t.algorithm,
                    hyperparams=t.hyperparams,
                    trigger="seed",
                )
                stats["versions"] += 1
                has_champion = has_champion or bool(result["promoted"])
                log(
                    f"{spec.name}: v{result['version']} {t.algorithm} → "
                    f"{result['decision']['reason']}"
                )

            # End-of-day scheduled drift check over that day's traffic.
            check_at = min(day_start + timedelta(hours=23, minutes=30), now - timedelta(minutes=5))
            if day_count < 2 or check_at <= day_start:
                continue
            _accuracy_check(ctx, session, model, at=check_at)
            outcome = monitoring.run_drift_check(
                ctx,
                session,
                model,
                window_start=day_start,
                now=check_at,
                actor=DEMO_ACTOR,
                allow_auto_retrain=False,
            )
            if outcome.report is None:
                continue
            report = outcome.report
            job = _record_job(
                session,
                type="drift_check",
                model_name=spec.name,
                trigger="schedule",
                started=check_at,
                duration_s=1.4,
                result=outcome.as_result(),
                logs=f"Compared {report.n_reference} reference rows with "
                f"{report.n_current} production rows: drift_share="
                f"{report.drift_share:.2f}\n",
            )
            report.job_id = job.id
            session.commit()
            stats["reports"] += 1
            if report.dataset_drift and not drift_retrained:
                drift_retrained = True
                retrain_at = check_at + timedelta(minutes=2)
                events.emit(
                    session,
                    "retrain.triggered",
                    f"Retraining triggered for {spec.display_name}",
                    message=f"Drift share {report.drift_share:.0%} crossed the policy threshold",
                    model_name=spec.name,
                    payload={"report_id": report.id},
                    actor=DEMO_ACTOR,
                    created_at=retrain_at,
                )
                result = _train(
                    ctx,
                    session,
                    model,
                    when=retrain_at,
                    algorithm="random_forest",
                    hyperparams={},
                    trigger="drift",
                    job_type="retrain_pipeline",
                    params={"drift_report_id": report.id},
                    extra_result={**outcome.as_result(), "retrained": True},
                )
                stats["versions"] += 1
                log(
                    f"{spec.name}: drift on day -{day} → retrained v{result['version']} → "
                    f"{result['decision']['reason']}"
                )
        if _final_scheduled_check(ctx, session, model, spec, now=now):
            stats["reports"] += 1
    return stats


def _accuracy_check(ctx: AppContext, session: Session, model: MLModel, *, at: datetime) -> None:
    """A scheduled live accuracy check at ``at``, with its job (events are history, not alerts)."""
    outcome = accuracy.run_check(ctx, session, model, now=at, actor=DEMO_ACTOR, allow_retrain=False)
    check = outcome.check
    job = _record_job(
        session,
        type="accuracy_check",
        model_name=model.name,
        trigger="schedule",
        started=at,
        duration_s=0.3,
        result=outcome.as_result(),
        logs=f"Live accuracy of v{check.model_version}: {check.status} "
        f"({check.n_labeled} labelled predictions)\n",
    )
    check.job_id = job.id
    session.commit()


def _final_scheduled_check(
    ctx: AppContext, session: Session, model: MLModel, spec: DemoModel, *, now: datetime
) -> bool:
    """End the history with a scheduled drift check at seeding time (review R-16).

    The scheduler queues a check when the latest ``drift_check`` job is older than the policy's
    interval. Without this, a seed run early in the day (too little traffic for that day's
    check) left yesterday's check as the latest, so the first tick after start-up ran a check
    at once, found the drift and retrained within seconds — spending the auto-retrain cooldown
    the tutorial's "Run drift check" step relies on. Now the first scheduled check waits one full
    interval, while a manual check still queues a retrain (the last drift retrain is days old).
    Returns whether a drift report was stored.
    """
    check_at = now - timedelta(minutes=1)
    latest = session.scalar(
        select(func.max(Job.created_at)).where(
            Job.model_name == spec.name, Job.type == "drift_check"
        )
    )
    if latest is not None and latest >= check_at - timedelta(minutes=10):
        return False  # today's end-of-day check is already recent
    _accuracy_check(ctx, session, model, at=check_at)
    outcome = monitoring.run_drift_check(
        ctx, session, model, now=check_at, actor=DEMO_ACTOR, allow_auto_retrain=False
    )
    report = outcome.report
    job = _record_job(
        session,
        type="drift_check",
        model_name=spec.name,
        trigger="schedule",
        started=check_at,
        duration_s=1.4,
        result=outcome.as_result(),
        logs=(
            f"Compared {report.n_reference} reference rows with {report.n_current} production "
            f"rows: drift_share={report.drift_share:.2f}\n"
            if report is not None
            else f"Skipped: {outcome.n_current} predictions in the window\n"
        ),
    )
    if report is not None:
        report.job_id = job.id
    session.commit()
    return report is not None


def _ensure_demo_users(ctx: AppContext) -> list[str]:
    created = []
    with ctx.db.session() as session:
        users.ensure_bootstrap_admin(session, ctx.settings)
        for role, name in (("editor", "Erin Editor"), ("viewer", "Victor Viewer")):
            email = f"{role}@driftwise.dev"
            if users.get_user_by_email(session, email) is None:
                users.create_user(
                    session,
                    email=email,
                    name=name,
                    password=ctx.settings.bootstrap_password,
                    role=role,
                    actor=DEMO_ACTOR,
                    enforce_policy=False,
                )
                created.append(email)
    return created


def _sample_upload(ctx: AppContext, model_name: str, *, now: datetime) -> None:
    """A labelled production sample as an uploaded dataset (populates the Datasets page).

    Stamped a couple of minutes before seeding time, after the newest label it contains.
    """
    with ctx.db.session() as session:
        model = model_service.get_model(session, model_name)
        schema = model_service.schema_of(model)
        frame = prediction_service.labeled_feedback_frame(session, model, schema)
        if frame.empty:
            return
        sample = frame.tail(200).drop(columns=["created_at"])
        dataset = dataset_service.create_from_upload(
            ctx,
            session,
            filename=f"{model_name}-labelled-sample.csv",
            content=sample.to_csv(index=False, lineterminator="\n").encode("utf-8"),
            name=f"{model_name} labelled sample",
            model_name=model_name,
            kind="training",
            actor=DEMO_ACTOR,
        )
        stamp = now - timedelta(minutes=SAMPLE_UPLOAD_MINUTES)
        dataset.created_at = stamp
        for event in session.scalars(
            select(Event).where(Event.type == "dataset.uploaded", Event.model_name == model_name)
        ):
            if event.payload.get("dataset_id") == dataset.id:
                event.created_at = stamp
        session.commit()


def _resume_schedule(ctx: AppContext, spec: DemoModel) -> None:
    """Re-enable a seeded model's scheduled checks, keeping its back-dated ``updated_at``."""
    with ctx.db.session() as session:
        session.execute(
            update(Policy)
            .where(Policy.model_name == spec.name)
            .values(
                enabled=bool(spec.policy.get("enabled", True)),
                accuracy_enabled=bool(spec.policy.get("accuracy_enabled", True)),
                updated_at=Policy.updated_at,
            )
        )
        session.commit()


def seed_demo(
    ctx: AppContext,
    *,
    progress: Callable[[float], None] | None = None,
    log: Callable[[str], None] | None = None,
    now: datetime | None = None,
    models: tuple[DemoModel, ...] = DEMO_MODELS,
) -> dict[str, Any]:
    """Create demo users and models with history. Safe to run repeatedly."""
    say = log or logger.info
    started = time.perf_counter()
    now = now or utcnow()
    created_users = _ensure_demo_users(ctx)
    if created_users:
        say(f"created demo users: {', '.join(created_users)}")
    summary: dict[str, Any] = {"users_created": created_users, "models": [], "skipped": []}
    for index, spec in enumerate(models):
        with ctx.db.session() as session:
            exists = session.scalar(select(MLModel.id).where(MLModel.name == spec.name))
        if exists is not None:
            say(f"{spec.name} already exists — skipped")
            summary["skipped"].append(spec.name)
            continue
        say(f"seeding {spec.name} ({HISTORY_DAYS} days of history)…")
        try:
            stats = _seed_model(ctx, spec, now=now, log=say, seed=1000 + index)
        finally:
            _resume_schedule(ctx, spec)
        _sample_upload(ctx, spec.name, now=now)
        summary["models"].append(stats)
        if progress is not None:
            progress((index + 1) / len(models) * 0.95)
    if summary["models"]:
        _backdate_new_users(
            ctx, story_start=_midnight(now) - timedelta(days=HISTORY_DAYS, hours=-7)
        )
    ctx.serving.invalidate()
    summary["duration_s"] = round(time.perf_counter() - started, 1)
    return summary


def _backdate_new_users(ctx: AppContext, *, story_start: datetime) -> None:
    """Move accounts created for this demo (and their ``user.created`` events) to the story's
    first morning, so the activity feed does not show them appearing after two weeks of history.
    Only users created after that moment are touched; the bootstrap admin comes first."""
    with ctx.db.session() as session:
        fresh = session.scalars(
            select(User).where(User.created_at > story_start).order_by(User.id)
        ).all()
        stamps = {user.id: story_start + timedelta(minutes=5 * i) for i, user in enumerate(fresh)}
        for user in fresh:
            user.created_at = stamps[user.id]
        for event in session.scalars(select(Event).where(Event.type == "user.created")):
            user_id = event.payload.get("user_id")
            if user_id in stamps:
                event.created_at = stamps[user_id]
        session.commit()
