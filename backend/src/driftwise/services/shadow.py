"""Shadow tests: a candidate version scores live requests in the background (X-09).

**Starting and stopping.** An editor starts a test for one version of a model with a sample rate
and, optionally, a request budget and an end time. One test runs per model at a time. It ends
when someone stops it (``stopped``) or by itself (``completed``): the budget is used, the end time
has passed, or, for a test the promotion gate started, enough evidence has been collected.

**The serving path is never slowed down.** After a prediction request has written its rows,
:meth:`ShadowScorer.offer` decides in memory whether the request is sampled and puts a copy of its
feature matrix on a bounded queue (``put_nowait``). A small pool of daemon threads takes requests
from the queue, loads the candidate version, scores it and writes one
:class:`~driftwise.db.models.ShadowPrediction` per row, linked to the champion's prediction id.
When the queue is full the request is dropped and counted; when the candidate fails, the error is
counted. Neither reaches the caller, whose answer was already computed by the champion. Which test
runs is cached per process and re-read every ``DRIFTWISE_SHADOW_REFRESH_SECONDS``.

**The verdict.** :func:`test_dict` compares the two versions on the stored rows (agreement,
accuracy on labelled rows, latency; see :mod:`driftwise.core.shadow`) and judges them against the
model's policy. When the policy has ``require_shadow``, the promotion gate holds a candidate that
beat the champion back with ``shadow_not_passed``, keeps it as the challenger and starts a test
for it; when that test passes it is promoted (with auto-promote on), when it fails it is rejected.
"""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy import case, func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from driftwise import metrics
from driftwise.core.shadow import (
    ShadowRule,
    ShadowStats,
    ShadowVerdict,
    evidence_complete,
    judge,
    latency_summary,
)
from driftwise.db.base import utcnow
from driftwise.db.models import MLModel, Policy, Prediction, ShadowPrediction, ShadowTest
from driftwise.errors import ConflictError, NotFoundError, ValidationFailedError
from driftwise.services import events, features, policies
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.core.schema import DatasetSchema
    from driftwise.services.context import AppContext
    from driftwise.services.serving import PredictionOutcome

logger = logging.getLogger(__name__)

FEATURE = "shadow"
#: Sample rate and length of a test that the promotion gate starts by itself.
GATE_SAMPLE_RATE = 0.25
GATE_TEST_DAYS = 7
#: Latency percentiles are computed over the newest rows of a test.
LATENCY_WINDOW = 5000
#: Loaded candidate models kept per process.
MODEL_CACHE_SIZE = 4
FINISH_REASONS = ("manual", "budget", "time", "evidence", "promoted", "replaced", "archived")
#: Finish reasons that end a test as ``completed``; the others end it as ``stopped``.
COMPLETING_REASONS = ("budget", "time", "evidence")


# =============================================================================== background scorer
@dataclass
class _Active:
    """The running test of one model, as this process knows it."""

    test_id: int
    version: int
    sample_rate: float
    max_requests: int | None
    ends_at: datetime | None
    requests_sampled: int


@dataclass(frozen=True)
class _Task:
    """One sampled request: everything the scorer needs, copied out of the request."""

    test_id: int
    model_name: str
    version: int
    champion_version: int
    schema: DatasetSchema
    matrix: np.ndarray
    columns: list[str]
    prediction_ids: list[str]
    champion_classes: list[str]


class ShadowScorer:
    """Bounded queue + daemon threads that score shadow versions (one instance per process)."""

    def __init__(self, ctx: AppContext) -> None:
        self._ctx = ctx
        settings = ctx.settings
        self._refresh_seconds = settings.shadow_refresh_seconds
        self._n_workers = settings.shadow_workers
        self._queue: queue.Queue[_Task] = queue.Queue(maxsize=settings.shadow_queue_size)
        self._guard = threading.Lock()
        self._active: dict[str, tuple[float, _Active | None]] = {}
        self._refreshing: set[str] = set()
        self._queued: dict[int, int] = {}
        self._drops: dict[int, int] = {}
        self._models: OrderedDict[tuple[str, int], Any] = OrderedDict()
        self._models_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._stopping = threading.Event()
        #: Replaceable in tests for deterministic sampling.
        # Traffic sampling, not security: a plain PRNG is right here.
        self.rng = random.Random()  # nosec B311

    # ------------------------------------------------------------------ which test runs
    def invalidate(self, model_name: str | None = None) -> None:
        """Re-read the running test on the next request (all models when ``None``)."""
        with self._guard:
            if model_name is None:
                self._active.clear()
            else:
                self._active.pop(model_name, None)

    def _active_for(self, name: str) -> _Active | None:
        now = time.monotonic()
        with self._guard:
            entry = self._active.get(name)
            if entry is not None and now - entry[0] < self._refresh_seconds:
                return entry[1]
            if name in self._refreshing:  # another request is reading it; use what we have
                return entry[1] if entry else None
            self._refreshing.add(name)
        try:
            active = self._load_active(name)
        except Exception as exc:  # never fail a request because of a shadow test
            logger.warning("Could not read the shadow test of %s: %s", name, exc)
            active = entry[1] if entry else None
        finally:
            with self._guard:
                self._refreshing.discard(name)
        with self._guard:
            self._active[name] = (time.monotonic(), active)
        return active

    def _load_active(self, name: str) -> _Active | None:
        with self._ctx.db.session() as session:
            if not features.is_enabled(session, self._ctx.settings, FEATURE):
                return None
            test = running_test(session, name)
            if test is None:
                return None
            return _Active(
                test_id=test.id,
                version=test.version,
                sample_rate=test.sample_rate,
                max_requests=test.max_requests,
                ends_at=test.ends_at,
                requests_sampled=test.requests_sampled,
            )

    # ------------------------------------------------------------------ the request side
    def offer(self, model: MLModel, outcome: PredictionOutcome) -> bool:
        """Maybe queue a served request for the running shadow test. Never raises, never blocks.

        Call it only after the request's prediction rows are committed: the scorer links to them.
        Returns ``True`` when the request was queued.
        """
        try:
            return self._offer(model, outcome)
        except Exception:  # pragma: no cover - defensive: the caller's answer must not change
            logger.exception("Shadow sampling failed for %s", model.name)
            return False

    def _offer(self, model: MLModel, outcome: PredictionOutcome) -> bool:
        if outcome.features is None or outcome.schema is None or not outcome.rows:
            return False
        active = self._active_for(model.name)
        if active is None or active.version == outcome.model_version:
            return False
        if active.ends_at is not None and utcnow() >= active.ends_at:
            return False  # the worker closes it on its next tick
        with self._guard:
            queued = self._queued.get(active.test_id, 0)
        if active.max_requests is not None and (
            max(active.requests_sampled, queued) >= active.max_requests
        ):
            return False
        if self.rng.random() >= active.sample_rate:
            return False
        task = _Task(
            test_id=active.test_id,
            model_name=model.name,
            version=active.version,
            champion_version=outcome.model_version,
            schema=outcome.schema,
            matrix=outcome.features.to_numpy(dtype=np.float64, copy=True),
            columns=list(outcome.features.columns),
            prediction_ids=[row.id for row in outcome.rows],
            champion_classes=[row.prediction for row in outcome.rows],
        )
        self._ensure_started()
        try:
            self._queue.put_nowait(task)
        except queue.Full:
            with self._guard:
                self._drops[active.test_id] = self._drops.get(active.test_id, 0) + 1
            metrics.SHADOW_REQUESTS.labels(model=model.name, outcome="dropped").inc()
            return False
        with self._guard:
            self._queued[active.test_id] = queued + 1
        metrics.SHADOW_REQUESTS.labels(model=model.name, outcome="queued").inc()
        return True

    def pending_drops(self, test_id: int) -> int:
        """Drops of this process not written to the database yet."""
        with self._guard:
            return self._drops.get(test_id, 0)

    def take_drops(self, test_id: int) -> int:
        """Drops of this process not written yet; the caller writes them."""
        with self._guard:
            return self._drops.pop(test_id, 0)

    # ------------------------------------------------------------------ the worker side
    def _ensure_started(self) -> None:
        if len(self._threads) >= self._n_workers or self._stopping.is_set():
            return
        with self._guard:
            while len(self._threads) < self._n_workers:
                thread = threading.Thread(
                    target=self._run, name=f"shadow-scorer-{len(self._threads)}", daemon=True
                )
                self._threads.append(thread)
                thread.start()

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                task = self._queue.get(timeout=0.5)
            except queue.Empty:
                self._flush_drops()
                continue
            try:
                self._process(task)
            except Exception:
                logger.exception("Shadow scoring of test %s failed", task.test_id)
            finally:
                self._queue.task_done()

    def _flush_drops(self) -> None:
        with self._guard:
            drops, self._drops = self._drops, {}
        if not drops:
            return
        try:
            with self._ctx.db.session() as session:
                for test_id, count in drops.items():
                    session.execute(
                        update(ShadowTest)
                        .where(ShadowTest.id == test_id)
                        .values(dropped=ShadowTest.dropped + count)
                    )
                session.commit()
        except Exception as exc:
            logger.warning("Could not record dropped shadow requests: %s", exc)

    def _load_model(self, name: str, version: int) -> Any:
        key = (name, version)
        with self._models_lock:
            if key in self._models:
                self._models.move_to_end(key)
                return self._models[key]
        loaded = self._ctx.registry.load_model(name, version)
        with self._models_lock:
            self._models[key] = loaded
            while len(self._models) > MODEL_CACHE_SIZE:
                self._models.popitem(last=False)
        return loaded

    def _score(self, task: _Task) -> tuple[np.ndarray, np.ndarray]:
        from driftwise.core.evaluation import predict_proba_full

        model = self._load_model(task.model_name, task.version)
        frame = pd.DataFrame(task.matrix, columns=task.columns)
        proba = np.asarray(predict_proba_full(model, frame, task.schema.n_classes), dtype=float)
        return proba.argmax(axis=1), proba

    def _process(self, task: _Task) -> None:
        started = time.perf_counter()
        error: Exception | None = None
        try:
            indices, proba = self._score(task)
        except Exception as exc:  # a broken candidate is a finding, not a crash
            error = exc
        per_row_ms = (time.perf_counter() - started) * 1000 / max(len(task.prediction_ids), 1)
        drops = self.take_drops(task.test_id)
        running = (ShadowTest.id == task.test_id) & (ShadowTest.status == "running")
        with self._ctx.db.session() as session:
            if error is not None:
                session.execute(
                    update(ShadowTest)
                    .where(running)
                    .values(
                        errors=ShadowTest.errors + 1,
                        dropped=ShadowTest.dropped + drops,
                        last_error=f"{type(error).__name__}: {error}"[:500],
                    )
                )
                session.commit()
                metrics.SHADOW_REQUESTS.labels(model=task.model_name, outcome="failed").inc()
                logger.warning("Shadow v%s of %s failed: %s", task.version, task.model_name, error)
                return
            done: CursorResult[Any] = session.execute(  # type: ignore[assignment]
                update(ShadowTest)
                .where(running)
                .values(
                    requests_sampled=ShadowTest.requests_sampled + 1,
                    rows_scored=ShadowTest.rows_scored + len(task.prediction_ids),
                    dropped=ShadowTest.dropped + drops,
                )
            )
            if not done.rowcount:  # stopped meanwhile: keep nothing
                session.rollback()
                return
            names = task.schema.class_names
            stamp = utcnow()
            session.add_all(
                ShadowPrediction(
                    test_id=task.test_id,
                    prediction_id=prediction_id,
                    champion_version=task.champion_version,
                    version=task.version,
                    prediction=names[int(idx)],
                    class_index=int(idx),
                    probabilities={names[i]: round(float(p), 6) for i, p in enumerate(proba[r])},
                    agrees=names[int(idx)] == champion,
                    latency_ms=round(per_row_ms, 4),
                    created_at=stamp,
                )
                for r, (prediction_id, champion, idx) in enumerate(
                    zip(task.prediction_ids, task.champion_classes, indices, strict=True)
                )
            )
            session.commit()
            metrics.SHADOW_REQUESTS.labels(model=task.model_name, outcome="scored").inc()
            test = session.get(ShadowTest, task.test_id)
            if test is not None:
                maybe_complete(self._ctx, session, test)

    # ------------------------------------------------------------------ lifecycle and tests
    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Block until every queued request was handled (tests and shutdown)."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        self._flush_drops()
        return True

    @property
    def queue_length(self) -> int:
        return self._queue.qsize()

    def stop(self, timeout: float = 2.0) -> None:
        self._stopping.set()
        for thread in self._threads:
            thread.join(timeout=timeout)
        self._flush_drops()


# =============================================================================== reading
def running_test(session: Session, model_name: str) -> ShadowTest | None:
    return session.scalar(
        select(ShadowTest)
        .where(ShadowTest.model_name == model_name, ShadowTest.status == "running")
        .order_by(ShadowTest.id.desc())
        .limit(1)
    )


def get_test(session: Session, model_name: str, test_id: int) -> ShadowTest:
    test = session.get(ShadowTest, test_id)
    if test is None or test.model_name != model_name:
        raise NotFoundError(
            f"Shadow test {test_id} of '{model_name}' not found",
            details={"model": model_name, "test_id": test_id},
        )
    return test


def list_tests(
    session: Session,
    model_name: str,
    *,
    version: int | None = None,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[ShadowTest], int]:
    query = select(ShadowTest).where(ShadowTest.model_name == model_name)
    if version is not None:
        query = query.where(ShadowTest.version == version)
    if status is not None:
        query = query.where(ShadowTest.status == status)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(query.order_by(ShadowTest.id.desc()).limit(limit).offset(offset))
    return list(rows), int(total)


def compute_stats(session: Session, test_id: int) -> ShadowStats:
    """Agreement and labelled accuracy over every row of the test, latency over the newest."""
    sp, pred = ShadowPrediction, Prediction
    totals = session.execute(
        select(
            func.count(sp.id),
            func.coalesce(func.sum(case((sp.agrees.is_(True), 1), else_=0)), 0),
            func.count(pred.label),
            func.coalesce(func.sum(case((pred.label == pred.prediction, 1), else_=0)), 0),
            func.coalesce(func.sum(case((pred.label == sp.prediction, 1), else_=0)), 0),
        )
        .join(pred, pred.id == sp.prediction_id)
        .where(sp.test_id == test_id)
    ).one()
    latencies = session.execute(
        select(pred.latency_ms, sp.latency_ms)
        .join(pred, pred.id == sp.prediction_id)
        .where(sp.test_id == test_id)
        .order_by(sp.id.desc())
        .limit(LATENCY_WINDOW)
    ).all()
    return ShadowStats(
        samples=int(totals[0]),
        agreements=int(totals[1]),
        labeled=int(totals[2]),
        champion_correct=int(totals[3]),
        shadow_correct=int(totals[4]),
        champion_latency=latency_summary(c for c, _ in latencies),
        shadow_latency=latency_summary(s for _, s in latencies),
    )


def evaluate(
    session: Session, test: ShadowTest, rule: ShadowRule
) -> tuple[ShadowStats, ShadowVerdict]:
    stats = compute_stats(session, test.id)
    return stats, judge(stats, rule)


def test_dict(ctx: AppContext, session: Session, test: ShadowTest) -> dict[str, Any]:
    """``ShadowTest`` for the API: settings, counters, live comparison and verdict."""
    policy = policies.get_policy(session, test.model_name)
    rule = policies.shadow_rule(policy)
    stats, verdict = evaluate(session, test, rule)
    pending = ctx.shadow.pending_drops(test.id) if test.status == "running" else 0
    return {
        "id": test.id,
        "model_name": test.model_name,
        "version": test.version,
        "champion_version": test.champion_version,
        "status": test.status,
        "sample_rate": test.sample_rate,
        "max_requests": test.max_requests,
        "ends_at": test.ends_at,
        "origin": test.origin,
        "auto_promote": test.auto_promote,
        "requests_sampled": test.requests_sampled,
        "rows_scored": test.rows_scored,
        "dropped": test.dropped + pending,
        "errors": test.errors,
        "last_error": test.last_error,
        "started_by": test.started_by,
        "started_at": test.started_at,
        "finished_at": test.finished_at,
        "finished_by": test.finished_by,
        "finish_reason": test.finish_reason,
        "stats": stats.to_dict(),
        "verdict": verdict.to_dict(),
        "rule": rule.to_dict(),
        "required_by_gate": bool(policy.require_shadow),
        "result": test.result,
    }


def list_rows(
    session: Session,
    test: ShadowTest,
    *,
    disagreements_only: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Newest rows of a test: both answers, the label and both latencies."""
    sp, pred = ShadowPrediction, Prediction
    query = select(sp, pred).join(pred, pred.id == sp.prediction_id).where(sp.test_id == test.id)
    if disagreements_only:
        query = query.where(sp.agrees.is_(False))
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.execute(query.order_by(sp.id.desc()).limit(limit).offset(offset)).all()
    return [
        {
            "prediction_id": s.prediction_id,
            "created_at": p.created_at,
            "features": p.features,
            "champion_version": s.champion_version,
            "champion_prediction": p.prediction,
            "champion_probabilities": p.probabilities,
            "champion_latency_ms": p.latency_ms,
            "shadow_version": s.version,
            "shadow_prediction": s.prediction,
            "shadow_probabilities": s.probabilities,
            "shadow_latency_ms": s.latency_ms,
            "agrees": s.agrees,
            "label": p.label,
        }
        for s, p in rows
    ], int(total)


def gate_evidence(
    session: Session, model_name: str, version: int, champion_version: int, rule: ShadowRule
) -> tuple[ShadowTest | None, ShadowVerdict | None]:
    """The newest shadow test of ``version`` against this champion, judged now."""
    test = session.scalar(
        select(ShadowTest)
        .where(
            ShadowTest.model_name == model_name,
            ShadowTest.version == version,
            ShadowTest.champion_version == champion_version,
        )
        .order_by(ShadowTest.id.desc())
        .limit(1)
    )
    if test is None:
        return None, None
    return test, evaluate(session, test, rule)[1]


# =============================================================================== changing
def start_test(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    version: int,
    *,
    sample_rate: float,
    max_requests: int | None = None,
    ends_at: datetime | None = None,
    actor: str,
    origin: str = "manual",
    auto_promote: bool = False,
    replace: bool = False,
) -> ShadowTest:
    """Start a shadow test of ``version`` (409 when one already runs, unless ``replace``)."""
    from driftwise.core.registry import CHAMPION

    model_service.ensure_active(model)
    if not 0 < sample_rate <= 1:
        raise ValidationFailedError(
            "sample_rate must be above 0 and at most 1", code="invalid_shadow_test"
        )
    if max_requests is not None and max_requests < 1:
        raise ValidationFailedError("max_requests must be at least 1", code="invalid_shadow_test")
    if ends_at is not None and ends_at <= utcnow():
        raise ValidationFailedError("ends_at must be in the future", code="invalid_shadow_test")
    model_service.get_registry_version(ctx, model.name, version)  # 404 for an unknown version
    with ctx.model_lock(model.name):
        champion = ctx.registry.get_alias(model.name, CHAMPION)
        if champion is None:
            raise ConflictError(
                f"Model '{model.name}' has no champion to compare with",
                code="no_champion",
                details={"model": model.name},
            )
        if champion.version == version:
            raise ConflictError(
                f"v{version} is the champion; shadow-test another version",
                code="shadow_is_champion",
                details={"model": model.name, "version": version},
            )
        current = running_test(session, model.name)
        if current is not None:
            if not replace:
                raise ConflictError(
                    f"Shadow test #{current.id} of v{current.version} is still running; "
                    "stop it first",
                    code="shadow_running",
                    details={"model": model.name, "test_id": current.id},
                )
            finish(ctx, session, current, "replaced", actor=actor)
        test = ShadowTest(
            model_name=model.name,
            version=version,
            champion_version=int(champion.version),
            status="running",
            sample_rate=float(sample_rate),
            max_requests=max_requests,
            ends_at=ends_at,
            origin=origin,
            auto_promote=auto_promote,
            requests_sampled=0,
            rows_scored=0,
            dropped=0,
            errors=0,
            started_by=actor,
            started_at=utcnow(),
        )
        session.add(test)
        session.flush()
        limits = [f"{sample_rate * 100:g}% of requests"]
        if max_requests is not None:
            limits.append(f"up to {max_requests} requests")
        if ends_at is not None:
            limits.append(f"until {ends_at.strftime('%Y-%m-%d %H:%M')} UTC")
        events.emit(
            session,
            "shadow.started",
            f"{model.display_name} v{version} shadow test started",
            message=(
                f"Against champion v{champion.version}: "
                + ", ".join(limits)
                + (" (the promotion gate asked for it)" if origin == "gate" else "")
            ),
            model_name=model.name,
            payload={
                "test_id": test.id,
                "version": version,
                "champion_version": int(champion.version),
                "sample_rate": sample_rate,
                "max_requests": max_requests,
                "ends_at": ends_at.isoformat() if ends_at else None,
                "origin": origin,
            },
            actor=actor,
        )
    ctx.shadow.invalidate(model.name)
    return test


def start_for_gate(
    ctx: AppContext, session: Session, model: MLModel, version: int, *, auto_promote: bool
) -> ShadowTest | None:
    """Start the test a candidate waits for; ``None`` when shadow testing is switched off."""
    if not features.is_enabled(session, ctx.settings, FEATURE):
        return None
    return start_test(
        ctx,
        session,
        model,
        version,
        sample_rate=GATE_SAMPLE_RATE,
        ends_at=utcnow() + timedelta(days=GATE_TEST_DAYS),
        actor="system",
        origin="gate",
        auto_promote=auto_promote,
        replace=True,
    )


def stop_test(ctx: AppContext, session: Session, test: ShadowTest, *, actor: str) -> ShadowTest:
    if test.status != "running":
        raise ConflictError(
            f"Shadow test #{test.id} is already {test.status}",
            code="shadow_not_running",
            details={"test_id": test.id, "status": test.status},
        )
    finish(ctx, session, test, "manual", actor=actor)
    return test


def finish(
    ctx: AppContext,
    session: Session,
    test: ShadowTest,
    reason: str,
    *,
    actor: str | None = None,
) -> ShadowVerdict:
    """End a running test, freeze its numbers and verdict, and act on a gate test's result."""
    status = "completed" if reason in COMPLETING_REASONS else "stopped"
    policy = policies.get_policy(session, test.model_name)
    rule = policies.shadow_rule(policy)
    stats, verdict = evaluate(session, test, rule)
    test.status = status
    test.finished_at = utcnow()
    test.finished_by = actor
    test.finish_reason = reason
    test.dropped += ctx.shadow.take_drops(test.id)
    test.result = {"stats": stats.to_dict(), "verdict": verdict.to_dict(), "rule": rule.to_dict()}
    display = session.scalar(select(MLModel.display_name).where(MLModel.name == test.model_name))
    name = display or test.model_name
    ended = {
        "manual": "stopped",
        "replaced": "replaced by a newer candidate",
        "archived": "stopped because the model was archived",
        "promoted": "stopped because the version was promoted",
        "budget": "completed: request budget used",
        "time": "completed: end time reached",
        "evidence": "completed: enough rows collected",
    }[reason]
    events.emit(
        session,
        f"shadow.{status}",
        f"{name} v{test.version} shadow test {ended}",
        message=verdict.message[:1].upper() + verdict.message[1:] + ".",
        severity=("info" if status == "stopped" else "success" if verdict.passed else "warning"),
        model_name=test.model_name,
        payload={
            "test_id": test.id,
            "version": test.version,
            "champion_version": test.champion_version,
            "reason": reason,
            "verdict": verdict.to_dict(),
            "stats": stats.to_dict(),
        },
        actor=actor,
    )
    ctx.shadow.invalidate(test.model_name)
    if status == "completed" and test.origin == "gate":
        _act_on_gate_result(ctx, session, test, verdict)
    return verdict


def _act_on_gate_result(
    ctx: AppContext, session: Session, test: ShadowTest, verdict: ShadowVerdict
) -> None:
    """Promote or reject the candidate a gate test was for, if the champion did not change."""
    from driftwise.core.registry import CHAMPION

    model = session.scalar(select(MLModel).where(MLModel.name == test.model_name))
    if model is None or model.archived_at is not None:
        return
    with ctx.model_lock(model.name):
        champion = ctx.registry.get_alias(model.name, CHAMPION)
        if champion is None or champion.version != test.champion_version:
            logger.info("Champion of %s changed during shadow test %s", model.name, test.id)
            return
        if verdict.passed and test.auto_promote:
            model_service.promote(
                ctx,
                session,
                model,
                test.version,
                actor="system",
                reason=f"auto: passed the promotion gate and {verdict.message}",
            )
            test.result = {**(test.result or {}), "promoted": True}
            session.commit()
        elif verdict.reason in ("low_agreement", "accuracy_dropped"):
            message = f"The shadow test failed: {verdict.message}."
            ctx.registry.reject(model.name, test.version, reason=message)
            events.emit(
                session,
                "model.rejected",
                f"{model.display_name} v{test.version} rejected after its shadow test",
                message=message,
                severity="warning",
                model_name=model.name,
                payload={
                    "version": test.version,
                    "shadow_test_id": test.id,
                    "verdict": verdict.to_dict(),
                },
                actor="system",
            )


def maybe_complete(
    ctx: AppContext, session: Session, test: ShadowTest, *, now: datetime | None = None
) -> bool:
    """Close a running test whose budget, end time or (gate tests) evidence is reached."""
    if test.status != "running":
        return False
    now = now or utcnow()
    reason: str | None = None
    if test.max_requests is not None and test.requests_sampled >= test.max_requests:
        reason = "budget"
    elif test.ends_at is not None and now >= test.ends_at:
        reason = "time"
    elif test.origin == "gate":
        policy = session.scalar(select(Policy).where(Policy.model_name == test.model_name))
        if policy is not None and test.rows_scored >= policy.shadow_min_samples:
            rule = policies.shadow_rule(policy)
            if evidence_complete(compute_stats(session, test.id), rule):
                reason = "evidence"
    if reason is None:
        return False
    finish(ctx, session, test, reason, actor="system")
    return True


def sweep(ctx: AppContext, session: Session, *, now: datetime | None = None) -> int:
    """Worker tick: close tests that ran out of time or evidence, or whose model was archived."""
    closed = 0
    tests = list(session.scalars(select(ShadowTest).where(ShadowTest.status == "running")))
    archived = set(
        session.scalars(select(MLModel.name).where(MLModel.archived_at.is_not(None))).all()
    )
    for test in tests:
        try:
            if test.model_name in archived:
                finish(ctx, session, test, "archived", actor="system")
                closed += 1
            elif maybe_complete(ctx, session, test, now=now):
                closed += 1
        except Exception:
            session.rollback()
            logger.exception("Could not close shadow test %s", test.id)
    return closed


def on_promoted(ctx: AppContext, session: Session, model_name: str, version: int) -> None:
    """A version became the champion: its own running shadow test has nothing left to compare."""
    test = running_test(session, model_name)
    if test is not None and test.version == version:
        finish(ctx, session, test, "promoted", actor="system")
