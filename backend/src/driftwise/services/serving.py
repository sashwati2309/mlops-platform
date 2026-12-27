"""Online serving: a thread-safe champion cache with alias hot-reload, and prediction logging.

``PredictionService`` keeps one loaded model per registered model. Every
``MODEL_CACHE_TTL_SECONDS`` it re-resolves the ``champion`` alias (a cheap registry call) and only
downloads a model when the alias moved — so a promotion made by the worker process is picked up
within the TTL, and a promotion made in this process is picked up immediately via
:meth:`PredictionService.invalidate`. Each request writes its predictions with a single INSERT.

Re-checks of a cached champion run on a daemon thread: the request that triggers one waits at
most ``MODEL_REFRESH_WAIT_SECONDS`` and otherwise serves the cached model, and requests arriving
while a re-check is in flight do not wait at all. A slow or hanging MLflow therefore never stalls
serving for longer than that bound (only a cold start, with nothing cached, has to wait).
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from driftwise import metrics
from driftwise.core.schema import MAX_FEATURE_MAGNITUDE
from driftwise.db.base import utcnow
from driftwise.db.models import PREDICTION_SOURCES, MLModel, Prediction
from driftwise.errors import ConflictError, ServiceUnavailableError, ValidationFailedError

if TYPE_CHECKING:
    from driftwise.core.schema import DatasetSchema
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

MAX_INSTANCES = 1000

#: Kinds of invalid feature input, in the order they are reported (``schema_error`` details).
PROBLEM_KINDS = ("missing", "non_numeric", "null", "non_finite", "out_of_range")
_PROBLEM_LABELS = {
    "missing": "missing",
    "non_numeric": "not a number",
    "null": "null",
    "non_finite": "NaN or infinite",
    "out_of_range": "beyond the float32 range (±3.4e38)",
}


def classify_feature_value(value: Any) -> tuple[str | None, float]:
    """``(problem kind or None, value as float)`` for one feature value from a request.

    JSON numbers and numeric strings are accepted. ``null`` and empty strings are ``null``;
    booleans, other strings, lists and objects are ``non_numeric``; ``NaN``/``Infinity`` (as
    numbers or strings, and ``1e999``) are ``non_finite``; finite values whose magnitude exceeds
    :data:`~driftwise.core.schema.MAX_FEATURE_MAGNITUDE` are ``out_of_range``.
    """
    if value is None:
        return "null", 0.0
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return "non_numeric", 0.0
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "null", 0.0
        try:
            number = float(text)
        except ValueError:
            return "non_numeric", 0.0
    else:
        try:
            number = float(value)
        except OverflowError:  # an integer literal beyond float64
            return "out_of_range", 0.0
    if not np.isfinite(number):
        return "non_finite", 0.0
    if abs(number) > MAX_FEATURE_MAGNITUDE:
        return "out_of_range", 0.0
    return None, number


def schema_error(problems: dict[str, set[str]], expected: list[str]) -> ValidationFailedError:
    """The single ``schema_error`` shape for invalid prediction input.

    ``details`` always has the keys ``missing``, ``non_numeric``, ``null``, ``non_finite`` and
    ``out_of_range`` (each a sorted list of feature names, possibly empty), ``fields`` (all of
    them, sorted) and ``expected`` (the model's features, in order).
    """
    details: dict[str, Any] = {kind: sorted(problems.get(kind, ())) for kind in PROBLEM_KINDS}
    parts = [f"{_PROBLEM_LABELS[k]}: {', '.join(details[k])}" for k in PROBLEM_KINDS if details[k]]
    details["fields"] = sorted({name for kind in PROBLEM_KINDS for name in details[kind]})
    details["expected"] = list(expected)
    return ValidationFailedError(
        "Request does not match the model schema (" + "; ".join(parts) + ")",
        code="schema_error",
        details=details,
    )


@dataclass
class LoadedModel:
    """A champion model held in memory."""

    name: str
    version: int
    model: Any
    resolved_at: float
    loaded_at: float


@dataclass(frozen=True)
class PredictionOutcome:
    """Result of one predict call (rows are already persisted).

    ``features`` and ``schema`` travel along so a shadow test can score the same rows later.
    """

    model_name: str
    model_version: int
    rows: list[Prediction]
    latency_ms: float
    features: pd.DataFrame | None = None
    schema: DatasetSchema | None = None


class PredictionService:
    """Champion cache + prediction pipeline (one instance per process)."""

    def __init__(self, ctx: AppContext) -> None:
        self._ctx = ctx
        self._cache: dict[str, LoadedModel] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._refreshing: dict[str, Future[LoadedModel]] = {}

    # ------------------------------------------------------------------ cache
    def _lock_for(self, name: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(name, threading.Lock())

    def invalidate(self, name: str | None = None) -> None:
        """Force the next request to re-resolve the champion (all models when ``name`` is None)."""
        with self._guard:
            if name is None:
                self._cache.clear()
            else:
                self._cache.pop(name, None)

    def cached_version(self, name: str) -> int | None:
        entry = self._cache.get(name)
        return entry.version if entry else None

    def refresh_in_flight(self, name: str) -> bool:
        """True while a background champion re-check for ``name`` is running."""
        with self._guard:
            future = self._refreshing.get(name)
        return future is not None and not future.done()

    def _start_refresh(self, name: str) -> tuple[Future[LoadedModel], bool]:
        """The in-flight re-check for ``name`` (started now if none); ``True`` when new."""
        with self._guard:
            current = self._refreshing.get(name)
            if current is not None and not current.done():
                return current, False
            future: Future[LoadedModel] = Future()
            self._refreshing[name] = future

        def run() -> None:
            try:
                future.set_result(self._refresh(name))
            except BaseException as exc:  # delivered to whoever waits on the future
                if not isinstance(exc, ConflictError):
                    logger.warning("Champion re-check for %s failed: %s", name, exc)
                future.set_exception(exc)

        # Daemon thread: a registry call hanging until its HTTP timeout never blocks shutdown.
        threading.Thread(target=run, name=f"champion-refresh:{name}", daemon=True).start()
        return future, True

    def get(self, name: str) -> LoadedModel:
        """Return the current champion, loading or refreshing it as needed.

        Raises ``ConflictError`` (``no_champion``) when the model has no champion yet.
        """
        ttl = self._ctx.settings.model_cache_ttl_seconds
        entry = self._cache.get(name)
        now = time.monotonic()
        if entry is not None and now - entry.resolved_at < ttl:
            return entry
        if entry is None:
            return self._refresh(name)  # cold start: nothing to serve until the model loads
        future, started = self._start_refresh(name)
        if not started:
            return entry  # a re-check is already running; never pile up behind it
        try:
            return future.result(timeout=self._ctx.settings.model_refresh_wait_seconds)
        except FutureTimeoutError:
            logger.warning(
                "Champion re-check for %s is slow; serving cached v%s meanwhile",
                name,
                entry.version,
            )
            return entry

    def load_version(self, name: str, version: int | None) -> tuple[int, Any]:
        """Version number and model: the cached champion, or any other version, loaded each time."""
        from driftwise.services.models import get_registry_version

        if version is None or version == self.cached_version(name):
            loaded = self.get(name)
            if version in (None, loaded.version):
                return loaded.version, loaded.model
        get_registry_version(self._ctx, name, int(version))  # 404 for an unknown version
        return int(version), self._ctx.registry.load_model(name, version)

    def _refresh(self, name: str) -> LoadedModel:
        """Re-resolve the champion alias (loading a new model if it moved); see :meth:`get`."""
        from driftwise.core.registry import CHAMPION

        ttl = self._ctx.settings.model_cache_ttl_seconds
        with self._lock_for(name):
            entry = self._cache.get(name)
            now = time.monotonic()
            if entry is not None and now - entry.resolved_at < ttl:
                return entry  # another thread refreshed it while we waited
            try:
                champion = self._ctx.registry.get_alias(name, CHAMPION)
            except Exception as exc:
                if entry is not None:  # registry hiccup: keep serving the model we have
                    logger.warning(
                        "Champion lookup for %s failed (%s); serving cached v%s",
                        name,
                        exc,
                        entry.version,
                    )
                    entry.resolved_at = now
                    return entry
                from driftwise.services.models import _is_missing_model_error

                if _is_missing_model_error(exc):
                    champion = None
                else:
                    raise ServiceUnavailableError(
                        "The model registry (MLflow) is unavailable", code="registry_unavailable"
                    ) from exc
            if champion is None:
                self.invalidate(name)
                raise ConflictError(
                    f"Model '{name}' has no champion version yet; train and promote one first",
                    code="no_champion",
                    details={"model": name},
                )
            if entry is not None and entry.version == champion.version:
                entry.resolved_at = now
                return entry
            started = time.perf_counter()
            loaded = self._ctx.registry.load_model(name, champion.version)
            entry = LoadedModel(
                name=name,
                version=int(champion.version),
                model=loaded,
                resolved_at=time.monotonic(),
                loaded_at=time.monotonic(),
            )
            with self._guard:
                self._cache[name] = entry
            logger.info(
                "Loaded %s v%s for serving in %.0f ms",
                name,
                entry.version,
                (time.perf_counter() - started) * 1000,
            )
            return entry

    # ------------------------------------------------------------------ prediction
    @staticmethod
    def prepare_frame(schema: DatasetSchema, instances: list[dict[str, Any]]) -> pd.DataFrame:
        """Validate request rows against the schema (one 422 ``schema_error`` listing every field).

        Each feature value must be a JSON number (or a numeric string) that is finite and within
        float32 range; unknown keys are ignored. Every problem is reported at once, grouped by
        kind, in a details object whose shape never changes (see :func:`schema_error`).
        """
        if not instances:
            raise ValidationFailedError("Send at least one instance", code="empty_request")
        if len(instances) > MAX_INSTANCES:
            raise ValidationFailedError(
                f"At most {MAX_INSTANCES} instances per request", code="too_many_instances"
            )
        if not all(isinstance(row, dict) for row in instances):
            raise ValidationFailedError("Each instance must be an object", code="schema_error")
        names = schema.feature_names
        fast = PredictionService._fast_frame(names, instances)
        if fast is not None:
            return fast
        # Only the model's features are read, so a request with thousands of junk keys never
        # becomes a wide frame.
        problems: dict[str, set[str]] = {kind: set() for kind in PROBLEM_KINDS}
        matrix = np.zeros((len(instances), len(names)), dtype=np.float64)
        for r, row in enumerate(instances):
            for c, name in enumerate(names):
                if name not in row:
                    problems["missing"].add(name)
                    continue
                kind, number = classify_feature_value(row[name])
                if kind is None:
                    matrix[r, c] = number
                else:
                    problems[kind].add(name)
        if any(problems.values()):
            raise schema_error(problems, names)
        return pd.DataFrame(matrix, columns=names)

    @staticmethod
    def _fast_frame(names: list[str], instances: list[dict[str, Any]]) -> pd.DataFrame | None:
        """Build the feature frame directly when every value is already a usable JSON number.

        This is the common case (clients send numbers) and skips per-value classification.
        Anything unusual — a missing key, a string, a bool, null, NaN, infinity or a magnitude
        beyond float32 — returns ``None`` so the full path produces the detailed 422.
        """
        numeric = (int, float)
        rows = []
        for row in instances:
            values = [row.get(name) for name in names]
            if not all(type(v) in numeric for v in values):  # exact types: bool is not a number
                return None
            rows.append(values)
        try:
            matrix = np.asarray(rows, dtype=np.float64)
        except OverflowError:  # an integer beyond float64
            return None
        if not np.isfinite(matrix).all() or (np.abs(matrix) > MAX_FEATURE_MAGNITUDE).any():
            return None
        return pd.DataFrame(matrix, columns=names)

    def infer(
        self, loaded: LoadedModel, schema: DatasetSchema, features: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(class_indices, probability_matrix)`` with columns in class-index order."""
        from driftwise.core.evaluation import predict_proba_full

        proba = np.asarray(
            predict_proba_full(loaded.model, features, schema.n_classes), dtype=float
        )
        indices = proba.argmax(axis=1)
        return indices, proba

    def predict(
        self,
        session: Session,
        model: MLModel,
        instances: list[dict[str, Any]],
        *,
        source: str = "api",
        request_id: str | None = None,
        created_at: datetime | None = None,
        commit: bool = True,
    ) -> PredictionOutcome:
        """Validate, run the champion, persist one ``Prediction`` per row and record metrics.

        With ``commit`` the request is then offered to a running shadow test (in memory, without
        waiting); a caller that commits itself calls ``ctx.shadow.offer`` after its commit.
        """
        from driftwise.services.models import schema_of

        if source not in PREDICTION_SOURCES:
            source = "api"
        schema = schema_of(model)
        loaded = self.get(model.name)  # 409 no_champion takes precedence over payload errors
        features = self.prepare_frame(schema, instances)
        started = time.perf_counter()
        indices, proba = self.infer(loaded, schema, features)
        latency_s = time.perf_counter() - started
        latency_ms = latency_s * 1000
        per_row_ms = latency_ms / len(features)

        names = schema.class_names
        stamp = created_at or utcnow()
        records = features.to_dict(orient="records")
        rows = [
            Prediction(
                model_name=model.name,
                model_version=loaded.version,
                features={k: float(v) for k, v in record.items()},
                prediction=names[int(idx)],
                class_index=int(idx),
                probabilities={names[i]: round(float(p), 6) for i, p in enumerate(proba[row])},
                latency_ms=round(per_row_ms, 4),
                request_id=request_id,
                source=source,
                created_at=stamp,
            )
            for row, (record, idx) in enumerate(zip(records, indices, strict=True))
        ]
        session.add_all(rows)
        if commit:
            session.commit()

        metrics.PREDICTIONS.labels(model=model.name, version=str(loaded.version)).inc(len(rows))
        metrics.PREDICTION_LATENCY.labels(model=model.name).observe(latency_s)
        outcome = PredictionOutcome(
            model.name, loaded.version, rows, round(latency_ms, 4), features, schema
        )
        if commit:
            self._ctx.shadow.offer(model, outcome)
        return outcome
