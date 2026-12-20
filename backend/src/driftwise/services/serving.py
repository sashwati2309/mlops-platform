"""Online serving: a thread-safe champion cache with alias hot-reload, and prediction logging.

``PredictionService`` keeps one loaded model per registered model. Every
``MODEL_CACHE_TTL_SECONDS`` it re-resolves the ``champion`` alias (a cheap registry call) and only
downloads a model when the alias moved — so a promotion made by the worker process is picked up
within the TTL, and a promotion made in this process is picked up immediately via
:meth:`PredictionService.invalidate`. Each request writes its predictions with a single INSERT.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from driftwise import metrics
from driftwise.db.base import utcnow
from driftwise.db.models import PREDICTION_SOURCES, MLModel, Prediction
from driftwise.errors import ConflictError, ServiceUnavailableError, ValidationFailedError

if TYPE_CHECKING:
    from driftwise.core.schema import DatasetSchema
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

MAX_INSTANCES = 1000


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
    """Result of one predict call (rows are already persisted)."""

    model_name: str
    model_version: int
    rows: list[Prediction]
    latency_ms: float


class PredictionService:
    """Champion cache + prediction pipeline (one instance per process)."""

    def __init__(self, ctx: AppContext) -> None:
        self._ctx = ctx
        self._cache: dict[str, LoadedModel] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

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

    def get(self, name: str) -> LoadedModel:
        """Return the current champion, loading or refreshing it as needed.

        Raises ``ConflictError`` (``no_champion``) when the model has no champion yet.
        """
        from driftwise.core.registry import CHAMPION

        ttl = self._ctx.settings.model_cache_ttl_seconds
        entry = self._cache.get(name)
        now = time.monotonic()
        if entry is not None and now - entry.resolved_at < ttl:
            return entry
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
        """Validate request rows against the schema (422 listing every bad field)."""
        from driftwise.core.schema import SchemaError

        if not instances:
            raise ValidationFailedError("Send at least one instance", code="empty_request")
        if len(instances) > MAX_INSTANCES:
            raise ValidationFailedError(
                f"At most {MAX_INSTANCES} instances per request", code="too_many_instances"
            )
        if not all(isinstance(row, dict) for row in instances):
            raise ValidationFailedError("Each instance must be an object", code="schema_error")
        # Keep only the model's features *before* building the frame: unknown keys are dropped
        # anyway, and one request with thousands of junk keys must not become a huge frame.
        wanted = set(schema.feature_names)
        frame = pd.DataFrame([{k: v for k, v in row.items() if k in wanted} for row in instances])
        try:
            validated = schema.validate_frame(frame)
        except SchemaError as exc:
            details = exc.to_dict()
            fields = sorted({*details.get("missing", []), *details.get("non_numeric", [])})
            raise ValidationFailedError(
                f"Request does not match the model schema: {exc}",
                code="schema_error",
                details={**details, "fields": fields, "expected": schema.feature_names},
            ) from exc
        features = validated[schema.feature_names]
        nulls = [c for c in schema.feature_names if features[c].isna().any()]
        if nulls:
            raise ValidationFailedError(
                "Features must not be null",
                code="schema_error",
                details={
                    "missing": [],
                    "non_numeric": nulls,
                    "fields": nulls,
                    "expected": schema.feature_names,
                },
            )
        values = features.astype(np.float64)
        # JSON allows 1e999 (and Python's parser accepts Infinity); models cannot score it.
        infinite = [c for c in schema.feature_names if not np.isfinite(values[c].to_numpy()).all()]
        if infinite:
            raise ValidationFailedError(
                "Features must be finite numbers",
                code="schema_error",
                details={
                    "missing": [],
                    "non_numeric": infinite,
                    "fields": infinite,
                    "expected": schema.feature_names,
                },
            )
        return values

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
        """Validate, run the champion, persist one ``Prediction`` per row and record metrics."""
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
        return PredictionOutcome(model.name, loaded.version, rows, round(latency_ms, 4))
