"""Application context: the long-lived objects shared by the API, the worker and the CLI.

One :class:`AppContext` per process holds the settings, the database, a lazily created MLflow
:class:`~driftwise.core.registry.RegistryClient` and the in-memory model-serving cache. Passing it
explicitly (instead of module globals) keeps tests isolated: each test builds its own context.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from driftwise.config import Settings, is_local_store
from driftwise.db import migrate
from driftwise.db.locks import exclusive
from driftwise.db.session import Database
from driftwise.services.cache import SnapshotCache
from driftwise.services.ratelimit import AttemptLimiter

if TYPE_CHECKING:
    import httpx

    from driftwise.core.registry import RegistryClient
    from driftwise.services.serving import PredictionService
    from driftwise.services.shadow import ShadowScorer

logger = logging.getLogger(__name__)

MLFLOW_HTTP_DEFAULTS = {"MLFLOW_HTTP_REQUEST_TIMEOUT": "30", "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2"}


class AppContext:
    """Process-wide dependencies."""

    def __init__(self, settings: Settings, *, database: Database | None = None) -> None:
        self.settings = settings
        settings.ensure_local_dirs()
        self.db = database or Database(settings.database_url)
        self.started_at = time.time()
        self._registry: RegistryClient | None = None
        self._registry_lock = threading.Lock()
        self._serving: PredictionService | None = None
        self._shadow: ShadowScorer | None = None
        self._shadow_lock = threading.Lock()
        self._model_locks_held: set[str] = set()  # guarded by each model's registry lock
        self.live_cache = SnapshotCache(ttl_seconds=1.0)
        #: HTTP transport for AI providers; ``None`` is the network. Tests put a fake here.
        self.ai_transport: httpx.BaseTransport | None = None
        self.login_limiter = AttemptLimiter(
            max_attempts=settings.login_max_attempts,
            window_seconds=settings.login_window_seconds,
        )

    # ------------------------------------------------------------------ lazily built parts
    @property
    def registry(self) -> RegistryClient:
        """The MLflow registry client (created on first use; MLflow import is slow)."""
        if self._registry is None:
            with self._registry_lock:
                if self._registry is None:
                    # Self-hosted by design: opt out of MLflow's anonymous usage telemetry unless
                    # the operator explicitly set the variable.
                    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
                    # MLflow's HTTP defaults (120 s timeout, 7 retries with backoff) can stall a
                    # worker for many minutes when the server is down; fail faster unless the
                    # operator chose otherwise. Serving is additionally bounded by
                    # MODEL_REFRESH_WAIT_SECONDS (see services.serving).
                    for key, value in MLFLOW_HTTP_DEFAULTS.items():
                        os.environ.setdefault(key, value)
                    from driftwise.core.registry import RegistryClient

                    artifact_root = (
                        self.settings.mlflow_artifact_root
                        if is_local_store(self.settings.mlflow_tracking_uri)
                        else None
                    )
                    self._registry = RegistryClient(
                        self.settings.mlflow_tracking_uri,
                        registry_uri=self.settings.registry_uri,
                        artifact_root=artifact_root,
                    )
        return self._registry

    @contextmanager
    def model_lock(self, name: str) -> Iterator[None]:
        """Serialise changes of model ``name``'s champion across threads *and* processes.

        Re-entrant within a thread (rollback -> promote nests). Hold it around "read the champion,
        decide, move the alias"; keep slow work outside, because promotions through the API wait.
        """
        with self.registry.model_lock(name):  # this process first, so only one thread waits below
            if name in self._model_locks_held:
                yield
                return
            with exclusive(self.settings.database_url, self.db.engine, f"model:{name}"):
                self._model_locks_held.add(name)
                try:
                    yield
                finally:
                    self._model_locks_held.discard(name)

    @property
    def serving(self) -> PredictionService:
        """The per-process model cache used for predictions."""
        if self._serving is None:
            from driftwise.services.serving import PredictionService

            self._serving = PredictionService(self)
        return self._serving

    @property
    def shadow(self) -> ShadowScorer:
        """The per-process background scorer of shadow tests (threads start on first use)."""
        if self._shadow is None:
            with self._shadow_lock:
                if self._shadow is None:
                    from driftwise.services.shadow import ShadowScorer

                    self._shadow = ShadowScorer(self)
        return self._shadow

    @property
    def uptime_s(self) -> float:
        return round(time.time() - self.started_at, 3)

    # ------------------------------------------------------------------ lifecycle helpers
    def migrate(self) -> None:
        """Bring the schema to ``head`` (no-op when already current)."""
        migrate.upgrade(self.db.engine)

    def close(self) -> None:
        if self._shadow is not None:
            self._shadow.stop()
        self.db.dispose()
