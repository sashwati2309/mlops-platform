"""MLflow wrapper: experiment tracking and a model registry driven by **aliases**.

MLflow deprecated model *stages* (Staging/Production) in favour of aliases and
tags (see ADR 0001). Driftwise uses:

* alias ``champion``   - the version that serves production traffic;
* alias ``challenger`` - the newest candidate awaiting a promotion decision;
* alias ``previous``   - the version that was champion before the current one
  (the target of a one-click rollback);
* tag ``driftwise.status`` - ``candidate`` | ``champion`` | ``archived`` | ``rejected``.

The client works against a local SQLite tracking store (dev mode and tests, with
artifacts in a local folder) and against a remote MLflow tracking server.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ParamSpec, TypeVar
from urllib.parse import urlparse

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.entities import Metric, RunTag
from mlflow.entities import Param as MlflowParam
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from driftwise.core.schema import DatasetSchema
from driftwise.core.training import ALGORITHM_LABELS, TrainResult

__all__ = [
    "CHALLENGER",
    "CHAMPION",
    "PREVIOUS",
    "STATUS_ARCHIVED",
    "STATUS_CANDIDATE",
    "STATUS_CHAMPION",
    "STATUS_REJECTED",
    "TAG_ALGORITHM",
    "TAG_JOB_ID",
    "TAG_MODEL_NAME",
    "TAG_MODEL_VERSION",
    "TAG_PARENT_RUN",
    "TAG_PROMOTED_AT",
    "TAG_PROMOTED_BY",
    "TAG_REASON",
    "TAG_RUN_KIND",
    "TAG_STATUS",
    "TAG_TRIGGER",
    "ModelVersionInfo",
    "RegistryClient",
    "RegistryError",
    "RegistryNotFoundError",
    "RegistryUnavailableError",
    "RunInfo",
    "default_experiment_name",
]

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------- constants
CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous"

TAG_STATUS = "driftwise.status"
TAG_REASON = "driftwise.reason"
TAG_PROMOTED_AT = "driftwise.promoted_at"
TAG_PROMOTED_BY = "driftwise.promoted_by"
TAG_REJECTED_AT = "driftwise.rejected_at"
TAG_MODEL_NAME = "driftwise.model_name"
TAG_MODEL_VERSION = "driftwise.model_version"
TAG_TRIGGER = "driftwise.trigger"
TAG_ALGORITHM = "driftwise.algorithm"
TAG_N_TRAIN = "driftwise.n_train"
TAG_N_PRODUCTION_ROWS = "driftwise.n_production_rows"
#: ``tuning`` for the parent run of a tune job, ``tuning_trial`` for each of its trials.
TAG_RUN_KIND = "driftwise.kind"
TAG_JOB_ID = "driftwise.job_id"
#: MLflow's own tag that nests a run under another in its UI.
TAG_PARENT_RUN = "mlflow.parentRunId"

STATUS_CANDIDATE = "candidate"
STATUS_CHAMPION = "champion"
STATUS_ARCHIVED = "archived"
STATUS_REJECTED = "rejected"

CONFUSION_MATRIX_ARTIFACT = "confusion_matrix.json"
FEATURE_IMPORTANCE_ARTIFACT = "feature_importance.json"
SCHEMA_ARTIFACT = "schema.json"
DATASET_ARTIFACT = "dataset.json"
MODEL_ARTIFACT_NAME = "model"

#: skops types that a Driftwise-trained tree model contains, beyond skops' built-in safe list.
#: This list is Driftwise's, not the artifact's: :meth:`RegistryClient.load_model` ignores the
#: allow-list stored in a model's ``MLmodel`` file, because whoever can write to MLflow or its
#: artifact store could otherwise whitelist arbitrary callables (see ``docs/ml-core.md``).
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
SKOPS_FORMAT = "skops"

_SERVER_SCHEMES = frozenset({"http", "https", "databricks", "databricks-uc"})
_FLUENT_LOCK = threading.RLock()
#: One re-entrant lock per (registry, model): promote/rollback/reject are read-modify-write
#: sequences over several MLflow calls, so concurrent callers in one process (API threads, the
#: in-process worker) must not interleave them. Between processes the application takes a database
#: lock as well (``AppContext.model_lock``); and a version's status is derived from the ``champion``
#: alias in any case (see ``_to_version_info``).
_MODEL_LOCKS: dict[tuple[str, str], threading.RLock] = {}
_MODEL_LOCKS_GUARD = threading.Lock()

P = ParamSpec("P")
R = TypeVar("R")


# ------------------------------------------------------------------------- exceptions
class RegistryError(RuntimeError):
    """Any failure talking to MLflow or an invalid registry operation."""


class RegistryNotFoundError(RegistryError):
    """A registered model, version, run or experiment does not exist."""


class RegistryUnavailableError(RegistryError):
    """MLflow cannot be reached (server down, network error, database unavailable)."""


class UntrustedModelError(RegistryError):
    """A model artifact is not a plain skops-serialized scikit-learn model Driftwise trusts."""


def load_trusted_sklearn_model(model_dir: Path) -> Any:
    """Deserialize a downloaded MLflow sklearn model without executing artifact-supplied code.

    Unlike ``mlflow.sklearn.load_model`` this refuses pickle/cloudpickle artifacts and bundled
    ``code_paths``, and loads skops files with :data:`SKOPS_TRUSTED_TYPES` instead of the
    allow-list stored in the artifact. Raises :class:`UntrustedModelError`.
    """
    import skops.io
    from mlflow.models import Model
    from skops.io.exceptions import UntrustedTypesFoundException

    try:
        flavor = Model.load(str(model_dir)).flavors.get("sklearn")
    except Exception as exc:  # malformed or missing MLmodel file
        raise UntrustedModelError(f"Not an MLflow model directory: {exc}") from exc
    if not isinstance(flavor, dict):
        raise UntrustedModelError("The model has no scikit-learn flavor")
    serialization = flavor.get("serialization_format", "pickle")
    if serialization != SKOPS_FORMAT:
        raise UntrustedModelError(
            f"Refusing to load a model serialized as '{serialization}': only skops artifacts "
            "are loaded, because pickle can execute arbitrary code"
        )
    if flavor.get("code"):
        raise UntrustedModelError("Refusing to load a model that bundles Python code")
    root = model_dir.resolve()
    artifact = (root / str(flavor.get("pickled_model", ""))).resolve()
    if not artifact.is_file() or not artifact.is_relative_to(root):
        raise UntrustedModelError("The model file is missing or outside the model directory")
    try:
        return skops.io.load(artifact, trusted=list(SKOPS_TRUSTED_TYPES))
    except UntrustedTypesFoundException as exc:
        raise UntrustedModelError(
            f"The model contains types Driftwise does not trust: {exc}"
        ) from exc


def _is_connection_error(exc: BaseException) -> bool:
    text = str(exc)
    return (
        isinstance(exc, ConnectionError | TimeoutError | urllib.error.URLError)
        or ("API request to" in text and "failed with exception" in text)
        or "Max retries exceeded" in text
        or "Connection refused" in text
    )


def _translate(exc: Exception, action: str) -> RegistryError:
    if isinstance(exc, RegistryError):
        return exc
    if isinstance(exc, MlflowException) and exc.error_code == "RESOURCE_DOES_NOT_EXIST":
        return RegistryNotFoundError(f"{action}: {exc.message}")
    if _is_connection_error(exc):
        return RegistryUnavailableError(f"{action}: MLflow is unreachable ({exc})")
    return RegistryError(f"{action}: {exc}")


def _wrap_errors(action: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Translate MLflow/network exceptions into :class:`RegistryError` subclasses."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            except (MlflowException, OSError, RegistryError) as exc:
                raise _translate(exc, action) from exc
            except Exception as exc:
                if _is_connection_error(exc):
                    raise _translate(exc, action) from exc
                raise

        return wrapper

    return decorator


# ------------------------------------------------------------------------ dataclasses
def _derived_status(tags: Mapping[str, str], aliases: Sequence[str]) -> str:
    """A version's status, with the ``champion`` alias as the single source of truth.

    The alias moves atomically in MLflow; the status tag is written in a separate call. Whoever
    holds the alias is the champion, and a version still *tagged* champion without the alias (a
    promotion raced by another process, or a hand edit in the MLflow UI) reads as archived.
    """
    status = tags.get(TAG_STATUS, STATUS_CANDIDATE)
    if CHAMPION in aliases:
        return STATUS_CHAMPION
    if status == STATUS_CHAMPION:
        return STATUS_ARCHIVED
    return status


def _ms_to_datetime(ms: int | None) -> datetime | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000.0, tz=UTC)


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _to_int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


@dataclass
class ModelVersionInfo:
    """A registered model version with the metrics and params of its training run."""

    name: str
    version: int
    run_id: str | None
    aliases: list[str]
    status: str
    tags: dict[str, str]
    metrics: dict[str, float]
    params: dict[str, str]
    created_at: datetime
    description: str | None

    @property
    def is_champion(self) -> bool:
        return CHAMPION in self.aliases

    @property
    def algorithm(self) -> str | None:
        return self.params.get("algorithm") or self.tags.get(TAG_ALGORITHM)

    @property
    def trigger(self) -> str | None:
        return self.tags.get(TAG_TRIGGER)

    @property
    def reason(self) -> str | None:
        return self.tags.get(TAG_REASON)

    @property
    def promoted_at(self) -> datetime | None:
        return _parse_iso(self.tags.get(TAG_PROMOTED_AT))

    @property
    def promoted_by(self) -> str | None:
        return self.tags.get(TAG_PROMOTED_BY)

    @property
    def n_train(self) -> int | None:
        return _to_int(self.params.get("n_train", self.tags.get(TAG_N_TRAIN)))

    @property
    def n_production_rows(self) -> int | None:
        return _to_int(self.params.get("n_production_rows", self.tags.get(TAG_N_PRODUCTION_ROWS)))


@dataclass
class RunInfo:
    """A tracking run (training runs carry ``driftwise.*`` tags)."""

    run_id: str
    run_name: str | None
    experiment_id: str
    status: str
    start_time: datetime | None
    end_time: datetime | None
    metrics: dict[str, float]
    params: dict[str, str]
    tags: dict[str, str]
    experiment_name: str | None = None

    @property
    def duration_s(self) -> float | None:
        if self.start_time is None or self.end_time is None:
            return None
        return (self.end_time - self.start_time).total_seconds()

    @property
    def model_name(self) -> str | None:
        return self.tags.get(TAG_MODEL_NAME)

    @property
    def model_version(self) -> int | None:
        return _to_int(self.tags.get(TAG_MODEL_VERSION))


@dataclass
class _Cache:
    runs: dict[str, Any] = field(default_factory=dict)


def default_experiment_name(model_name: str) -> str:
    """Experiment that holds a model's training runs: ``driftwise/<model_name>``."""
    return f"driftwise/{model_name}"


def _slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "-", text).strip("-") or "experiment"


def _is_server_uri(uri: str) -> bool:
    return urlparse(uri).scheme.lower() in _SERVER_SCHEMES


def _local_path_to_uri(path: str) -> str:
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", path):  # already a URI (file://, s3://, ...)
        return path.rstrip("/")
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved.as_uri()


def _supports(func: Callable[..., Any], parameter: str) -> bool:
    try:
        return parameter in inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins without signatures
        return False


def _pip_requirements() -> list[str]:
    getter = mlflow.sklearn.get_default_pip_requirements
    if _supports(getter, "include_skops"):
        return list(getter(include_skops=True))
    return list(getter())  # pragma: no cover - older MLflow


# ---------------------------------------------------------------------------- client
class RegistryClient:
    """Typed facade over :class:`mlflow.tracking.MlflowClient`.

    ``artifact_root`` is used only for local stores (SQLite / file / direct DB URIs):
    new experiments get ``artifact_location = <artifact_root>/<experiment-slug>``.
    With a tracking *server* the server decides where artifacts go.

    Every public method raises :class:`RegistryError` subclasses instead of raw
    MLflow exceptions. Tip for servers: set ``MLFLOW_HTTP_REQUEST_MAX_RETRIES`` and
    ``MLFLOW_HTTP_REQUEST_TIMEOUT`` to fail fast when MLflow is down.
    """

    def __init__(
        self,
        tracking_uri: str,
        registry_uri: str | None = None,
        artifact_root: str | None = None,
    ) -> None:
        if not tracking_uri:
            raise RegistryError("tracking_uri must be set")
        self.tracking_uri = tracking_uri
        self.registry_uri = registry_uri or tracking_uri
        self.is_remote = _is_server_uri(tracking_uri)
        self.artifact_root = artifact_root
        self._artifact_root_uri: str | None = None
        if not self.is_remote:
            self._prepare_local_store()
        self.client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.registry_uri)

    def __repr__(self) -> str:
        return f"RegistryClient(tracking_uri={self.tracking_uri!r})"

    def model_lock(self, name: str) -> threading.RLock:
        """The process-wide re-entrant lock that serialises alias changes of model ``name``.

        Held by :meth:`promote`, :meth:`rollback` and :meth:`reject`; callers that read the
        current champion before promoting (to emit an event, say) hold it around both steps.
        """
        key = (self.registry_uri, name)
        with _MODEL_LOCKS_GUARD:
            return _MODEL_LOCKS.setdefault(key, threading.RLock())

    # ------------------------------------------------------------------ internals
    def _prepare_local_store(self) -> None:
        for uri in {self.tracking_uri, self.registry_uri}:
            if uri.startswith("sqlite:///"):
                db_path = uri.removeprefix("sqlite:///")
                if db_path and db_path != ":memory:":
                    Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        if self.artifact_root:
            self._artifact_root_uri = _local_path_to_uri(self.artifact_root)

    @contextmanager
    def _fluent(self) -> Iterator[None]:
        """Point MLflow's global (fluent) API at this client's URIs, thread-safely."""
        with _FLUENT_LOCK:
            previous_tracking = mlflow.get_tracking_uri()
            previous_registry = mlflow.get_registry_uri()
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_registry_uri(self.registry_uri)
            try:
                yield
            finally:
                mlflow.set_tracking_uri(previous_tracking)
                mlflow.set_registry_uri(previous_registry)

    def _ensure_experiment(self, name: str) -> str:
        experiment = self.client.get_experiment_by_name(name)
        if experiment is not None:
            if experiment.lifecycle_stage == "deleted":
                self.client.restore_experiment(experiment.experiment_id)
            return str(experiment.experiment_id)
        location = None
        if self._artifact_root_uri is not None:
            location = f"{self._artifact_root_uri}/{_slug(name)}"
        try:
            return str(self.client.create_experiment(name, artifact_location=location))
        except MlflowException:
            # A concurrent worker may have created it first.
            experiment = self.client.get_experiment_by_name(name)
            if experiment is None:
                raise
            return str(experiment.experiment_id)

    def _get_run_cached(self, run_id: str | None, cache: _Cache) -> Any | None:
        if not run_id:
            return None
        if run_id not in cache.runs:
            try:
                cache.runs[run_id] = self.client.get_run(run_id)
            except MlflowException as exc:
                if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                cache.runs[run_id] = None
        return cache.runs[run_id]

    def _to_version_info(
        self, mv: Any, aliases: list[str] | None = None, cache: _Cache | None = None
    ) -> ModelVersionInfo:
        cache = cache or _Cache()
        run = self._get_run_cached(mv.run_id, cache)
        tags = {str(k): str(v) for k, v in (mv.tags or {}).items()}
        alias_list = sorted(aliases if aliases is not None else list(mv.aliases or []))
        return ModelVersionInfo(
            name=str(mv.name),
            version=int(mv.version),
            run_id=mv.run_id or None,
            aliases=alias_list,
            status=_derived_status(tags, alias_list),
            tags=tags,
            metrics=dict(run.data.metrics) if run is not None else {},
            params=dict(run.data.params) if run is not None else {},
            created_at=_ms_to_datetime(mv.creation_timestamp) or datetime.now(tz=UTC),
            description=mv.description or None,
        )

    def _to_run_info(self, run: Any, experiment_names: Mapping[str, str] | None = None) -> RunInfo:
        info = run.info
        experiment_id = str(info.experiment_id)
        name = (experiment_names or {}).get(experiment_id)
        if name is None and experiment_names is None:
            experiment = self.client.get_experiment(experiment_id)
            name = experiment.name if experiment is not None else None
        return RunInfo(
            run_id=str(info.run_id),
            run_name=info.run_name or None,
            experiment_id=experiment_id,
            status=str(info.status),
            start_time=_ms_to_datetime(info.start_time),
            end_time=_ms_to_datetime(info.end_time),
            metrics=dict(run.data.metrics),
            params=dict(run.data.params),
            tags=dict(run.data.tags),
            experiment_name=name,
        )

    def _set_version_tags(self, name: str, version: int, tags: Mapping[str, str]) -> None:
        for key, value in tags.items():
            self.client.set_model_version_tag(name, str(version), key, str(value))

    def _alias_version(self, name: str, alias: str) -> int | None:
        try:
            aliases = self.client.get_registered_model(name).aliases or {}
        except MlflowException as exc:
            if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        value = aliases.get(alias)
        return int(value) if value is not None else None

    # --------------------------------------------------------------------- health
    @_wrap_errors("ping MLflow")
    def ping(self) -> float:
        """Round-trip latency to MLflow in milliseconds; raises when unreachable."""
        start = time.perf_counter()
        if self.is_remote and urlparse(self.tracking_uri).scheme in {"http", "https"}:
            url = self.tracking_uri.rstrip("/") + "/health"
            # The scheme was checked just above (http/https only), so no file:// or custom schemes.
            request = urllib.request.Request(url, method="GET")  # noqa: S310  # nosec B310
            with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310  # nosec B310
                if response.status != 200:  # pragma: no cover - server-side failure
                    raise RegistryUnavailableError(
                        f"MLflow health check returned {response.status}"
                    )
        else:
            self.client.search_experiments(max_results=1)
        return (time.perf_counter() - start) * 1000.0

    # ------------------------------------------------------------------- training
    @_wrap_errors("log training run")
    def log_training_run(
        self,
        model_name: str,
        result: TrainResult,
        schema: DatasetSchema,
        *,
        experiment_name: str | None = None,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
        dataset_info: Mapping[str, Any] | None = None,
    ) -> ModelVersionInfo:
        """Log a training run and register it as a new ``candidate`` version.

        Logs params, metrics (plus the boosting loss curve when available),
        ``confusion_matrix.json``, ``feature_importance.json``, ``schema.json``,
        optional ``dataset.json``, and the model with a signature and input example.
        The new version is tagged ``candidate`` and the ``challenger`` alias points
        at it. Run tags ``driftwise.model_name`` and ``driftwise.trigger`` link runs to
        models; ``tags`` (e.g. ``{"driftwise.trigger": "drift"}`` or
        ``{"trigger": "drift"}``) are copied onto both the run and the version.
        """
        user_tags = {str(k): str(v) for k, v in (tags or {}).items()}
        trigger = user_tags.get(TAG_TRIGGER) or user_tags.get("trigger") or "manual"
        algorithm = result.algorithm or "unknown"
        experiment_id = self._ensure_experiment(
            experiment_name or default_experiment_name(model_name)
        )
        stamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
        run_tags = {
            **user_tags,
            TAG_MODEL_NAME: model_name,
            TAG_TRIGGER: trigger,
            TAG_ALGORITHM: algorithm,
        }
        features = schema.feature_names
        input_example = result.train_df[features].head(5).astype("float64")
        signature = infer_signature(input_example, result.model.predict(input_example))

        with (
            self._fluent(),
            mlflow.start_run(
                experiment_id=experiment_id,
                run_name=run_name or f"{model_name}-{algorithm}-{stamp}",
                tags=run_tags,
            ) as run,
        ):
            run_id = run.info.run_id
            mlflow.log_params({k: _param_value(v) for k, v in result.params.items()})
            if dataset_info:
                mlflow.log_params(
                    {
                        f"dataset.{k}": _param_value(v)
                        for k, v in dataset_info.items()
                        if isinstance(v, str | int | float | bool) or v is None
                    }
                )
                mlflow.log_dict(_json_ready(dict(dataset_info)), DATASET_ARTIFACT)
            mlflow.log_metrics(
                {k: float(v) for k, v in result.metrics.items() if v == v}  # drop NaN
            )
            self._log_loss_curve(run_id, result)
            mlflow.log_dict(
                {"class_names": list(result.class_names), "matrix": result.confusion_matrix},
                CONFUSION_MATRIX_ARTIFACT,
            )
            mlflow.log_dict(dict(result.feature_importance), FEATURE_IMPORTANCE_ARTIFACT)
            mlflow.log_dict(schema.to_dict(), SCHEMA_ARTIFACT)
            model_info = mlflow.sklearn.log_model(
                result.model,
                **self._log_model_kwargs(model_name, signature, input_example),
            )
            version = model_info.registered_model_version
            if version is None:  # pragma: no cover - registration is synchronous here
                raise RegistryError(f"MLflow did not register a version for {model_name!r}")
            mlflow.set_tag(TAG_MODEL_VERSION, str(version))

        version_tags = {
            **user_tags,
            TAG_STATUS: STATUS_CANDIDATE,
            TAG_TRIGGER: trigger,
            TAG_ALGORITHM: algorithm,
            TAG_N_TRAIN: str(result.n_train),
            TAG_N_PRODUCTION_ROWS: str(result.n_production_rows),
        }
        self._set_version_tags(model_name, int(version), version_tags)
        self.client.update_model_version(model_name, str(version), description=_describe(result))
        self.client.set_registered_model_alias(model_name, CHALLENGER, str(version))
        logger.info("registered %s v%s (run %s)", model_name, version, run_id)
        return self.get_version(model_name, int(version))

    # ------------------------------------------------------------------- tuning
    @_wrap_errors("start a tuning run")
    def start_run(
        self,
        model_name: str,
        *,
        run_name: str,
        tags: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        """Open a run in the model's experiment without a model (tuning parents and trials).

        ``parent_run_id`` nests the run under another one in MLflow's UI. Close it with
        :meth:`finish_run`. Uses the client API only, so it is safe from several threads.
        """
        experiment_id = self._ensure_experiment(default_experiment_name(model_name))
        run_tags = {str(k): str(v) for k, v in (tags or {}).items()}
        run_tags[TAG_MODEL_NAME] = model_name
        if parent_run_id:
            run_tags[TAG_PARENT_RUN] = parent_run_id
        run = self.client.create_run(experiment_id, run_name=run_name, tags=run_tags)
        if params:
            self.client.log_batch(
                run.info.run_id,
                params=[MlflowParam(str(k), _param_value(v)) for k, v in params.items()],
            )
        return str(run.info.run_id)

    @_wrap_errors("finish a tuning run")
    def finish_run(
        self,
        run_id: str,
        *,
        status: str = "FINISHED",
        metrics: Mapping[str, float] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        """Log final metrics and tags on a run from :meth:`start_run` and close it."""
        now = int(time.time() * 1000)
        self.client.log_batch(
            run_id,
            metrics=[
                Metric(key=str(k), value=float(v), timestamp=now, step=0)
                for k, v in (metrics or {}).items()
                if v == v  # drop NaN
            ],
            tags=[RunTag(str(k), str(v)) for k, v in (tags or {}).items()],
        )
        self.client.set_terminated(run_id, status=status)

    def _log_model_kwargs(
        self, model_name: str, signature: Any, input_example: pd.DataFrame
    ) -> dict[str, Any]:
        log_model = mlflow.sklearn.log_model
        kwargs: dict[str, Any] = {
            "signature": signature,
            "input_example": input_example,
            "registered_model_name": model_name,
            "pip_requirements": _pip_requirements(),
        }
        if _supports(log_model, "name"):
            kwargs["name"] = MODEL_ARTIFACT_NAME
        else:  # pragma: no cover - MLflow < 3
            kwargs["artifact_path"] = MODEL_ARTIFACT_NAME
        if _supports(log_model, "serialization_format"):
            kwargs["serialization_format"] = SKOPS_FORMAT  # never pickle (see load_model)
        if _supports(log_model, "skops_trusted_types"):
            kwargs["skops_trusted_types"] = SKOPS_TRUSTED_TYPES
        return kwargs

    def _log_loss_curve(self, run_id: str, result: TrainResult) -> None:
        """Log the per-stage training loss of boosting models as metric history."""
        estimator = result.model.steps[-1][1]
        curve = getattr(estimator, "train_score_", None)
        if curve is None:
            return
        now = int(time.time() * 1000)
        metrics = [
            Metric(key="train_loss", value=float(v), timestamp=now, step=i)
            for i, v in enumerate(curve)
        ]
        for start in range(0, len(metrics), 1000):
            self.client.log_batch(run_id, metrics=metrics[start : start + 1000])

    # ------------------------------------------------------------------- registry
    @_wrap_errors("list registered models")
    def list_registered_models(self) -> list[str]:
        """Names of all registered models, sorted."""
        names: list[str] = []
        token: str | None = None
        while True:
            page = self.client.search_registered_models(max_results=1000, page_token=token)
            names.extend(m.name for m in page)
            token = page.token
            if not token:
                return sorted(names)

    @_wrap_errors("list model versions")
    def list_versions(self, name: str) -> list[ModelVersionInfo]:
        """All versions of a model, newest first, with metrics and params from their runs."""
        registered = self.client.get_registered_model(name)
        by_version: dict[int, list[str]] = {}
        for alias, version in (registered.aliases or {}).items():
            by_version.setdefault(int(version), []).append(alias)
        versions = self.client.search_model_versions(f"name = '{_escape(name)}'")
        cache = _Cache()
        infos = [
            self._to_version_info(mv, by_version.get(int(mv.version), []), cache) for mv in versions
        ]
        return sorted(infos, key=lambda v: v.version, reverse=True)

    @_wrap_errors("get model version")
    def get_version(self, name: str, version: int) -> ModelVersionInfo:
        return self._to_version_info(self.client.get_model_version(name, str(version)))

    @_wrap_errors("get model alias")
    def get_alias(self, name: str, alias: str) -> ModelVersionInfo | None:
        """The version an alias points at, or ``None`` if the alias or model is unset."""
        version = self._alias_version(name, alias)
        return None if version is None else self.get_version(name, version)

    @_wrap_errors("promote model version")
    def promote(self, name: str, version: int, *, actor: str, reason: str) -> ModelVersionInfo:
        """Make ``version`` the champion.

        The previous champion is tagged ``archived`` and receives the ``previous``
        alias; ``challenger`` is cleared if it pointed at ``version``. Promoting the
        current champion again changes nothing (idempotent).
        """
        with self.model_lock(name):
            return self._promote_locked(name, version, actor=actor, reason=reason)

    def _promote_locked(
        self, name: str, version: int, *, actor: str, reason: str
    ) -> ModelVersionInfo:
        target = self.client.get_model_version(name, str(version))  # raises if missing
        current = self._alias_version(name, CHAMPION)
        if current == int(version):
            if (target.tags or {}).get(TAG_STATUS) != STATUS_CHAMPION:
                self._set_version_tags(name, version, {TAG_STATUS: STATUS_CHAMPION})
            self._clear_alias_if(name, CHALLENGER, int(version))
            return self.get_version(name, version)

        if current is not None:
            self._set_version_tags(name, current, {TAG_STATUS: STATUS_ARCHIVED})
            self.client.set_registered_model_alias(name, PREVIOUS, str(current))
        else:
            # No champion (e.g. its alias was removed by hand): "previous" cannot point
            # at the version that becomes champion.
            self._clear_alias_if(name, PREVIOUS, int(version))
        self.client.set_registered_model_alias(name, CHAMPION, str(version))
        self._set_version_tags(
            name,
            version,
            {
                TAG_STATUS: STATUS_CHAMPION,
                TAG_REASON: reason,
                TAG_PROMOTED_AT: datetime.now(tz=UTC).isoformat(),
                TAG_PROMOTED_BY: actor,
            },
        )
        self._clear_alias_if(name, CHALLENGER, int(version))
        logger.info("promoted %s v%s (was v%s) by %s", name, version, current, actor)
        return self.get_version(name, version)

    @_wrap_errors("roll back model")
    def rollback(
        self, name: str, *, actor: str, reason: str = "rollback", version: int | None = None
    ) -> ModelVersionInfo:
        """Promote ``version`` (default: the version holding the ``previous`` alias).

        ``previous`` always names the champion that was replaced last, so two rollbacks in a row
        swap the two versions back and forth rather than walking further back in history.
        """
        with self.model_lock(name):
            if version is None:
                version = self._alias_version(name, PREVIOUS)
                if version is None:
                    raise RegistryError(f"{name} has no 'previous' version to roll back to")
            return self.promote(name, version, actor=actor, reason=reason)

    @_wrap_errors("reject model version")
    def reject(self, name: str, version: int, *, reason: str) -> ModelVersionInfo:
        """Mark a candidate ``rejected`` and clear ``challenger`` if it points at it."""
        with self.model_lock(name):
            self.client.get_model_version(name, str(version))  # raises if missing
            if self._alias_version(name, CHAMPION) == int(version):
                raise RegistryError(
                    f"{name} v{version} is the champion; promote another version before "
                    "rejecting it"
                )
            self._set_version_tags(
                name,
                version,
                {
                    TAG_STATUS: STATUS_REJECTED,
                    TAG_REASON: reason,
                    TAG_REJECTED_AT: datetime.now(tz=UTC).isoformat(),
                },
            )
            self._clear_alias_if(name, CHALLENGER, int(version))
            return self.get_version(name, version)

    def _clear_alias_if(self, name: str, alias: str, version: int) -> None:
        if self._alias_version(name, alias) == version:
            self.client.delete_registered_model_alias(name, alias)

    @_wrap_errors("load model")
    def load_model(self, name: str, ref: str | int = CHAMPION) -> Any:
        """Load a version as a scikit-learn model (supports ``predict_proba``).

        ``ref`` is a version number (``3`` or ``"3"``) or an alias (``"champion"``). Only skops
        artifacts are deserialized, with Driftwise's own allow-list
        (:func:`load_trusted_sklearn_model`); anything else raises :class:`UntrustedModelError`.
        """
        ref_text = str(ref)
        uri = f"models:/{name}/{ref_text}" if ref_text.isdigit() else f"models:/{name}@{ref_text}"
        with tempfile.TemporaryDirectory(prefix="driftwise-model-") as tmp:
            with self._fluent():
                local = mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp)
            return load_trusted_sklearn_model(Path(local))

    @_wrap_errors("get version artifacts")
    def get_version_artifacts(self, name: str, version: int) -> dict[str, Any]:
        """Confusion matrix, class names, feature importance and schema of a version."""
        info = self.get_version(name, version)
        empty: dict[str, Any] = {
            "confusion_matrix": None,
            "class_names": None,
            "feature_importance": None,
            "schema": None,
        }
        if info.run_id is None:
            return empty
        matrix = self.get_run_artifact_json(info.run_id, CONFUSION_MATRIX_ARTIFACT) or {}
        schema = self.get_run_artifact_json(info.run_id, SCHEMA_ARTIFACT)
        return {
            "confusion_matrix": matrix.get("matrix"),
            "class_names": matrix.get("class_names")
            or (schema.get("class_names") if isinstance(schema, dict) else None),
            "feature_importance": self.get_run_artifact_json(
                info.run_id, FEATURE_IMPORTANCE_ARTIFACT
            ),
            "schema": schema,
        }

    @_wrap_errors("get version schema")
    def get_version_schema(self, name: str, version: int) -> DatasetSchema | None:
        """The :class:`DatasetSchema` a version was trained with (from ``schema.json``)."""
        info = self.get_version(name, version)
        data = self.get_run_artifact_json(info.run_id, SCHEMA_ARTIFACT) if info.run_id else None
        return DatasetSchema.from_dict(data) if isinstance(data, dict) else None

    # ---------------------------------------------------------------- experiments
    @_wrap_errors("read run artifact")
    def get_run_artifact_json(self, run_id: str, path: str) -> Any | None:
        """Download and parse a JSON artifact; ``None`` if it does not exist."""
        folder = str(Path(path).parent).replace("\\", "/")
        listed = {
            f.path for f in self.client.list_artifacts(run_id, None if folder == "." else folder)
        }
        if path not in listed:
            return None
        with tempfile.TemporaryDirectory(prefix="driftwise-") as tmp:
            local = self.client.download_artifacts(run_id, path, tmp)
            return json.loads(Path(local).read_text(encoding="utf-8"))

    @_wrap_errors("list run artifacts")
    def list_run_artifacts(self, run_id: str) -> list[str]:
        """Every artifact file path of a run, recursively, sorted."""
        files: list[str] = []
        pending: list[str | None] = [None]
        while pending:
            for item in self.client.list_artifacts(run_id, pending.pop()):
                if item.is_dir:
                    pending.append(item.path)
                else:
                    files.append(item.path)
        return sorted(files)

    def _experiments(self) -> list[Any]:
        experiments: list[Any] = []
        token: str | None = None
        while True:
            page = self.client.search_experiments(max_results=1000, page_token=token)
            experiments.extend(page)
            token = page.token
            if not token:
                return experiments

    def _search_runs(
        self, experiment_ids: list[str], max_results: int, filter_string: str = ""
    ) -> list[Any]:
        if not experiment_ids:
            return []
        return list(
            self.client.search_runs(
                experiment_ids=experiment_ids,
                filter_string=filter_string,
                order_by=["attributes.start_time DESC"],
                max_results=max_results,
            )
        )

    @_wrap_errors("list experiments")
    def list_experiments(self) -> list[dict[str, Any]]:
        """``[{id, name, n_runs, last_run_at, artifact_location, tags}]``, newest activity first.

        The empty MLflow ``Default`` experiment is hidden.
        """
        experiments = self._experiments()
        runs = self._search_runs([e.experiment_id for e in experiments], 50_000)
        counts: dict[str, int] = {}
        last: dict[str, datetime] = {}
        for run in runs:
            eid = str(run.info.experiment_id)
            counts[eid] = counts.get(eid, 0) + 1
            started = _ms_to_datetime(run.info.start_time)
            if started is not None and (eid not in last or started > last[eid]):
                last[eid] = started
        rows = [
            {
                "id": str(e.experiment_id),
                "name": e.name,
                "n_runs": counts.get(str(e.experiment_id), 0),
                "last_run_at": last.get(str(e.experiment_id)),
                "artifact_location": e.artifact_location,
                "tags": dict(e.tags or {}),
            }
            for e in experiments
            if not (e.name == "Default" and counts.get(str(e.experiment_id), 0) == 0)
        ]
        epoch = datetime.min.replace(tzinfo=UTC)
        return sorted(rows, key=lambda r: (r["last_run_at"] or epoch, r["name"]), reverse=True)

    @_wrap_errors("list runs")
    def list_runs(
        self,
        *,
        experiment_names: Sequence[str] | None = None,
        max_results: int = 100,
        model_name: str | None = None,
    ) -> list[RunInfo]:
        """Runs newest first, optionally limited to experiments and/or one model."""
        experiments = self._experiments()
        if experiment_names is not None:
            wanted = set(experiment_names)
            experiments = [e for e in experiments if e.name in wanted]
        names = {str(e.experiment_id): e.name for e in experiments}
        filter_string = f"tags.`{TAG_MODEL_NAME}` = '{_escape(model_name)}'" if model_name else ""
        runs = self._search_runs(list(names), max_results, filter_string)
        return [self._to_run_info(run, names) for run in runs]

    @_wrap_errors("get run")
    def get_run(self, run_id: str) -> RunInfo:
        return self._to_run_info(self.client.get_run(run_id))

    @_wrap_errors("get metric history")
    def get_metric_history(self, run_id: str, key: str) -> list[dict[str, Any]]:
        """``[{step, value, timestamp}]`` ordered by step."""
        history = self.client.get_metric_history(run_id, key)
        points = [
            {
                "step": int(m.step),
                "value": float(m.value),
                "timestamp": _ms_to_datetime(m.timestamp),
            }
            for m in history
        ]
        return sorted(
            points, key=lambda p: (p["step"], p["timestamp"] or datetime.min.replace(tzinfo=UTC))
        )


# ---------------------------------------------------------------------------- helpers
def _escape(value: str) -> str:
    return value.replace("'", "\\'")


def _param_value(value: Any) -> str:
    text = "None" if value is None else str(value)
    return text[:6000]


def _json_ready(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _describe(result: TrainResult) -> str:
    label = ALGORITHM_LABELS.get(result.algorithm, result.algorithm)  # type: ignore[call-overload]
    parts = [f"{label} trained on {result.n_train} rows"]
    if result.n_production_rows:
        parts.append(f"({result.n_production_rows} from production)")
    accuracy = result.metrics.get("accuracy")
    text = " ".join(parts)
    if accuracy is not None:
        text += f"; test accuracy {accuracy:.3f}"
    return text + "."
