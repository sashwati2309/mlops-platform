# Driftwise — Technical Specification (v1.0)

> Status: **Accepted** · Owner: platform team · Last updated: 2026-12-20
>
> This document is the single source of truth for every contributor (human or agent)
> building Driftwise v1.0. Every interface below is a **contract**: if you need to change
> one, update this file in the same commit and note it in `docs/HANDOFF.md`.

Driftwise is the product name for this repository (`mlops-platform`). The name lives in
one setting (`DRIFTWISE_APP_NAME` / `APP_NAME` in the frontend) so it can be rebranded in
one line.

**Tagline:** *Self-healing MLOps — train, ship, monitor and retrain models on autopilot.*

---

## 1. Goals and non-goals

### Goals
1. A closed-loop ML lifecycle that actually works end to end:
   train → register → evaluate → promote (gated) → serve → log predictions →
   collect ground truth → detect drift → retrain **on production data** → re-evaluate → promote.
2. A product-grade control-plane API (FastAPI) with auth, RBAC, API keys, audit log.
3. An exceptionally polished web console (React + TypeScript) with dark/light themes.
4. One-command local setup on Windows, macOS and Linux (`docker compose up`), plus a
   no-Docker dev mode (SQLite + local MLflow store).
5. Thorough automated tests (unit, integration, end-to-end) with coverage in CI.
6. Complete documentation: setup guide, user guide, API reference, architecture, use cases.

### Non-goals (v1.0)
- Distributed training, GPUs, Kubernetes operators (documented as roadmap items).
- Non-tabular models (images/text). The core is written so other tasks can be added later.
- Multi-tenant SaaS billing.

---

## 2. Repository layout

```text
.
├── backend/                       # Python package "driftwise" (control plane + ML core)
│   ├── pyproject.toml
│   ├── alembic.ini
│   ├── alembic/                   # DB migrations
│   ├── src/driftwise/
│   │   ├── __init__.py            # __version__
│   │   ├── config.py              # Settings (pydantic-settings, env prefix DRIFTWISE_)
│   │   ├── logging.py             # structured logging setup
│   │   ├── cli.py                 # Typer CLI entrypoint `driftwise`
│   │   ├── core/                  # Pure ML library — NO web/DB imports
│   │   │   ├── schema.py
│   │   │   ├── datasets.py
│   │   │   ├── training.py
│   │   │   ├── evaluation.py
│   │   │   ├── drift.py
│   │   │   ├── promotion.py
│   │   │   ├── registry.py        # MLflow wrapper (aliases, not stages)
│   │   │   └── simulate.py        # synthetic traffic with controllable drift
│   │   ├── db/                    # SQLAlchemy 2.0 models + session
│   │   ├── services/              # business logic (uses core + db)
│   │   ├── api/                   # FastAPI app, routers, schemas, deps, security
│   │   └── worker/                # job runner + scheduler
│   └── tests/
│       ├── unit/
│       ├── integration/
│       └── conftest.py
├── frontend/                      # Vite + React + TypeScript web console
├── docker/                        # Dockerfiles + nginx + init scripts
├── docker-compose.yml             # Full stack
├── scripts/                       # dev.sh / dev.ps1 / helpers (Windows parity)
├── docs/                          # All documentation
├── .github/                       # CI workflows, templates
├── Makefile
└── README.md
```

The legacy `src/` tree (scripts per concern) is replaced by `backend/src/driftwise`.
Each legacy behaviour is preserved or improved (see `docs/ROADMAP.md` §Phase 1 mapping).

---

## 3. Runtime architecture

```mermaid
flowchart LR
  subgraph Client
    UI[Web console<br/>React + TS]
    SDK[curl / SDK / CI]
  end
  subgraph Control plane
    API[driftwise api<br/>FastAPI]
    W[driftwise worker<br/>jobs + scheduler]
  end
  subgraph State
    PG[(Postgres<br/>app DB + MLflow DB)]
    MLF[MLflow server<br/>tracking + registry]
    S3[(Object store<br/>RustFS, S3 API)]
  end
  UI -- /api/v1 --> API
  SDK -- X-API-Key --> API
  API <--> PG
  W <--> PG
  API <--> MLF
  W <--> MLF
  MLF <--> PG
  MLF <--> S3
```

| Service | Image | Port (host) | Notes |
|---|---|---|---|
| `web` | `docker/frontend.Dockerfile` (nginx) | 3000 | Serves SPA, proxies `/api` and `/healthz` to `api` |
| `api` | `docker/backend.Dockerfile` | 8000 | `driftwise api` |
| `worker` | same image | — | `driftwise worker` |
| `mlflow` | `docker/mlflow.Dockerfile` | 5000 | MLflow 3.x server, Postgres backend, S3 artifacts |
| `postgres` | `postgres:16-alpine` | internal | Databases `driftwise` and `mlflow` |
| `objectstore` | `rustfs/rustfs` (pinned; any S3-compatible image via `DRIFTWISE_OBJECT_STORE_IMAGE`) | 9000 / 9001 | S3 API / web console; bucket created by `objectstore-init` |
| `objectstore-init` | `docker/mlflow.Dockerfile` (boto3) | — | Creates `mlflow-artifacts` bucket, then exits |
| `seed` (profile `demo`) | backend image | — | `driftwise seed --demo` |
| `simulator` (profile `demo`) | backend image | — | `driftwise simulate --forever` |
| `notebooks` (profile `notebooks`) | `docker/notebooks.Dockerfile` | 8888 (on `DRIFTWISE_NOTEBOOK_BIND_ADDRESS`, `127.0.0.1`) | JupyterLab with the Python client, MLflow and scikit-learn; never without a token or password (`docker/notebooks/start.py`); no database or storage credentials, calls `api` with an API key and `mlflow` over HTTP; no capabilities |
| `mcp` (profile `mcp`) | `docker/mcp.Dockerfile` | 8090 | `driftwise-mcp --http`: read-only MCP server, calls `api` with the caller's API key; read-only file system, no capabilities |

Dev mode without Docker: `DRIFTWISE_DATABASE_URL=sqlite:///./.driftwise/app.db`,
`DRIFTWISE_MLFLOW_TRACKING_URI=sqlite:///./.driftwise/mlflow.db`,
`DRIFTWISE_MLFLOW_ARTIFACT_ROOT=./.driftwise/mlartifacts`, `DRIFTWISE_RUN_WORKER_IN_PROCESS=true`.
`driftwise dev` starts the API with an in-process worker using exactly those defaults.

---

## 4. Configuration (`driftwise.config.Settings`)

All env vars use prefix `DRIFTWISE_`. Defaults target local dev.

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `Driftwise` | Branding |
| `ENVIRONMENT` | `development` | `development` / `production` / `test` |
| `DATABASE_URL` | `sqlite:///./.driftwise/app.db` | SQLAlchemy URL |
| `MLFLOW_TRACKING_URI` | `sqlite:///./.driftwise/mlflow.db` | |
| `MLFLOW_REGISTRY_URI` | = tracking URI | |
| `MLFLOW_ARTIFACT_ROOT` | `./.driftwise/mlartifacts` | Used only when tracking URI is a local sqlite/file store |
| `MLFLOW_UI_URL` | `http://localhost:5000` | Link shown in UI |
| `OBJECT_STORE_CONSOLE_URL` | `http://localhost:9001/rustfs/console/` | Link shown in UI (deprecated alias: `MINIO_CONSOLE_URL`) |
| `DATA_DIR` | `./.driftwise/data` | Uploaded datasets, reference CSVs, batch files |
| `BATCH_RETENTION_DAYS` | `7` | Days until the files of batch predictions are deleted |
| `SHADOW_WORKERS` | `2` | Background threads per API process that score shadow tests |
| `SHADOW_QUEUE_SIZE` | `200` | Sampled requests waiting for them; more are dropped and counted |
| `SHADOW_REFRESH_SECONDS` | `5.0` | How often a process re-reads which shadow test runs |
| `SECRET_KEY` | random per process in dev; **required** in production | JWT signing |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `720` | |
| `ADMIN_EMAIL` | `admin@driftwise.dev` | Bootstrap admin (created if no users exist) |
| `ADMIN_PASSWORD` | `driftwise` in dev; **required** in production | |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated |
| `RUN_WORKER_IN_PROCESS` | `false` | Start worker thread inside API process |
| `WORKER_POLL_SECONDS` | `2.0` | |
| `SCHEDULER_TICK_SECONDS` | `30` | |
| `MODEL_CACHE_TTL_SECONDS` | `15` | How often serving re-resolves the champion alias |
| `DEMO_MODE` | `false` | Shows demo banner; seed creates demo users/models |
| `LOG_LEVEL` | `INFO` | |
| `LOG_JSON` | `false` | JSON logs in containers |

Standard MLflow/S3 vars (`MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, ...) are passed through untouched.

---

## 5. ML core contract (`driftwise.core`)

`core` imports only numpy, pandas, scipy, scikit-learn, mlflow. It must never import
`driftwise.db`, `driftwise.api`, or FastAPI. All public functions are typed and documented.

### 5.1 `core/schema.py`
```python
class SchemaError(ValueError): ...

@dataclass(frozen=True)
class FeatureSpec:
    name: str                       # snake_case column name
    dtype: Literal["numeric"] = "numeric"
    description: str = ""
    unit: str = ""

@dataclass(frozen=True)
class DatasetSchema:
    features: tuple[FeatureSpec, ...]
    target: str                     # target column name, e.g. "species"
    class_names: tuple[str, ...]    # index i == encoded label i
    task: Literal["classification"] = "classification"

    @property
    def feature_names(self) -> list[str]: ...
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, data: dict) -> "DatasetSchema": ...
    def validate_frame(self, df: pd.DataFrame, *, require_target: bool = False) -> pd.DataFrame:
        """Return a copy with columns ordered [features..., target?], numeric-coerced.
        Raises SchemaError listing missing/non-numeric columns. Extra columns dropped."""
    def encode_labels(self, labels: Iterable[str | int]) -> np.ndarray: ...   # class name or index -> index
    def decode_labels(self, idx: Iterable[int]) -> list[str]: ...
```

### 5.2 `core/datasets.py`
```python
BUILTIN_DATASETS: dict[str, str]   # name -> human title: iris, wine, breast_cancer

def load_builtin(name: str) -> tuple[pd.DataFrame, DatasetSchema]:
    """sklearn dataset as a DataFrame with snake_case feature columns and an integer target column.
    Feature descriptions/units filled in (e.g. sepal_length, unit 'cm'). Raises KeyError."""

def split(df, schema, *, test_size=0.2, seed=42) -> tuple[pd.DataFrame, pd.DataFrame]:  # stratified

def build_training_frame(reference: pd.DataFrame, feedback: pd.DataFrame | None, schema: DatasetSchema,
                         *, max_feedback_fraction: float = 0.7) -> pd.DataFrame:
    """Merge the reference training data with labeled production rows (feedback).
    feedback has feature columns + target column (already encoded or class names).
    If feedback outweighs max_feedback_fraction of the result, the oldest feedback rows are kept
    out; documented and returned frame has a boolean column '_source' = 'reference'|'production'."""

def profile(df: pd.DataFrame, schema: DatasetSchema) -> dict:
    """{'n_rows', 'n_cols', 'features': {name: {mean,std,min,p25,p50,p75,max,missing,histogram:{bin_edges,counts}}},
        'target': {class_name: count} | None}"""
```

### 5.3 `core/training.py` and `core/evaluation.py`
```python
Algorithm = Literal["random_forest", "gradient_boosting", "logistic_regression"]
DEFAULT_HYPERPARAMS: dict[Algorithm, dict]

@dataclass
class TrainConfig:
    algorithm: Algorithm = "random_forest"
    hyperparams: dict = field(default_factory=dict)   # merged over DEFAULT_HYPERPARAMS
    test_size: float = 0.2
    seed: int = 42

@dataclass
class TrainResult:
    model: sklearn.pipeline.Pipeline      # StandardScaler (if needed) + estimator
    metrics: dict[str, float]             # see evaluate()
    params: dict[str, Any]                # algorithm + resolved hyperparams + data sizes
    confusion_matrix: list[list[int]]
    class_names: list[str]
    feature_importance: dict[str, float]  # normalised to sum 1 (abs coef for linear)
    n_train: int
    n_test: int
    n_production_rows: int                # rows with _source == 'production' used in training
    train_df: pd.DataFrame
    test_df: pd.DataFrame

def train(df: pd.DataFrame, schema: DatasetSchema, config: TrainConfig = TrainConfig()) -> TrainResult

def evaluate(model, df: pd.DataFrame, schema: DatasetSchema) -> dict[str, float]:
    """accuracy, f1_macro, precision_macro, recall_macro, log_loss, roc_auc_ovr (when predict_proba)."""
```
Training must be deterministic for a fixed seed.

### 5.4 `core/drift.py`
```python
@dataclass(frozen=True)
class DriftThresholds:
    ks_pvalue: float = 0.05     # feature drifts if KS p-value < ks_pvalue AND psi >= psi_min_for_ks
    psi: float = 0.2            # feature drifts if PSI >= psi
    psi_min_for_ks: float = 0.1 # guards against KS over-sensitivity on large samples
    drift_share: float = 0.5    # dataset drifts if share of drifted features >= drift_share

@dataclass
class FeatureDrift:
    feature: str
    ks_statistic: float
    p_value: float
    psi: float
    js_distance: float
    drifted: bool
    reference_stats: dict[str, float]   # mean,std,min,p25,p50,p75,max
    current_stats: dict[str, float]
    histogram: dict                     # {'bin_edges': [...], 'reference': [...], 'current': [...]} (proportions)

@dataclass
class DriftResult:
    dataset_drift: bool
    drift_share: float
    n_drifted: int
    n_features: int
    n_reference: int
    n_current: int
    features: list[FeatureDrift]
    prediction_drift: FeatureDrift | None   # on predicted class distribution, if provided
    def to_dict(self) -> dict: ...           # JSON-safe (no NaN/inf)

def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float     # quantile bins from reference, eps-smoothed
def js_distance(reference, current, bins=10) -> float
def compute_drift(reference: pd.DataFrame, current: pd.DataFrame, schema: DatasetSchema,
                  thresholds: DriftThresholds = DriftThresholds(),
                  reference_predictions: Sequence[int] | None = None,
                  current_predictions: Sequence[int] | None = None) -> DriftResult
```
Raises `ValueError` if `current` has fewer than 2 rows. Evidently is **not** a hard dependency;
`driftwise.core.drift.export_evidently_html(...)` may exist behind an optional extra `[evidently]`.

### 5.5 `core/promotion.py`
```python
@dataclass(frozen=True)
class PromotionPolicy:
    metric: str = "accuracy"
    min_delta: float = 0.005
    higher_is_better: bool = True
    min_metric: float | None = None     # absolute floor; candidate below it is always rejected

@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reason: str          # machine code: no_champion | beats_champion | below_floor | did_not_beat_champion | metric_missing
    message: str         # human sentence
    metric: str
    candidate_value: float | None
    champion_value: float | None
    delta: float | None

def decide(candidate_metrics: Mapping[str, float], champion_metrics: Mapping[str, float] | None,
           policy: PromotionPolicy = PromotionPolicy()) -> PromotionDecision
```

### 5.6 `core/registry.py` (MLflow wrapper — aliases, never stages)
```python
CHAMPION = "champion"; CHALLENGER = "challenger"
TAG_STATUS = "driftwise.status"        # candidate | champion | archived | rejected
TAG_REASON = "driftwise.reason"; TAG_PROMOTED_AT = "driftwise.promoted_at"; TAG_PROMOTED_BY = "driftwise.promoted_by"

@dataclass
class ModelVersionInfo:
    name: str; version: int; run_id: str | None; aliases: list[str]; status: str
    tags: dict[str, str]; metrics: dict[str, float]; params: dict[str, str]
    created_at: datetime; description: str | None

@dataclass
class RunInfo:
    run_id: str; run_name: str | None; experiment_id: str; status: str
    start_time: datetime | None; end_time: datetime | None
    metrics: dict[str, float]; params: dict[str, str]; tags: dict[str, str]

class RegistryClient:
    def __init__(self, tracking_uri: str, registry_uri: str | None = None, artifact_root: str | None = None): ...
    def ping(self) -> float                                   # latency ms; raises on failure
    def log_training_run(self, model_name: str, result: TrainResult, schema: DatasetSchema, *,
                         experiment_name: str | None = None, run_name: str | None = None,
                         tags: Mapping[str, str] | None = None, dataset_info: Mapping[str, Any] | None = None
                         ) -> ModelVersionInfo
        """Log params, metrics, confusion matrix + feature importance (JSON artifacts), schema.json,
        model with signature + input example; register a new version, tag it 'candidate' and point
        the 'challenger' alias at it. Experiment defaults to f"driftwise/{model_name}"."""
    def list_registered_models(self) -> list[str]
    def list_versions(self, name: str) -> list[ModelVersionInfo]           # newest first, metrics from run
    def get_version(self, name: str, version: int) -> ModelVersionInfo
    def get_alias(self, name: str, alias: str) -> ModelVersionInfo | None
    def promote(self, name: str, version: int, *, actor: str, reason: str) -> ModelVersionInfo
        """Point 'champion' at version; previous champion gets status 'archived' and alias 'previous'.
        Clears 'challenger' if it pointed at this version. Idempotent."""
    def reject(self, name: str, version: int, *, reason: str) -> ModelVersionInfo
    def load_model(self, name: str, ref: str | int = CHAMPION)                 # sklearn model with predict_proba
    def get_run_artifact_json(self, run_id: str, path: str) -> Any | None    # e.g. confusion_matrix.json
    def list_experiments(self) -> list[dict]                                 # id, name, n_runs, last_run_at
    def list_runs(self, *, experiment_names: Sequence[str] | None = None, max_results: int = 100) -> list[RunInfo]
    def get_run(self, run_id: str) -> RunInfo
    def get_metric_history(self, run_id: str, key: str) -> list[dict]       # step,value,timestamp
```

### 5.7 `core/simulate.py`
```python
def generate_traffic(reference: pd.DataFrame, schema: DatasetSchema, n: int, *, drift: float = 0.0,
                     drift_features: Sequence[str] | None = None, seed: int | None = None) -> pd.DataFrame
    """Sample rows from reference (features only) with gaussian jitter. drift in [0, 1] shifts the
    chosen features' means by drift * 2 std and scales spread by (1 + drift). Returns features only."""
def label_with_noise(df, true_model, schema, *, noise: float = 0.05, seed=None) -> list[str]  # synthetic ground truth
```

---

## 6. Database (SQLAlchemy 2.0, Alembic migrations)

UTC timestamps everywhere (`DateTime(timezone=True)`). JSON columns use `sqlalchemy.JSON`.

| Table | Columns |
|---|---|
| `users` | id PK, email unique, name, hashed_password, role (`admin`/`editor`/`viewer`), is_active, created_at, last_login_at |
| `api_keys` | id PK, name, prefix (first 8 chars, shown in UI), hashed_key, user_id FK, created_at, last_used_at, revoked_at, access (`read`/`predict`/`full`), expires_at nullable |
| `ml_models` | id PK, name unique (= MLflow registered model name), display_name, description, task, dataset (builtin name or `dataset:<id>`), schema JSON, reference_dataset_id FK nullable, created_at, updated_at |
| `model_card_texts` | model_name PK, purpose, intended_use, limitations, updated_at, updated_by (migration `0009`) |
| `ai_settings` | id PK (one row), provider, base_url, model, api_key_encrypted, key_hint, service_account_encrypted, service_account_email, vertex_project, vertex_region, monthly_token_limit, allow_raw_rows, updated_at, updated_by (migration `0010`; secrets are Fernet tokens) |
| `ai_usage` | (month `YYYY-MM`, feature `insights`/`assistant`/`test`) PK, input_tokens, output_tokens, requests, updated_at |
| `ai_insights` | scope PK (`overview`, `model:<name>`, `drift_report:<id>`), fingerprint, notes JSON, model, created_at (cache of AI notes) |
| `ai_conversations` | id PK, user_id FK users (cascade), title, created_at, updated_at |
| `ai_messages` | id PK, conversation_id FK (cascade), role, content, sources JSON, tools JSON, input_tokens, output_tokens, error, created_at |
| `accuracy_checks` | id PK, model_name, model_version nullable (the champion counted), job_id nullable, window_start, window_end, n_labeled, n_correct, accuracy nullable, baseline nullable, threshold nullable, status (`ok`/`low`/`insufficient_labels`/`no_threshold`/`no_champion`), created_at; index (model_name, created_at) (migration `0011`) |
| `datasets` | id PK, name, model_name nullable, kind (`reference`/`training`/`upload`), path, n_rows, n_cols, columns JSON, profile JSON, checks JSON nullable (newest data check, migration `0012`), created_by, created_at |
| `predictions` | id (uuid str) PK, model_name idx, model_version, features JSON, prediction (class name), class_index, probabilities JSON, latency_ms, request_id, source (`api`/`ui`/`simulator`), created_at idx, label nullable, label_at nullable |
| `jobs` | id PK, type, model_name, status (`queued`/`running`/`succeeded`/`failed`/`cancelled`), trigger (`manual`/`schedule`/`drift`/`accuracy`/`api`/`seed`), params JSON, result JSON, error, logs TEXT, progress float, created_by, created_at, started_at, finished_at, data_checks JSON nullable (migration `0012`) |
| `drift_reports` | id PK, model_name idx, model_version, job_id, window_start, window_end, n_reference, n_current, dataset_drift, drift_share, n_drifted, n_features, result JSON (full DriftResult), created_at |
| `events` | id PK, type, severity (`info`/`success`/`warning`/`error`), model_name nullable, title, message, payload JSON, actor, created_at idx |
| `policies` | id PK, model_name unique, enabled, drift_check_interval_minutes, window_hours, min_samples, drift_share_threshold, ks_pvalue_threshold, psi_threshold, auto_retrain, auto_promote, promotion_metric, promotion_min_delta, include_feedback, accuracy_enabled, accuracy_floor nullable, accuracy_drop nullable, accuracy_window_hours, accuracy_min_labels, accuracy_action (`alert`/`retrain`/`both`), data_check_policy (`warn`/`block`, migration `0012`), require_shadow, shadow_min_samples, shadow_min_agreement, shadow_min_labeled, shadow_min_accuracy_delta (the last five: migration `0014`), updated_at, updated_by |
| `shadow_tests` | id PK, model_name, version, champion_version, status (`running`/`stopped`/`completed`), sample_rate, max_requests nullable, ends_at nullable, origin (`manual`/`gate`), auto_promote, requests_sampled, rows_scored, dropped, errors, last_error, started_by, started_at, finished_at, finished_by, finish_reason, result JSON; index (model_name, status) (migration `0014`) |
| `shadow_predictions` | id PK, test_id FK → shadow_tests (cascade), prediction_id FK → predictions (cascade), champion_version, version, prediction, class_index, probabilities JSON, agrees, latency_ms, created_at (migration `0014`) |

Job types: `train`, `drift_check`, `retrain_pipeline`, `simulate_traffic`, `seed_demo`, `batch_predict`, `accuracy_check`, `tune`, `demo_story`.
The worker claims jobs with an atomic `UPDATE ... WHERE status='queued'` (works on SQLite and Postgres).

---

## 7. REST API contract (`/api/v1`)

* JSON uses **snake_case**. Timestamps are ISO-8601 UTC strings.
* Auth: `Authorization: Bearer <jwt>` (console) **or** `X-API-Key: dw_<...>` (machines).
* Roles: `viewer` = read; `editor` = read + train/promote/predict/feedback/upload/policy; `admin` = all + users.
* API key access: `read` = GET routes; `predict` = + predict and feedback; `full` = the owner's role. A write
  route needs `full` unless it is marked `@predict_access` (`api/deps.py`). Codes: `insufficient_scope`
  (403), `api_key_expired` (401).
* Errors: `{"error": {"code": "not_found", "message": "...", "details": {...}}}` with proper status.
* Paginated lists return `{"items": [...], "total": n}` with `limit` (default 50, max 500) and `offset`.
* OpenAPI at `/api/v1/openapi.json`, Swagger UI at `/api/docs`, ReDoc at `/api/redoc`.

### 7.1 Auth & users
| Method | Path | Role | Body → Response |
|---|---|---|---|
| POST | `/auth/login` | public | `{email, password}` → `{access_token, token_type:"bearer", expires_in, user: User}` |
| GET | `/auth/me` | any | → `User` |
| GET | `/users` | admin | → `User[]` |
| POST | `/users` | admin | `{email, name, password, role}` → `User` |
| PATCH | `/users/{id}` | admin | `{name?, role?, is_active?, password?}` → `User` |
| DELETE | `/users/{id}` | admin | → 204 (cannot delete self) |
| GET | `/api-keys` | editor | → `ApiKey[]` (own keys; admin sees all) |
| POST | `/api-keys` | editor | `{name, access?: read\|predict\|full, expires_in_days?}` → `ApiKey & {key}` (plaintext shown once) |
| DELETE | `/api-keys/{id}` | editor | → 204 (revoke) |
| GET | `/system/features` | viewer | → `Feature[]`: optional parts and their state |
| PATCH | `/system/features/{key}` | admin (session) | `{enabled}` → `Feature`; `404` unknown, `409 feature_locked` |
| GET | `/system/notebooks` | viewer | → `{url}`: `DRIFTWISE_NOTEBOOK_URL` or null; feature `notebooks` (off by default) |
| GET | `/alert-channels` | admin | → `AlertChannel[]` (never the URL or the secret) |
| POST | `/alert-channels` | admin | `{name, url, kind?, secret?, min_severity?, event_types?, enabled?}` → `AlertChannel` |
| PATCH | `/alert-channels/{id}` | admin | any of the fields above → `AlertChannel` |
| DELETE | `/alert-channels/{id}` | admin | → 204 |
| POST | `/alert-channels/{id}/test` | admin | → `{ok, error}` |

`User = {id, email, name, role, is_active, created_at, last_login_at}`
`ApiKey = {id, name, prefix, created_at, last_used_at, revoked_at, user_email}`

### 7.2 System
| GET | `/healthz` (no prefix, public) | → `{status:"ok"}` liveness |
|---|---|---|
| GET | `/readyz` (public) | → 200/503 `{status, components}` |
| GET | `/metrics` (public) | Prometheus text: request counts/latency, predictions_total, prediction_latency, drift_share gauge, jobs |
| GET | `/api/v1/system/info` (public) | `{app_name, version, environment, demo_mode, mlflow_ui_url, object_store_console_url}` |
| GET | `/api/v1/system/health` (any) | `{status:"healthy"|"degraded"|"down", version, uptime_s, components:{database,mlflow,worker}:{status:"up"|"down", latency_ms, detail}}` |

### 7.3 Overview
`GET /overview` →
```json
{
  "kpis": {"models": 2, "predictions_24h": 1234, "avg_latency_ms_24h": 4.2, "p95_latency_ms_24h": 9.8,
           "drift_alerts_7d": 3, "jobs_running": 1, "live_accuracy_7d": 0.94, "labeled_24h": 210},
  "models": [ModelSummary],
  "recent_events": [Event],
  "traffic": [{"ts": "...", "count": 52, "avg_latency_ms": 4.1, "p95_latency_ms": 8.0}]
}
```

`GET /live?model=` (viewer; feature `live` or `system_map`) → what happens now, polled every 2 s (ADR 0007):
```json
{
  "ts": "...",
  "traffic": {"per_second": 2.1, "count": 640, "p50_latency_ms": 4.0, "p95_latency_ms": 7.4,
              "window_seconds": 300, "bucket_seconds": 5,
              "series": [{"ts": "...", "per_second": 2.2, "p50_latency_ms": 4.0, "p95_latency_ms": 7.1}]},
  "labels": {"count": 271, "correct": 254, "share": 0.937, "window_hours": 24, "limit": 1000},
  "predictions": [{"id": "...", "model_name": "...", "model_version": 4, "prediction": "setosa", "confidence": 0.93,
                   "latency_ms": 4.0, "source": "api", "created_at": "...", "label": null, "correct": null}],
  "events": [Event],
  "jobs": [{"id": 7, "type": "train", "model_name": "...", "status": "running", "trigger": "manual",
            "progress": 0.3, "created_at": "...", "started_at": "..."}]
}
```

### 7.4 Models & versions
| Method | Path | Role | Response |
|---|---|---|---|
| GET | `/models?archived=false` | viewer | `ModelSummary[]` (models in use, or the archived ones) |
| POST | `/models` | editor | `{name, display_name, description?, dataset, train_now?: true, algorithm?}` → `ModelDetail` (+ queued job id in `initial_job_id`) |
| GET | `/models/{name}` | viewer | `ModelDetail` |
| PATCH | `/models/{name}` | editor | `{display_name?, description?}` → `ModelDetail` |
| GET | `/models/{name}/versions` | viewer | `ModelVersion[]` newest first |
| GET | `/models/{name}/versions/{v}` | viewer | `ModelVersionDetail` |
| GET | `/models/{name}/versions/{v}/card?format=json\|md` | viewer | `ModelCard` or a Markdown file (feature `model_cards`) |
| PUT | `/models/{name}/card` | editor | `{purpose?, intended_use?, limitations?}` → `ModelCardText` (feature `model_cards`) |
| GET | `/models/{name}/lineage?version=` | viewer | `LineageGraph = {model_name, version, nodes: [{id, kind, label, timestamp, link, status, details}], edges: [{source, target, kind}], truncated, generated_at}` (feature `lineage`) |
| POST | `/models/{name}/versions/{v}/promote` | editor | `{reason?}` → `ModelVersion` |
| POST | `/models/{name}/rollback` | editor | `{version?, reason?}` (default: version holding alias `previous`) → `ModelVersion` |
| POST | `/models/{name}/archive` | editor | → `ModelDetail`; `409 model_busy` with unfinished jobs |
| POST | `/models/{name}/restore` | editor | → `ModelDetail` |
| GET | `/models/{name}/compare?versions=3,4` | viewer | `{versions: ModelVersionDetail[]}` |

```text
ModelSummary = {name, display_name, description, task, dataset, n_features, class_names,
  champion: VersionRef|null, challenger: VersionRef|null, latest_version, n_versions,
  drift_status: "healthy"|"warning"|"drifting"|"unknown", last_drift_check_at, drift_share,
  predictions_24h, live_accuracy, archived_at, created_at, updated_at}
VersionRef = {version, metrics, promoted_at, algorithm}
ModelDetail = ModelSummary & {schema: {features:[{name,dtype,description,unit}], target, class_names}, policy: Policy}
ModelVersion = {version, run_id, aliases, status, metrics, params, tags, algorithm, created_at,
  promoted_at, promoted_by, reason, n_train, n_production_rows, trigger}
ModelVersionDetail = ModelVersion & {confusion_matrix, class_names, feature_importance}
ModelCardText = {purpose, intended_use, limitations, updated_at, updated_by}
ModelCard = {model_name, display_name, description, task, version, status, trained_at, generated_at,
  text: ModelCardText, training: {source, reference_dataset_id, reference_dataset_name,
  n_reference_rows, n_train, n_test, n_production_rows, target, features, class_names, trigger,
  started_by, job_id}, algorithm, hyperparams, metrics, champion: {version, metrics, same_data}|null,
  gate: {passed, reason, message}|null, approval: {approved_by, approved_at, automatic, reason}|null,
  drift: {report_id, status, n_drifted, n_features, checked_at}|null,
  live: {accuracy, n_labeled, days}|null}
```

### 7.5 Experiments & runs
| GET | `/experiments` | viewer | `[{id, name, n_runs, last_run_at}]` |
|---|---|---|---|
| GET | `/runs?model=&experiment_id=&limit=` | viewer | `Run[]` |
| GET | `/runs/{run_id}` | viewer | `Run & {metric_history: {key: [{step,value,timestamp}]}, artifacts: string[]}` |

`Run = {run_id, run_name, experiment_id, experiment_name, status, start_time, end_time, duration_s, metrics, params, tags, model_name, model_version}`

### 7.6 Jobs
| GET | `/jobs?model=&status=&type=&limit=&offset=` | viewer | `{items: Job[], total}` |
|---|---|---|---|
| POST | `/jobs` | editor | `{type, model_name, params}` → `Job` (201) |
| GET | `/jobs/{id}` | viewer | `Job` (includes `logs`) |
| POST | `/jobs/{id}/cancel` | editor | `Job` (only queued jobs can be cancelled; running jobs get `cancel_requested`) |

`Job = {id, type, model_name, status, trigger, params, result, error, logs, progress, created_by, created_at, started_at, finished_at, duration_s, cancel_requested, data_checks: DataCheckReport | null}`

Job params:
* `train`: `{algorithm?, hyperparams?, include_feedback?: bool=true, auto_promote?: bool (default from policy)}` → result `{version, metrics, decision: PromotionDecision, promoted}`
* `drift_check`: `{window_hours?, min_samples?}` → result `{report_id, dataset_drift, drift_share, retrain_job_id?}`
* `retrain_pipeline`: drift check → (if drift or `force`) train on reference + feedback → decide → promote. result merges both.
* `simulate_traffic`: `{n: 200, drift: 0.0..1.0, drift_features?: [], label_fraction: 0.5}` → result `{n, labeled}`
* `batch_predict` (only through `POST /batch-predictions`): `{file, filename, n_rows, version}` → result `{model_version, n_rows, n_failed, expires_at}`
* `accuracy_check` (feature `accuracy_alerts`, else `403 feature_disabled`): `{window_hours?, min_labels?}` → result `{check_id, status, model_version, accuracy, threshold, baseline, n_labeled, transition, retrain_job_id}`. A `retrain_pipeline` it queues has `params: {accuracy_check_id}`, trigger `accuracy`, and trains without a drift check.
* `tune` (feature `tuning`): `{algorithms?: all, search?: "grid"|"random", max_trials?: 4 (1–20, per algorithm), time_budget_s?: 300 (10–3600), include_feedback?, auto_promote?, seed?: 42}` → the `train` result of the winner + `tuning: {metric, search, seed, algorithms, max_trials, time_budget_s, parent_run_id, running, n_trials, n_succeeded, n_failed, n_skipped, best_index, best_run_id, notes, n_fit_rows, n_validation_rows, search_s, budget_exhausted, trials: [{index, algorithm, hyperparams, status, metrics, fit_s, error, eligible, rank, run_id}]}`
* `demo_story` (only through `POST /models/{name}/demo-story`): `{n, drift, drift_features, retrain, simulated: true, seed?}` → result `{simulated, n, labeled, report_id, dataset_drift, drift_share, retrain_job_id, retrain_reason}`

`train`, `retrain_pipeline` (when it trains) and `tune` run the data checks first (feature
`data_checks`): `DataCheckReport = {status: passed|warning|failed, policy, summary, n_issues, source:
training|dataset, checked_at, job_id, model_name, dataset_id, reference_dataset_id, n_rows,
n_reference_rows, n_production_rows, thresholds, checks: [{key: missing_values|types|ranges|new_categories,
label, passed, n_issues, issues: [{message, feature, value, limit}], details}]}`. `failed` (policy
`block`) fails the job before training; problems emit `data_checks.failed`.

Demo story (feature `simulate_drift`): `POST /models/{name}/demo-story` (editor) `{n?: 600, drift?: 0.7,
drift_features?: [], retrain?: true, seed?}` → 202 `DemoStory`; `GET /models/{name}/demo-story` (viewer) →
the latest `DemoStory` or `null`; `DemoStory = {job_id, model_name, simulated: true, status: running|finished|failed|cancelled,
params, steps: [{key: traffic|check|retrain|gate, label, state: waiting|running|done|skipped|failed,
detail, job_id}], report_id, retrain_job_id, new_version, promoted, cooldown_s}`. The story sends
simulated traffic (source `simulator`), checks exactly that window (`run_drift_check(window_start=…,
simulated=True)`: report `result.simulated`, events "(simulated)") and leaves the retrain to the policy;
with `retrain` it queues one itself when the policy declined. `409 demo_story_running`,
`429 demo_story_cooldown` (`Retry-After`, `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS`), `409 no_champion`,
`GET` → `null` while none ran. Event `demo.started`.

### 7.7 Serving, predictions & feedback
| POST | `/models/{name}/predict` | editor or API key | `{instances: [{feature: value}], return_probabilities?: true}` → `{model_name, model_version, predictions:[{id, prediction, class_index, probabilities}], latency_ms}` |
|---|---|---|---|
| GET | `/models/{name}/predictions?limit=&offset=&labeled=` | viewer | `{items: Prediction[], total}` |
| POST | `/predictions/{id}/feedback` | editor or API key | `{label}` → `Prediction` |
| POST | `/models/{name}/feedback` | editor or API key | `{items:[{prediction_id, label}]}` → `{updated}` |
| GET | `/models/{name}/traffic?hours=24&bucket_minutes=60` | viewer | `[{ts, count, avg_latency_ms, p95_latency_ms, class_counts}]` |
| GET | `/models/{name}/performance?days=14` | viewer | `[{ts, accuracy, n_labeled}]` daily live accuracy from feedback |

`Prediction = {id, model_name, model_version, features, prediction, class_index, probabilities, latency_ms, source, created_at, label, label_at, correct}`

Shadow tests (feature `shadow`): `GET /models/{name}/shadow-tests?version=&status=` (viewer) →
`Page[ShadowTest]`; `POST /models/{name}/shadow-tests` (editor) `{version, sample_rate?: 0.25,
max_requests?, ends_at?}` → 201 `ShadowTest`, `409 shadow_running`/`shadow_is_champion`/`no_champion`;
`GET …/{id}` (viewer); `POST …/{id}/stop` (editor, `409 shadow_not_running`); `GET …/{id}/rows?disagreements=`
(viewer) → `Page[ShadowRow]`. `ShadowTest` carries settings, counters, `stats` (agreement, labelled
accuracy of both, latency), `verdict {passed, reason, message, checks}` against the policy, and
`result` frozen at the end. The candidate is scored after the response, by background threads.

Batch predictions (feature `batch_scoring`, both editor): `POST /batch-predictions` (multipart: file,
model_name, version?) → 201 `Job`; `GET /batch-predictions/{job_id}/download` → the CSV,
`409 result_not_ready`, `404 result_expired`. The rows are not written to the prediction log.

`POST /models/{name}/explain` (editor, feature `explanations`): `{instance, version?}` →
`{model_name, model_version, prediction, base_value, value, contributions: [{feature, value,
contribution}], n_samples}`. Sampled Shapley values (`core/explain.py`) for the probability of the
predicted class against up to 200 reference rows: fixed seed, at most 20,000 scored rows, no new chunk
after 10 seconds. Writes nothing.

Unknown model → 404; model with no champion → 409 `no_champion`; schema violation → 422 with offending fields.

### 7.8 Monitoring
| GET | `/models/{name}/drift/reports?limit=` | viewer | `DriftReportSummary[]` |
|---|---|---|---|
| GET | `/drift/reports/{id}` | viewer | `DriftReport` |
| POST | `/models/{name}/drift/check` | editor | `{window_hours?, min_samples?}` → `Job` |
| GET | `/models/{name}/drift/timeline?days=30` | viewer | `[{report_id, created_at, drift_share, dataset_drift, features: {name: psi}}]` |
| GET | `/monitoring/summary` | viewer | `[{model_name, display_name, drift_status, drift_share, last_check_at, n_drifted, n_features}]` |
| GET | `/models/{name}/accuracy?days=14` | viewer | `AccuracyStatus` (feature `accuracy_alerts`) |

`DriftReportSummary = {id, model_name, model_version, created_at, window_start, window_end, n_reference, n_current, dataset_drift, drift_share, n_drifted, n_features}`
`DriftReport = DriftReportSummary & {features: FeatureDrift[], prediction_drift: FeatureDrift|null, thresholds}`
`AccuracyCheck = {id, model_name, model_version, job_id, created_at, window_start, window_end, n_labeled, n_correct, accuracy, baseline, threshold, status}`
`AccuracyStatus = {model_name, state: ok|low|unknown, state_since, state_version, enabled, action, floor, drop, window_hours, min_labels, champion_version, baseline, threshold, latest: AccuracyCheck|null, checks: AccuracyCheck[]}`

### 7.9 Datasets
| GET | `/datasets?model=` | viewer | `Dataset[]` |
|---|---|---|---|
| POST | `/datasets` (multipart: file, name, model_name?, kind?) | editor | `Dataset` (validated against model schema when model given) |
| GET | `/datasets/{id}` | viewer | `Dataset & {profile, preview: object[], checks: DataCheckReport \| null}` (first 50 rows) |
| POST | `/datasets/{id}/checks` | editor | `DataCheckReport` against the model's reference; `409 no_model` / `no_reference` (feature `data_checks`) |
| POST | `/models/{name}/reference` | editor | `{dataset_id}` → `ModelDetail` |

`Dataset = {id, name, model_name, kind, n_rows, n_cols, columns, created_by, created_at}`

### 7.10 Automation & activity
| GET | `/models/{name}/policy` | viewer | `Policy` |
|---|---|---|---|
| PUT | `/models/{name}/policy` | editor | `Policy` fields → `Policy` |
| GET | `/events?model=&severity=&type=&limit=&offset=` | viewer | `{items: Event[], total}` |

`Policy = {model_name, enabled, drift_check_interval_minutes, window_hours, min_samples, drift_share_threshold, ks_pvalue_threshold, psi_threshold, auto_retrain, auto_promote, promotion_metric, promotion_min_delta, include_feedback, accuracy_enabled, accuracy_floor, accuracy_drop, accuracy_window_hours, accuracy_min_labels, accuracy_action, data_check_policy, require_shadow, shadow_min_samples, shadow_min_agreement, shadow_min_labeled, shadow_min_accuracy_delta, updated_at, updated_by}` (gate reason `shadow_not_passed` when `require_shadow` holds a winning candidate back)
(`PUT`: `null` keeps a field, except `accuracy_floor` and `accuracy_drop`, which it clears; at least one of them must stay set; changing an `accuracy_*` field needs the feature `accuracy_alerts`.)
`Event = {id, type, severity, model_name, title, message, payload, actor, created_at}`

Event types: `model.created`, `model.trained`, `model.promoted`, `model.rejected`, `model.rolled_back`,
`model.archived`, `model.restored`, `model.card_updated`,
`drift.detected`, `drift.cleared`, `accuracy.dropped`, `accuracy.recovered`, `retrain.triggered`,
`job.failed`, `dataset.uploaded`, `dataset.deleted`, `reference.changed`, `policy.updated`,
`api_key.created`, `api_key.revoked`, `user.created`, `user.password_changed` (the last four
lifecycle types added in wave 4, see §11), `ai.settings_changed` (payload: provider, model and the
names of the changed fields, never values), `ai.disconnected`, `data_checks.failed`,
`demo.started`, `shadow.started`, `shadow.stopped`, `shadow.completed`.
`reference.changed` (severity `info`, payload `{dataset_id, previous_dataset_id}`) is emitted when
a model's reference dataset changes; it used to be logged as `dataset.uploaded`.

### 7.11 AI connection, insights and assistant (X-07, off by default)
| GET | `/ai/status` | viewer | `{configured, provider, provider_label, model, limit_reached, allow_raw_rows}` |
|---|---|---|---|
| GET/PUT/DELETE | `/ai/settings` | admin, session | `AISettings` (never a key: `has_key`, `key_hint`) / partial update / disconnect |
| POST | `/ai/settings/test` | admin, session | optional unsaved `AISettingsUpdate` → `{ok, code, message, latency_ms, tokens}` |
| GET | `/ai/usage` | admin, session | tokens this month per part, limit, six months |
| GET | `/insights/overview`, `/insights/models/{name}`, `/insights/drift-reports/{id}` | viewer, `ai_insights` | `{scope, source, label, notes[{text, tone}], generated_at, cached, model, fallback_reason}` |
| GET/POST | `/assistant/conversations` | viewer, session, `ai_assistant` | own chats / create |
| GET/PATCH/DELETE | `/assistant/conversations/{id}` | viewer, session, `ai_assistant` | with messages / rename / delete (others' chats are 404) |
| POST | `/assistant/conversations/{id}/messages` | viewer, session, `ai_assistant` | `{content, page?}` → `text/event-stream`: `start`, `tool`, `delta`, `error`, `done` |

The monthly limit answers `429 ai_limit_reached`; no connection `409 ai_not_configured`.

---

## 8. Closed-loop behaviour (the heart of the product)

1. **Train** (`train` job): reference dataset of the model + (if `include_feedback`) all labeled
   predictions → `build_training_frame` → `train` → `log_training_run` (version tagged `candidate`,
   alias `challenger`) → `decide(candidate, champion, policy)` → if `auto_promote` and `promote`:
   `registry.promote`, else if not `promote`: `registry.reject`. Events emitted for each step.
2. **Serve**: `PredictionService` keeps a per-model cache `{version, model, resolved_at}` and
   re-resolves the `champion` alias every `MODEL_CACHE_TTL_SECONDS` (and immediately after a promotion
   in the same process). Predictions are written to `predictions` in the same request (one INSERT,
   no MLflow run per prediction). Prometheus counters/histograms updated.
3. **Monitor**: the scheduler enqueues `drift_check` for each enabled policy every
   `drift_check_interval_minutes`. A drift check compares the reference dataset to predictions in
   the last `window_hours` (needs `min_samples`), stores a `drift_reports` row, emits
   `drift.detected` / `drift.cleared`, and when `auto_retrain` is on and drift is found, enqueues a
   `retrain_pipeline` job (trigger `drift`) unless one is already queued/running for that model.
   With the feature `accuracy_alerts` and `accuracy_enabled`, the scheduler also enqueues an
   `accuracy_check` at the same interval: the labelled predictions of the current champion in the last
   `accuracy_window_hours` (needs `accuracy_min_labels`) against the stricter of `accuracy_floor` and
   the champion's hold-out accuracy minus `accuracy_drop` (`core/quality.py`). It stores an
   `accuracy_checks` row, emits `accuracy.dropped` / `accuracy.recovered` on a change of state, and
   with `accuracy_action` `retrain` or `both` enqueues a `retrain_pipeline` (trigger `accuracy`) unless
   a training or retrain is active or a drift/accuracy retrain succeeded within the window.
4. **Learn**: the retrain uses labeled production data, so the new candidate learns the drifted
   distribution; the promotion gate protects production if it does not improve.
5. **Rollback**: one call/click points `champion` back to the `previous` version.

Reference data is never silently overwritten (fixes legacy bug). A new reference must be set explicitly.

---

## 9. Frontend contract

* Vite + React 19 + TypeScript (strict), Tailwind CSS v4, Radix-based components in the
  shadcn/ui style (`src/components/ui`), TanStack Query v5, React Router v7, Recharts,
  lucide-react icons, cmdk command palette, sonner toasts, motion (framer) with
  `prefers-reduced-motion` respected, react-hook-form + zod.
* `src/lib/api/` — typed client mirroring §7 (types in `src/lib/api/types.ts`).
* **Mock mode**: `VITE_API_MOCK=true` starts MSW with realistic deterministic fixtures for every
  endpoint (used for tests, Playwright, screenshots and a static demo deployment).
* Routes: `/login`, `/` overview, `/map` system map, `/live`, `/models`, `/models/:name` (tabs: overview, versions, monitoring,
  predictions, policy), `/models/:name/versions/:version`,
  `/models/:name/versions/:version/card`, `/models/:name/compare`, `/models/:name/batch`, `/experiments`,
  `/runs/:runId`, `/jobs`, `/jobs/:id`, `/monitoring`, `/monitoring/reports/:id`, `/playground`, `/connect`,
  `/datasets`, `/datasets/:id`, `/activity`, `/settings/*` (profile, appearance, api-keys, users,
  system), `*` 404.
* Dev server on 5173 proxies `/api`, `/healthz`, `/metrics` to `http://localhost:8000`.
* Accessibility: keyboard navigable, visible focus rings, aria labels, WCAG AA contrast in both themes.

---

## 10. Quality bar (definition of done for every task)

1. Code formatted and linted (`ruff format`, `ruff check`, `mypy` for backend; `eslint`,
   `prettier`, `tsc --noEmit` for frontend).
2. Tests written and **run** before committing; results recorded in the commit body and in
   `docs/HANDOFF.md`. Dry-run any script/CLI/compose change before committing it.
3. Docs updated in the same commit when behaviour or interfaces change.
4. Conventional Commits (`feat(api): ...`, `fix(core): ...`, `docs: ...`, `test: ...`, `chore: ...`,
   `ci: ...`, `build: ...`, `refactor: ...`) with a body explaining *why* and a `Tests:` section.

---

## 11. Wave 4 contract additions (coordinator-approved, additive)

These extend §5–§7 without breaking existing clients. `docs/api.md` has examples for each.

1. **`POST /auth/password`** (any role, console session only) —
   `{current_password, new_password}` (`new_password` ≥ 8 characters and different) →
   `200 {access_token, token_type: "bearer", expires_in, user}`: a fresh token; every token issued
   earlier is revoked through `users.password_changed_at` (`401 token_revoked`). Errors:
   `400 invalid_password` (wrong current password, throttled like logins → `429 rate_limited`),
   `422 password_unchanged` / `422 validation_error`, `403 session_required`. Admin resets keep using
   `PATCH /users/{id} {password}` (also revokes that user's tokens); operators use
   `driftwise reset-password EMAIL [--password]`. All emit `user.password_changed`.
2. **Session-only routes** — `/api-keys` (all methods), `/users` (all methods) and
   `/auth/password` answer `403 {"error": {"code": "session_required", ...}}` to API-key
   authentication, whatever the key owner's role (checked before the role).
3. **Traffic buckets** (`overview.traffic`, `GET /models/{name}/traffic`) — a bucket with
   `count: 0` has `avg_latency_ms: null` and `p95_latency_ms: null`. The series covers exactly the
   rolling window `[now - hours, now]` that `predictions_24h` counts: the first bucket is the one
   containing `now - hours` (partial), the last the current one, so the buckets sum to the KPI (a
   24 h hourly series usually has 25 points).
4. **`GET /system/info`** adds `max_upload_mb: number`.
5. **`ModelDetail.ignored_columns: string[]`** (on `POST /models` and `GET /models/{name}`) — columns
   of the source upload the model does not use (non-numeric or boolean); `[]` for built-in
   datasets or when the upload was deleted.
6. **Event `reference.changed`** (severity `info`, payload `{dataset_id, previous_dataset_id}`)
   when a model's reference dataset changes (§7.10).
7. **Promotion guardrails** — reason code `guardrail_failed` (the candidate beat the primary
   metric but regressed a guardrail metric beyond its tolerance). `PromotionDecision` gains
   `guardrails: [{metric, candidate, champion, tolerance, passed}]` (reported whenever a champion
   exists; `candidate`/`champion` are `null` when either side lacks the metric, which then passes).
   `Policy` gains `guardrail_metrics: string[]` (default `["log_loss", "roc_auc_ovr"]`, `[]` turns
   guardrails off) and `guardrail_tolerance: number` (default `0.05`, range 0–1, absolute, in each
   metric's units, in its "worse" direction); table `policies` gains both columns (migration
   `0004`). In `core.promotion`: `Guardrail`, `GuardrailResult`, `PromotionPolicy.guardrails`.
8. **`DELETE /datasets/{id}`** (admin) → `204`, removes the file under `DATA_DIR` and emits
   `dataset.deleted`; `409 dataset_in_use` (`details.models`) while it is any model's reference.
9. **Enum list filters** — `GET /jobs?status=&type=` (comma lists allowed) answer
   `422 invalid_filter` (`details: {field, invalid, allowed}`) on unknown values;
   `GET /events?severity=` answers `422 validation_error`.

Related behaviour fixed in the same wave (no new endpoints):

* Prediction input errors always use one `422 schema_error` shape: `details` has `missing`,
  `non_numeric`, `null`, `non_finite`, `out_of_range` (each a sorted list of feature names),
  `fields` and `expected`. Feature values must be finite numbers within float32 range (±3.4e38).
* Reference datasets (model creation from an upload, `POST /models/{name}/reference`) must have
  ≥ 20 complete rows, ≥ 2 classes with ≥ 2 rows each, no empty feature and no infinite or
  beyond-float32 values: `422 invalid_reference` with `details.problems` (`too_few_rows`,
  `single_class`, `rare_classes`, `empty_features`, `non_finite_values`, `out_of_range_values`).
* Uploads with repeated column names: `422 duplicate_columns`.
* Class labels are matched by name first (§5.1 `encode_labels`); integers are read as indices only
  when no class name is a number, so data labels such as `1/2` or `3..8` work. Booleans are never
  labels or feature values.
* `train` / `retrain_pipeline` jobs validate `hyperparams` at creation: `422 invalid_params`.
* A version's `status` is derived from the `champion` alias; promotions of one model are
  serialised.
* New event types: `reference.changed`, `dataset.deleted`, `user.password_changed`.
