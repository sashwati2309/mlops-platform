# Architecture

How Driftwise is built: the components, how a prediction and the closed loop flow through
them, the job lifecycle, the data model, the registry conventions, the security model, how it
is deployed, and where to extend it. Design decisions are recorded as
[ADRs](#12-design-decisions); the formal contract is the [technical specification](design/SPEC.md).

**Contents**

1. [System context](#1-system-context)
2. [Components](#2-components)
3. [Backend layering](#3-backend-layering)
4. [Request flow: a prediction](#4-request-flow-a-prediction) ·
   [Shadow tests: scoring in the background](#shadow-tests-scoring-in-the-background)
5. [The closed loop](#5-the-closed-loop)
6. [Job lifecycle](#6-job-lifecycle)
7. [Data model](#7-data-model)
8. [Model registry: aliases and tags](#8-model-registry-aliases-and-tags)
9. [Security model](#9-security-model)
10. [Deployment topology](#10-deployment-topology)
11. [Observability](#11-observability)
12. [Design decisions](#12-design-decisions)
13. [Extensibility points](#13-extensibility-points)

---

## 1. System context

```mermaid
flowchart LR
  ds(["Data scientist /<br/>ML engineer"]) -- "console: train, review,<br/>promote, monitor" --> DW["Driftwise"]
  app(["Business application"]) -- "predict + feedback<br/>(API key)" --> DW
  ci(["CI pipeline"]) -- "jobs, promote<br/>(API key)" --> DW
  ops(["Operator"]) -- "deploy, back up,<br/>scrape /metrics" --> DW
  DW -- "runs, versions,<br/>artifacts" --> mlflow[("MLflow +<br/>object store")]
```

Driftwise is a **control plane** around a model registry. People use the web console;
applications and pipelines use the same REST API with API keys. MLflow remains the system of
record for runs and model versions, so anything Driftwise trains is also visible in the MLflow UI.

## 2. Components

```mermaid
flowchart TB
  subgraph Browser
    SPA["Web console (React SPA)<br/>TanStack Query · typed API client"]
  end
  subgraph web["web container (nginx)"]
    NGX["static files + reverse proxy<br/>/api /healthz<br/>(/readyz, /metrics → 404)"]
  end
  subgraph backend["backend image (Python)"]
    API["api: FastAPI app<br/>auth · RBAC · routers · serving cache"]
    WRK["worker: job runner<br/>+ policy scheduler"]
  end
  subgraph state["State"]
    PG[("Postgres 16<br/>driftwise DB · mlflow DB")]
    MLF["MLflow 3 server<br/>tracking + registry<br/>--serve-artifacts"]
    OBJ[("RustFS (S3)<br/>mlflow-artifacts bucket")]
    VOL[("driftwise-data volume<br/>datasets, reference CSVs")]
  end
  SPA --> NGX --> API
  API <--> PG
  WRK <--> PG
  API <--> MLF
  WRK <--> MLF
  MLF --> PG
  MLF --> OBJ
  API --- VOL
  WRK --- VOL
```

| Component | Process | Responsibilities |
|---|---|---|
| **Web console** | Static SPA served by nginx | All screens; talks only to `/api/v1`. A mock mode (MSW) runs it without a backend. See [frontend architecture](frontend.md). |
| **nginx** (`web`) | `nginx-unprivileged` | Serves the SPA with an SPA fallback, proxies the API on the same origin (no CORS), caching and security headers (CSP), upload size limit. |
| **API** (`driftwise api`) | uvicorn + FastAPI | Authentication, RBAC, REST endpoints, serving with a champion cache, prediction logging, enqueuing jobs, health probes and Prometheus metrics. Applies migrations on start-up. |
| **Worker** (`driftwise worker`) | Python process | Claims queued jobs atomically, streams their logs into the database, records results; heartbeats; recovers orphaned jobs; runs the **policy scheduler** (in one worker only); sends [alerts](#alert-delivery) in a thread of its own. |
| **Postgres** | `postgres:16-alpine` | Application database (`driftwise`) and MLflow's backend store (`mlflow`). |
| **MLflow server** | MLflow 3 | Experiments, runs, metrics, the model registry (aliases, tags), artifact proxy. |
| **Object store** | RustFS (S3-compatible; MinIO or AWS S3 also work) | Model artifacts and run JSON artifacts, bucket created by the one-shot `objectstore-init`. |
| **JupyterLab** (`notebooks` container, optional) | `docker/notebooks.Dockerfile`, profile `notebooks` | Notebooks for exploring data and trying models. Calls the REST API with a user's API key and MLflow over HTTP; no database or storage credentials. The console only links to it. |
| **MCP server** (`driftwise-mcp`, optional) | Python process on a user's computer, or the `mcp` container | Read-only tools for AI programs. A client of the REST API: it uses the caller's API key and has no access to the database, MLflow or secrets. |
| **Dev mode** (`driftwise dev`) | one process | API + in-process worker thread, SQLite for both the app DB and MLflow, local artifact folder. Same code paths. |

## 3. Backend layering

```mermaid
flowchart TB
  cli["cli.py<br/>Typer commands"] --> services
  api["api/<br/>routers · schemas · deps · middleware"] --> services
  worker["worker/<br/>runner · handlers · scheduler"] --> services
  services["services/<br/>models · training · serving · monitoring ·<br/>predictions · datasets · jobs · users · events · alerts · seed"] --> core
  services --> db["db/<br/>SQLAlchemy models · sessions · Alembic"]
  core["core/ (pure ML)<br/>schema · datasets · training · evaluation ·<br/>drift · promotion · registry · simulate"] --> libs["numpy · pandas · scipy ·<br/>scikit-learn · MLflow"]
```

* **`core`** is a pure library: it imports only numpy, pandas, scipy, scikit-learn and MLflow,
  never the web framework or the database. It is fully unit-tested and usable from a notebook.
  See [ML core](ml-core.md).
* **`services`** hold the business logic and own transactions. Routers, worker handlers and CLI
  commands are thin adapters over the same service functions, so behaviour is identical whether
  an action comes from the console, the API, a scheduled job or a terminal.
* **Domain errors** (`driftwise.errors`) carry a code and HTTP status; the API maps them to the
  uniform envelope `{"error": {"code", "message", "details"}}`.

## 4. Request flow: a prediction

```mermaid
sequenceDiagram
  autonumber
  participant C as Client (API key)
  participant N as nginx
  participant A as API
  participant S as Serving cache
  participant R as MLflow registry
  participant D as Postgres
  C->>N: POST /api/v1/models/iris-classifier/predict
  N->>A: proxy (X-Forwarded-*, X-Request-ID)
  A->>D: look up API key by SHA-256 digest, check role
  A->>S: get champion for iris-classifier
  alt cache entry younger than MODEL_CACHE_TTL_SECONDS
    S-->>A: cached pipeline (version 3)
  else stale or missing
    S->>R: resolve alias "champion"
    R-->>S: version 3
    S->>R: load model (only if the version changed)
    S-->>A: pipeline (version 3)
  end
  A->>A: validate rows against the schema (422 on mismatch)
  A->>A: predict_proba for every row
  A->>D: one INSERT per request (all rows)
  A-->>C: predictions with ids, probabilities, version, latency_ms
```

Key properties:

* **No champion, no crash.** A model without a champion returns `409 no_champion`; the service
  keeps running (the legacy service crashed at import time).
* **Hot reload.** A promotion in the same process invalidates the cache immediately; other
  processes notice within the cache TTL (15 s by default).
* **Resilience.** If MLflow is briefly unreachable, serving keeps answering with the cached
  model; registry-backed pages return `503 registry_unavailable`.
* **Cheap logging.** One database insert per request (not an MLflow run per prediction), with
  the request id, latency and source (`api`, `ui`, `simulator`) — the raw material for drift
  checks, live accuracy and retraining.

### Shadow tests: scoring in the background

A [shadow test](user-guide.md#shadow-tests) lets a candidate answer a sample of live requests next
to the champion. The rule is that the champion's caller must not notice: not in the answer, not in
the latency, not in an error. So the candidate never runs inside the request.

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant A as API request thread
  participant Q as Shadow queue (bounded)
  participant W as Shadow scorer threads
  participant D as Database
  C->>A: POST /models/m/predict
  A->>A: champion predicts, rows written, commit
  A->>A: offer(): which test runs? (cached per process) · sampled? (random < rate)
  alt sampled and the queue has room
    A->>Q: put_nowait(copy of the feature matrix, prediction ids, champion classes)
  else queue full
    A->>A: count a drop (in memory)
  end
  A-->>C: the champion's answer, unchanged
  W->>Q: take the next request
  W->>W: load the candidate (small LRU cache), predict_proba, time it
  W->>D: one shadow_predictions row per row (linked to predictions.id), counters += n
  W->>W: budget reached, or a gate test has enough evidence? finish the test
```

* **Nothing waits for the candidate.** `offer()` is in-memory work (a cached lookup, a random
  number and `put_nowait`) done after the response's rows are committed. The cache of which test
  runs is re-read at most every `DRIFTWISE_SHADOW_REFRESH_SECONDS` (one indexed query, by one
  request at a time; the others use the cached value), and right away in the process that starts or
  stops a test or switches the feature.
* **Overload sheds work, never latency.** The queue holds `DRIFTWISE_SHADOW_QUEUE_SIZE` requests for
  `DRIFTWISE_SHADOW_WORKERS` daemon threads. A sampled request that finds it full is dropped and
  counted (`dropped`, `driftwise_shadow_requests_total{outcome="dropped"}`); drops are written by the
  scorers, never by the request. A slow candidate therefore means fewer shadow rows, not slower
  answers.
* **Failures stay in the shadow.** An exception while loading or scoring the candidate increments
  `errors` and stores `last_error`; the request already has its answer.
* **Comparisons come from the database.** Agreement, labelled accuracy (joining
  `shadow_predictions` to `predictions.label`) and latency percentiles are computed when the test is
  read, by the pure functions in `core/shadow.py`, and judged with the model's policy. Labels that
  arrive later through `/feedback` are counted without any extra bookkeeping.
* **Closing.** The scorer finishes a test when its request budget is used, and, for a test the gate
  started, when it has enough rows (and labels). The worker's scheduler tick closes tests whose end
  time passed and those of archived models. A gate test that passes promotes its candidate (with
  auto-promote) under the model lock, only if the champion is still the one it was compared with;
  one that fails on agreement or accuracy rejects it.
* **Several API processes** each run their own queue and scorers; counters are updated with
  `UPDATE … SET n = n + k`, so they add up. A request budget may be overshot by at most the
  requests already queued in other processes.

## 5. The closed loop

```mermaid
sequenceDiagram
  autonumber
  participant App as Application
  participant API as API
  participant DB as Postgres
  participant Sch as Scheduler
  participant W as Worker
  participant ML as MLflow
  App->>API: predict(rows)
  API->>DB: log predictions
  App->>API: feedback(prediction_id, label)
  API->>DB: set label, label_at
  loop every drift_check_interval_minutes
    Sch->>DB: enqueue drift_check (if none queued/running)
  end
  W->>DB: claim drift_check
  W->>DB: reference CSV + predictions in window
  W->>W: KS · PSI · JS per feature, prediction drift
  W->>DB: store drift_report, emit drift.detected
  alt dataset drift and auto_retrain and no cooldown
    W->>DB: enqueue retrain_pipeline (trigger = drift)
    W->>DB: claim retrain_pipeline
    W->>DB: reference + labelled predictions
    W->>W: build_training_frame (production ≤ 70 %), train
    W->>ML: log run, register version (candidate, alias challenger)
    W->>ML: load champion, re-score on candidate hold-out
    W->>W: decide(candidate, champion, policy)
    alt promote and auto_promote
      W->>ML: set champion to the new version, previous to the old one
      W->>DB: emit model.promoted
    else gate says no
      W->>ML: tag rejected, clear challenger
      W->>DB: emit model.rejected
    end
  end
  App->>API: predict(rows)
  Note over API: cache TTL expires, champion alias re-resolved
  API-->>App: answered by the new champion
```

1. **Serve and log.** Every prediction is stored with its features.
2. **Learn the truth.** Labels arrive as feedback, possibly much later.
3. **Monitor.** The scheduler queues drift checks per policy; a check compares the reference data
   with the predictions in the last `window_hours` (if there are at least `min_samples`).
4. **Retrain on production data.** When the dataset drifts and auto-retrain is on, a
   `retrain_pipeline` job trains on reference + labelled production rows. A **cooldown** skips
   new drift retrains while a drift retrain succeeded within the window, because the reference
   does not change and a persisting shift would otherwise retrain on every check.
5. **Gate.** The champion is re-scored on the candidate's hold-out — a fair, apples-to-apples
   comparison — and the policy decides (`beats_champion`, `did_not_beat_champion`, …).
6. **Promote or hold.** With auto-promote the alias moves; otherwise the candidate waits as
   `challenger` for a human. **Rollback** moves `champion` back to `previous` in one call.

Every step emits an **event** (the audit log) and updates Prometheus metrics. The whole loop is
covered by integration tests (`tests/integration/test_closed_loop.py` with the core only, and
`test_closed_loop_api.py` through the API and the worker).

## 6. Job lifecycle

```mermaid
stateDiagram-v2
  [*] --> queued: enqueue
  queued --> running: atomic claim by a worker
  queued --> cancelled: cancel
  running --> succeeded: handler returns a result
  running --> failed: exception, traceback stored
  running --> failed: worker heartbeat lost
  running --> cancelled: cancel requested, stops at a safe point
  succeeded --> [*]
  failed --> [*]
  cancelled --> [*]
```

* **Atomic claim.** `UPDATE jobs SET status='running', worker_id=… WHERE id=:id AND
  status='queued'` — only one worker's update affects the row, on SQLite and Postgres alike. A
  test races three threads for the same job. See [ADR 0003](adr/0003-db-backed-job-queue.md).
* **Logs and progress.** A thread-filtered log handler streams each job's log lines into
  `jobs.logs` while it runs; handlers report `progress` from 0 to 1. The console polls both.
* **Cooperative cancel.** Cancelling a queued job is immediate; a running job gets
  `cancel_requested` and checks it between steps.
* **Heartbeats.** Workers write `worker_heartbeats`; running jobs of a worker silent for two
  minutes are marked failed. `/system/health` reports the worker as down without heartbeats.
* **Job types:** `train`, `drift_check`, `retrain_pipeline`, `simulate_traffic`, `seed_demo`,
  `batch_predict`.
  **Triggers:** `manual`, `api`, `schedule`, `drift`, `seed`.

### Alert delivery

```mermaid
sequenceDiagram
  participant S as Any service (API or worker)
  participant DB as Application database
  participant D as Alert thread (worker)
  participant H as Webhook
  S->>DB: event + one alert_deliveries row per matching channel (same transaction)
  loop every poll interval
    D->>DB: claim the next due row (60 s lease)
    D->>H: POST, signed when the channel has a secret
    alt 2xx
      D->>DB: delivered
    else 408, 425, 429, 5xx, no connection
      D->>DB: due again after 30 s, 2 min, 10 min, 1 h, then failed
    else any other answer
      D->>DB: failed
    end
  end
```

The outbox row commits or rolls back with its event, so an alert is neither lost nor sent for
something that did not happen. A worker that dies in the middle of a delivery loses its lease and
the alert is sent again: delivery is *at least once*. Finished rows are deleted after 30 days.

## 7. Data model

The application database (SQLAlchemy 2.0, migrations with Alembic, identical on SQLite and
Postgres; all timestamps timezone-aware UTC). Model versions, runs and metrics live in MLflow;
the `ml_models.name` column equals the MLflow registered-model name.

```mermaid
erDiagram
  alert_channels ||--o{ alert_deliveries : "sends"
  events ||--o{ alert_deliveries : "is sent as"
  users ||--o{ api_keys : owns
  datasets |o--o{ ml_models : "is reference of"
  ml_models ||--|| policies : "configured by"
  ml_models ||--o{ predictions : serves
  ml_models ||--o{ drift_reports : "monitored by"
  ml_models ||--o{ jobs : "work for"
  ml_models ||--o{ events : "audited in"
  ml_models ||--o{ datasets : "owns"
  jobs |o--o{ drift_reports : produces
  ml_models ||--o{ shadow_tests : "tries candidates in"
  shadow_tests ||--o{ shadow_predictions : records
  predictions ||--o{ shadow_predictions : "answered again in"

  users {
    int id PK
    string email UK
    string name
    string hashed_password "bcrypt"
    string role "viewer, editor or admin"
    bool is_active
    datetime created_at
    datetime last_login_at
  }
  api_keys {
    int id PK
    int user_id FK
    string name
    string prefix "first 8 chars, shown in UI"
    string hashed_key UK "SHA-256"
    datetime last_used_at
    datetime revoked_at
  }
  ml_models {
    int id PK
    string name UK "= MLflow registered model"
    string display_name
    string task "classification"
    string dataset "builtin name or dataset:id"
    json schema "features, target, class_names"
    int reference_dataset_id FK
    datetime archived_at "null while in use"
  }
  datasets {
    int id PK
    string name
    string model_name
    string kind "reference, training or upload"
    string path "file under DATA_DIR"
    int n_rows
    json columns
    json profile
  }
  predictions {
    string id PK "uuid"
    string model_name
    int model_version
    json features
    string prediction "class name"
    json probabilities
    float latency_ms
    string source "api, ui or simulator"
    datetime created_at
    string label "ground truth, nullable"
    datetime label_at
  }
  jobs {
    int id PK
    string type
    string model_name
    string status
    string trigger
    json params
    json result
    text logs
    float progress
    string worker_id
    bool cancel_requested
  }
  drift_reports {
    int id PK
    string model_name
    int model_version
    int job_id
    datetime window_start
    datetime window_end
    bool dataset_drift
    float drift_share
    json result "full per-feature result"
  }
  events {
    int id PK
    string type "model.promoted, drift.detected, ..."
    string severity
    string model_name
    string title
    json payload
    string actor
    datetime created_at
  }
  policies {
    int id PK
    string model_name UK
    bool enabled
    int drift_check_interval_minutes
    int window_hours
    float psi_threshold
    bool auto_retrain
    bool auto_promote
    string promotion_metric
    float promotion_min_delta
  }
  shadow_tests {
    int id PK
    string model_name
    int version "the candidate"
    int champion_version "when it started"
    string status "running, stopped or completed"
    float sample_rate
    int max_requests "nullable"
    datetime ends_at "nullable"
    string origin "manual or gate"
    int requests_sampled
    int dropped
    int errors
    json result "frozen at the end"
  }
  shadow_predictions {
    int id PK
    int test_id FK
    string prediction_id FK
    string prediction "the candidate's class"
    bool agrees
    float latency_ms
  }
  alert_channels {
    int id PK
    string name
    string kind "slack or webhook"
    text url "write-only in the API"
    text secret "write-only, nullable"
    string min_severity
    json event_types "empty = all"
    bool enabled
    text last_error
  }
  alert_deliveries {
    int id PK
    int channel_id FK
    int event_id FK
    string status "pending, delivered or failed"
    int attempts
    datetime next_attempt_at "also the lease"
  }
  worker_heartbeats {
    string worker_id PK
    datetime last_seen_at
    int current_job_id
  }
```

Relationships to `ml_models` other than the reference dataset are logical (by `model_name`), not
foreign keys: predictions, jobs, reports and events must survive independently of a model row
and are queried by name with dedicated indexes (`predictions(model_name, created_at)`,
`drift_reports(model_name, created_at)`, `jobs(status, created_at)`). The diagram shows the main
columns; the authoritative definition is
[`backend/src/driftwise/db/models.py`](../backend/src/driftwise/db/models.py).

## 8. Model registry: aliases and tags

MLflow deprecated model *stages*; Driftwise uses **aliases** — mutable pointers to versions —
and tags ([ADR 0001](adr/0001-mlflow-aliases-over-stages.md)). Serving always loads
`models:/<name>@champion`.

```mermaid
flowchart LR
  v1["v1<br/>archived"] ~~~ v2["v2<br/>rejected"] ~~~ v3["v3<br/>archived"] ~~~ v4["v4<br/>champion"] ~~~ v5["v5<br/>candidate"]
  P(["@previous"]) --> v3
  C(["@champion"]) --> v4
  H(["@challenger"]) --> v5
```

| Alias | Points at | Moved by |
|---|---|---|
| `champion` | the version serving traffic | promote, rollback |
| `challenger` | the newest candidate awaiting a decision | every training run; cleared on promote/reject |
| `previous` | the champion before the current one | promote (old champion), rollback (swaps) |

| Tag on a version | Meaning |
|---|---|
| `driftwise.status` | `candidate` → `champion` → `archived`, or `rejected` |
| `driftwise.reason` | gate reason code or the human's reason |
| `driftwise.promoted_at`, `driftwise.promoted_by`, `driftwise.rejected_at` | when and who |
| `driftwise.trigger` | `manual`, `schedule`, `drift`, `api`, `seed` |
| `driftwise.algorithm`, `driftwise.n_train`, `driftwise.n_production_rows` | training summary |

Each training run is logged in the experiment `driftwise/<model>` with params, metrics,
`confusion_matrix.json`, `feature_importance.json`, `schema.json` and the model (skops format,
with a signature and an input example). Runs carry `driftwise.model_name` and
`driftwise.model_version` tags, so runs and versions link both ways.

## 9. Security model

| Concern | Implementation |
|---|---|
| **Passwords** | bcrypt cost 12 (inputs above bcrypt's 72-byte limit are SHA-256 pre-hashed). Minimum 8 characters. A dummy bcrypt check runs for unknown e-mails, so timing does not reveal which accounts exist. |
| **Console sessions** | JWT (HS256 only — `none` and other algorithms are rejected) signed with `DRIFTWISE_SECRET_KEY`, `typ=access`, required `exp`/`iat`/`sub`, 12-hour default lifetime; sent as `Authorization: Bearer`. A password change sets `users.password_changed_at` and revokes every older token (`401 token_revoked`). Expired or invalid tokens return `401` and the console signs the user out. |
| **Machine access** | API keys `dw_` + 32 URL-safe random characters, shown once. Only the **SHA-256 digest** is stored (plus an 8-character display prefix); requests are looked up by digest and re-checked in constant time, so the plaintext never touches the database; `last_used_at` is recorded; revocation is immediate. A key acts with its owner's *current* role, but session-only routes (`/api-keys`, `/users`, `/alert-channels`, `/auth/password`) answer `403 session_required` to any key, so a leaked key cannot mint a successor or manage users. |
| **Authorization** | Ordered roles `viewer` < `editor` < `admin`, enforced per endpoint by a single dependency (`require_role`); the role is read from the database on every request. Two integration tests enumerate every OpenAPI operation: one fails if a route answers without credentials, the other checks each route's minimum role against SPEC §7. |
| **Account safety** | Login errors do not reveal whether an email exists; 5 failures for one e-mail from one address within 5 minutes → `429 rate_limited` with `Retry-After` (in-process sliding window); disabled users are rejected; you cannot delete yourself or remove the last admin. |
| **Production guard** | With `DRIFTWISE_ENVIRONMENT=production` the API refuses to start without an explicit secret key and admin password, with a short, repetitive or placeholder secret key (including the compose default), with the development or a short admin password, or with `CORS_ORIGINS=*`. |
| **HTTP layer** | Request bodies limited while streaming (`MAX_REQUEST_MB`, uploads `MAX_UPLOAD_MB` + 1 MB → `413`); security headers on every API response (`nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, deny-all CSP, `no-store` under `/api/v1`); generic `500` bodies; safe request ids; log lines escape control characters. |
| **Model artifacts** | Models are loaded from MLflow only as skops files with Driftwise's own type allow-list; pickle, bundled code and paths outside the model directory are refused (`500 untrusted_model`). See [ML core §9.2](ml-core.md#92-logging-a-training-run). |
| **Audit** | Lifecycle actions emit events with the actor (user email or `system`). |
| **Network** | One origin for console and API (nginx proxy, no CORS needed); CORS allow-list without credentials for other origins; `/metrics` and `/readyz` are not proxied on the web port and stay on the internal network; all host ports bind to `127.0.0.1` by default; optional Caddy overlay for HTTPS with HSTS. |
| **Browser** | Strict Content-Security-Policy, `X-Frame-Options: DENY`, `nosniff`, referrer and permissions policies; fonts self-hosted. |
| **Uploads** | Size limits in nginx and the API, CSV text only (`.csv`/`.txt`, no binary, ≤ 1,000,000 rows, ≤ 500 columns), schema validation, files stored under `DATA_DIR` with generated, unique names (never the client's path). |
| **Containers** | Non-root users in every Driftwise image (backend, MLflow, web), pinned base images, no secrets in layers. |

MLflow and the object store have no Driftwise authentication by design, and `/metrics` is
unauthenticated for Prometheus; keep them on the private network. Vulnerability reporting,
operator duties and known limitations: [SECURITY.md](../SECURITY.md).

## 10. Deployment topology

```mermaid
flowchart TB
  user(["Users and clients"]) -- "HTTPS :443" --> caddy
  subgraph vm["Single VM — Docker Compose"]
    caddy["Caddy (optional overlay)<br/>TLS · HSTS"] --> web["web :3000"]
    web --> api["api :8000"]
    worker["worker"]
    api --> pg[("postgres")]
    worker --> pg
    api --> mlflow["mlflow :5000"]
    worker --> mlflow
    mlflow --> pg
    mlflow --> obj[("objectstore :9000")]
    init["objectstore-init<br/>(one-shot)"] -.-> obj
  end
  subgraph demo["--profile demo"]
    seed["seed (one-shot)"]
    sim["simulator"]
  end
  subgraph ai["--profile mcp"]
    mcp["mcp :8090"]
  end
  subgraph nb["--profile notebooks"]
    notebooks["notebooks :8888<br/>JupyterLab"]
  end
  seed --> api
  sim --> api
  mcp --> api
  notebooks --> api
  notebooks --> mlflow
```

* **Start-up order** is enforced with health checks: `postgres` healthy → object store healthy →
  bucket created → `mlflow` healthy → `api` / `worker` → `web`.
* **State** lives in named volumes (`pgdata`, the object-store volume, `driftwise-data`) —
  backed up and restored as described in the [deployment guide](deployment.md#backups-and-restore).
* **Scaling up:** move Postgres and object storage to managed services, run several `api`
  replicas behind the proxy (serving caches are per process; promotions propagate within the TTL)
  and keep **one** worker with the scheduler (more workers with `--no-scheduler` add job
  throughput safely thanks to the atomic claim).
* **Several processes, one champion:** promotions, rollbacks and training decisions of a model take
  a database lock (`driftwise.db.locks`: an advisory lock on Postgres, a lock file next to the
  SQLite database), so a candidate is always judged against the champion it would replace.
* **Release images** are published to GHCR for `linux/amd64` and `linux/arm64` by a tag-triggered
  workflow; switch with `DRIFTWISE_IMAGE_PREFIX` / `DRIFTWISE_IMAGE_TAG`.

Sizing, TLS, backups, upgrades and the production checklist: [deployment guide](deployment.md).

## 11. Observability

| Signal | Where |
|---|---|
| Liveness / readiness | `GET /healthz` (process up), `GET /readyz` (database + MLflow; 503 when down) |
| Component health | `GET /api/v1/system/health` (database, MLflow, worker heartbeat, latencies); **Settings → System** |
| Metrics | `GET /metrics` (Prometheus): `driftwise_http_requests_total`, `driftwise_http_request_duration_seconds`, `driftwise_predictions_total`, `driftwise_prediction_latency_seconds`, `driftwise_drift_share`, `driftwise_dataset_drift`, `driftwise_jobs` |
| Logs | Text or JSON lines (`DRIFTWISE_LOG_JSON`), request ids in every access log line and stored with predictions; job logs in the database |
| Audit | `events` table, **Activity** page, `GET /api/v1/events` |

## 12. Design decisions

| ADR | Decision | Why it matters |
|---|---|---|
| [0001](adr/0001-mlflow-aliases-over-stages.md) | MLflow **aliases** instead of stages | Stages are deprecated; aliases give `champion`/`challenger`/`previous` pointers and instant rollback. |
| [0002](adr/0002-native-drift-engine.md) | **Native drift engine**, Evidently optional | Small, testable, explicit decision rule, chart-ready output, no heavy dependency on the hot path. |
| [0003](adr/0003-db-backed-job-queue.md) | **Database-backed job queue** | No extra broker (Redis/RabbitMQ); atomic claim works on SQLite and Postgres; jobs are auditable rows with logs. |
| [0004](adr/0004-react-console.md) | **React + TypeScript console** replaces Streamlit | Product-grade UX, routing, auth, accessibility, testability, a mock mode. |
| [0005](adr/0005-postgres-and-minio.md) | **Postgres** for state, **S3-compatible** storage for artifacts, SQLite for dev | Production-grade defaults with a zero-dependency dev mode. The bundled S3 server is now RustFS; MinIO remains a drop-in. |
| [0006](adr/0006-monorepo-layout.md) | **Monorepo** with `backend/` and `frontend/` | One version, one CI, contract changes land atomically. |
| [0007](adr/0007-polling-over-websockets.md) | **Polling** for live data, not WebSockets | No broker or open connections; two or three seconds of delay are fine. |

Further deliberate trade-offs, documented in the handoff logs:

* **Fair promotion gate** — the champion is re-evaluated on the candidate's hold-out instead of
  comparing against metrics logged at its own training time.
* **Auto-retrain cooldown** — prevents a persisting shift from retraining on every check.
* **Production cap of 70 %** in the training frame — the model learns the new distribution without
  forgetting the reference.
* **Migrations packaged inside the wheel** (`driftwise/db/alembic`) and applied on start-up under
  a Postgres advisory lock, so API and worker can both start first.

## 13. Extensibility points

| To add… | Change | Notes |
|---|---|---|
| A new algorithm | `core/training.py` (`ALGORITHMS`, `DEFAULT_HYPERPARAMS`, `build_pipeline`) and the hyperparameter sliders in `frontend/src/components/jobs/launch-job-dialog.tsx` | Anything scikit-learn-compatible with `predict_proba` works with serving and the gate. |
| A built-in dataset | `core/datasets.py` (`BUILTIN_DATASETS`, `load_builtin`) | Provide snake_case features with descriptions and units. |
| A drift statistic | `core/drift.py` (`FeatureDrift`, `compute_drift`, `DriftThresholds`) | Keep `to_dict()` JSON-safe; the console renders new numbers per feature. |
| A promotion metric | `core/evaluation.py` (`METRIC_DIRECTIONS`) and `services/policies.py` (`PROMOTION_METRICS`) | Direction-aware deltas follow automatically. |
| A job type | `worker/handlers.py` (handler) + `db/models.py` (`JOB_TYPES`) + the launch dialog | Handlers get a context with logging, progress and cancel checks. |
| An event type / notifications | `services/events.py` (`EVENT_TYPES`, `emit`) | Alert channels pick up new types by themselves. |
| An alert format | `services/alerts.py` (`build_body`) + `ALERT_KINDS` in `db/models.py` | One function from event to request body; retries and signing are shared. |
| An endpoint | router in `api/routers/`, schema in `api/schemas/`, service function, then `driftwise export-openapi docs/api/openapi.json` (a snapshot test enforces it), typed client in `frontend/src/lib/api/`, and an MSW handler | See [Add an endpoint](frontend.md#add-an-endpoint). |
| Another object store | environment variables only | Any S3-compatible endpoint; see [configuration](configuration.md). |
| Another database | `DRIFTWISE_DATABASE_URL` | SQLite and Postgres are tested; others supported by SQLAlchemy may work. |
| A rename / rebrand | `DRIFTWISE_APP_NAME` and `APP_NAME` in the frontend | One-line rebrand. |
