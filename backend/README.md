# driftwise — backend

The Python package behind Driftwise: the **control-plane API** (FastAPI), the **job worker and
scheduler**, the **CLI**, and the pure **ML core** (`driftwise.core`, documented in
[`docs/ml-core.md`](../docs/ml-core.md)). The REST contract is in
[`docs/design/SPEC.md`](../docs/design/SPEC.md) §7; a guided tour with real requests is in
[`docs/api.md`](../docs/api.md).

```text
src/driftwise/
├── config.py       Settings (DRIFTWISE_* env vars, .env)
├── logging.py      text or JSON-lines logging
├── errors.py       domain errors → {"error": {code, message, details}}
├── metrics.py      Prometheus metrics
├── cli.py          the `driftwise` command
├── core/           ML library: schema, datasets, training, drift, promotion, registry, simulator
├── db/             SQLAlchemy 2.0 models, sessions, Alembic migrations (db/alembic)
├── services/       business logic (auth, models, serving, monitoring, training, jobs, seed …)
├── api/            app factory, routers, schemas, dependencies, middleware
└── worker/         job runner, handlers, policy scheduler
```

## Quick start (no Docker)

Requires Python 3.11 or 3.12.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -c requirements-dev.lock -e ".[dev]"   # add ",postgres" for psycopg
driftwise dev --demo               # API + in-process worker, seeded with two weeks of history
```

`driftwise dev` uses SQLite for the app database, a local MLflow store under `./.driftwise/` and
runs the worker inside the API process. It prints the URLs and the admin login:

```text
  Driftwise dev server
  API          http://localhost:8000/api/v1
  Swagger UI   http://localhost:8000/api/docs
  ReDoc        http://localhost:8000/api/redoc
  Health       http://localhost:8000/healthz
  Admin login  admin@driftwise.dev / driftwise
```

With `--demo` the seed also creates `editor@driftwise.dev` and `viewer@driftwise.dev` (same
password) and two models with versions, traffic, labels, a drift episode and the retrain it
triggered. Delete `./.driftwise/` to start from scratch.

The demo history is a replayed two-week timeline: every event, job, version and label is
backdated onto it (users and the reference datasets on its first morning, the labelled sample
upload a couple of minutes before seeding), all written by the actor `seed`. It ends with a
scheduled drift check per model at seeding time, so the scheduler's first check comes one full
interval after start-up (60 min for the iris model, 120 min for breast cancer) instead of
retraining within seconds. A manual **Run drift check** on the iris model right after seeding
still finds the drift and queues the auto-retrain: the drift-triggered retrain cooldown is one
policy window (24 h), and the seeded retrain is days old.

## CLI reference

Every command reads the same settings as the API and has `--help`.

| Command | What it does |
|---|---|
| `driftwise dev [--host] [--port] [--demo]` | Zero-config local mode (API + in-process worker, SQLite, local MLflow) |
| `driftwise api [--host] [--port] [--reload] [--workers] [--forwarded-allow-ips]` | Run the HTTP API with uvicorn (binds `127.0.0.1` unless `--host` is given; containers pass `--host 0.0.0.0`). Proxy headers are honoured only from `--forwarded-allow-ips` (env `FORWARDED_ALLOW_IPS`, default `127.0.0.1`) |
| `driftwise worker [--no-scheduler] [--once]` | Run the job worker; `--once` drains the queue and exits. Run the scheduler in one worker only |
| `driftwise migrate` | Apply database migrations (also automatic on start-up while `AUTO_MIGRATE=true`). `--to 0006` goes to one version, also backwards |
| `driftwise seed [--demo]` | Create the bootstrap admin; `--demo` adds demo users, models and history (idempotent, ~15 s) |
| `driftwise train MODEL [--algorithm] [--promote/--no-promote] [--feedback/--no-feedback]` | Train a version now (inline) and apply the promotion gate |
| `driftwise promote MODEL VERSION [--reason]` | Point the `champion` alias at a version |
| `driftwise drift MODEL [--window-hours] [--min-samples]` | Run a drift check now (queues a retrain when the policy says so) |
| `driftwise simulate MODEL [--n] [--drift] [--features] [--label-fraction] [--forever --interval]` | Send synthetic traffic through the serving path, with ground-truth labels |
| `driftwise create-user EMAIL [--role] [--name] [--password]` | Create a console user (password is prompted when omitted) |
| `driftwise reset-password EMAIL [--password]` | Set a new password (prompted when omitted), e.g. a forgotten admin password; signs that user out everywhere |
| `driftwise export-openapi PATH` | Write the OpenAPI document (no database or MLflow needed) |
| `driftwise version` | Print the version |

A typical loop from the terminal:

```bash
driftwise simulate iris-classifier --n 400 --drift 0.8 --features petal_length,petal_width
driftwise drift iris-classifier --window-hours 1     # detects drift, queues retrain_pipeline
driftwise worker --once --no-scheduler               # runs the retrain; the gate decides
```

## Configuration

All variables use the `DRIFTWISE_` prefix and may live in a `.env` file. Defaults target local
development.

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `Driftwise` | Branding (API title, `/system/info`) |
| `ENVIRONMENT` | `development` | `development`, `production` or `test` |
| `DATABASE_URL` | `sqlite:///./.driftwise/app.db` | App database (`postgresql+psycopg://user:pass@host/db` in compose) |
| `AUTO_MIGRATE` | `true` | Run Alembic migrations on API/worker start-up |
| `MLFLOW_TRACKING_URI` | `sqlite:///./.driftwise/mlflow.db` | MLflow tracking store or server URL |
| `MLFLOW_REGISTRY_URI` | = tracking URI | MLflow model registry |
| `MLFLOW_ARTIFACT_ROOT` | `./.driftwise/mlartifacts` | Artifact folder for local MLflow stores |
| `MLFLOW_UI_URL` | `http://localhost:5000` | Link shown in the console |
| `OBJECT_STORE_CONSOLE_URL` | `http://localhost:9001/rustfs/console/` | Object storage console link shown in the console (old name `MINIO_CONSOLE_URL` still read as a deprecated alias) |
| `DATA_DIR` | `./.driftwise/data` | Uploaded datasets and reference CSVs |
| `SECRET_KEY` | random per process (dev) | JWT signing key — **required in production** |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `720` | Console session length |
| `ADMIN_EMAIL` | `admin@driftwise.dev` | Bootstrap admin, created when there are no users |
| `ADMIN_PASSWORD` | `driftwise` (dev) | Bootstrap admin password — **required in production** (the dev default is rejected) |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated allowed origins |
| `RUN_WORKER_IN_PROCESS` | `false` | Run the worker as a thread in the API process |
| `WORKER_POLL_SECONDS` | `2.0` | Queue polling interval |
| `SCHEDULER_TICK_SECONDS` | `30` | How often the scheduler looks for due drift checks |
| `MODEL_CACHE_TTL_SECONDS` | `15` | How often serving re-resolves the `champion` alias |
| `MODEL_REFRESH_WAIT_SECONDS` | `1.0` | Longest a request waits for that re-check before serving the cached champion (MLflow outages never stall serving longer) |
| `DEMO_MODE` | `false` | Shows the demo banner in the console |
| `LOG_LEVEL` | `INFO` | Log level |
| `LOG_JSON` | `false` | One JSON object per log line (containers) |
| `MAX_UPLOAD_MB` | `50` | Largest accepted CSV upload |
| `MAX_REQUEST_MB` | `10` | Largest accepted request body for every other endpoint (`413` above it) |
| `LOGIN_MAX_ATTEMPTS` | `5` | Failed logins per e-mail + client IP within the window before `429` (`0` disables) |
| `LOGIN_WINDOW_SECONDS` | `300` | Sliding window and lock-out length for failed logins |

Standard MLflow/S3 variables (`MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, …) pass through.
Driftwise sets `MLFLOW_DISABLE_TELEMETRY=true` unless you set it yourself.

## How the pieces fit

* **API** (`driftwise api`) — authentication (JWT for the console, `X-API-Key` for machines),
  RBAC (`viewer` < `editor` < `admin`), the REST endpoints, Prometheus metrics at `/metrics`,
  probes at `/healthz` and `/readyz`.
* **Worker** (`driftwise worker`) — claims jobs from the `jobs` table with an atomic conditional
  `UPDATE`, streams their logs into the row, records results, and runs the policy scheduler that
  queues drift checks. Job types: `train`, `drift_check`, `retrain_pipeline`, `simulate_traffic`,
  `seed_demo`, `batch_predict`.
* **Closed loop** — predictions are logged; labels arrive as feedback; drift checks compare a
  window of traffic with the model's reference data; drift queues a retrain that learns from the
  labelled production rows; the promotion gate re-scores the champion on the candidate's hold-out
  and promotes only real improvements; serving picks the new champion up within the cache TTL.

## Security notes

The threat model and operator checklist live in the repository's `SECURITY.md`; the
implementation details are:

* **Tokens** — HS256 JWTs (`sub`, `iat`, `exp`, `typ=access`); any other algorithm, including
  `none`, is rejected. The role inside the token is informational: every request re-reads the
  user, so role changes and deactivation apply immediately. Changing a password (self-service
  `POST /auth/password`, which checks the current password and returns a fresh token; admin
  `PATCH /users/{id}`; or `driftwise reset-password`) records `password_changed_at`, revokes every
  token issued earlier (`401 token_revoked`) and emits `user.password_changed`. Wrong current
  passwords share the login throttle's settings (separate counter).
* **API keys** — only the SHA-256 digest is stored; the digest is checked with a constant-time
  compare, revoked keys and keys of disabled owners are refused, and a key acts with its owner's
  current role — except on the session-only routes (`/api-keys`, `/users`, `/auth/password`),
  which answer `403 session_required` to any key, so a leaked key cannot mint a successor.
* **Login** — unknown e-mails cost the same bcrypt work as wrong passwords, so accounts cannot be
  enumerated through timing. After `LOGIN_MAX_ATTEMPTS` failures for the same e-mail and client IP
  within `LOGIN_WINDOW_SECONDS`, `POST /auth/login` answers `429 rate_limited` with `Retry-After`
  (a success resets the count). The limiter is in-memory and per process. `driftwise api` runs
  uvicorn with `--proxy-headers` and trusts `X-Forwarded-For` only from
  `--forwarded-allow-ips` (env `FORWARDED_ALLOW_IPS`, default `127.0.0.1`); compose sets it to the
  private ranges the web container's nginx lives in, and nginx overwrites the header with the
  real client address (`docs/deployment.md#client-ip-addresses-behind-proxies`).

* **HTTP layer** — request bodies are limited while they stream (`MAX_REQUEST_MB`, uploads
  `MAX_UPLOAD_MB` + 1 MB of multipart framing) and refused with `413 payload_too_large` before
  anything is buffered or spooled to disk. Every response carries `nosniff`,
  `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and a deny-all CSP (the docs pages get
  one that lets Swagger UI/ReDoc render); `/api/v1` responses are `Cache-Control: no-store`.
  The docs pages (`api/docs.py`) load `swagger-ui-dist` and `redoc` from jsDelivr pinned to exact
  versions with SHA-384 Subresource Integrity, so a changed or tampered file is refused by the
  browser (they still need internet access). To upgrade, update the version and its hash
  together, computed from the npm package's file:
  `npm pack swagger-ui-dist@<v>` then
  `openssl dgst -sha384 -binary package/swagger-ui-bundle.js | openssl base64 -A`.
  CORS allows only `CORS_ORIGINS`, without credentials (tokens travel in headers, never cookies).
  Client `X-Request-ID` values are echoed only when they match `[A-Za-z0-9._:-]{1,64}`, and text
  logs escape line breaks in messages, so user input cannot forge log lines.
* **Untrusted input** — uploads: extension allow-list (`.csv`, `.txt`, none), binary content
  refused, at most 1,000,000 rows / 500 columns, client paths reduced to the bare file name and
  stored under a generated name in `DATA_DIR/uploads`. Predictions: unknown keys are dropped
  before the frame is built; nulls, non-numbers (booleans too), non-finite numbers (`1e999`,
  `Infinity`, `NaN`) and magnitudes beyond float32 (`1e39`) are one `422 schema_error` with a
  fixed details shape; at most 1,000 instances per request. Duplicate CSV headers are refused
  (`422 duplicate_columns`) and a failed upload never leaves a file behind. Filters use bound parameters (`LIKE` prefixes escape
  `%`/`_`); there is no string-built SQL.
* **Model artifacts** — MLflow is an unauthenticated trust boundary, so `load_model` never
  unpickles: only skops artifacts without bundled code are loaded, with Driftwise's own skops
  allow-list (the one stored in the artifact is ignored). Anything else is refused
  (`500 untrusted_model`, reason in the log). See `docs/ml-core.md` §9.
* **Production guard rails** — with `ENVIRONMENT=production` the process refuses to start unless
  `SECRET_KEY` is at least 32 characters, not repetitive and not a placeholder from an example
  file (such as the compose default), `ADMIN_PASSWORD` is set, not `driftwise` and at least 8
  characters, and `CORS_ORIGINS` does not contain `*`. Unhandled errors always answer a generic
  `500 internal_error` (the traceback goes to the log only).
* **Unauthenticated endpoints** — `/healthz`, `/readyz`, `/metrics`, `/api/v1/system/info`,
  `POST /api/v1/auth/login` and the API docs. `/metrics` exposes model names, request counts and
  latencies but no payloads or credentials. The web container does **not** proxy `/metrics` or
  `/readyz` (they answer `404` on the public port); scrape and probe the API container directly
  (`api:8000` on the compose network, `127.0.0.1:8000` on the host) — see
  `docs/deployment.md#monitoring-and-logs`.

## Windows notes

The backend runs unchanged on Windows (PowerShell), macOS and Linux:

* **Database URLs** — use forward slashes, also with a drive letter:
  `$env:DRIFTWISE_DATABASE_URL = "sqlite:///C:/Users/me/driftwise/app.db"` (the backslash form
  works too). Relative URLs (`sqlite:///./.driftwise/app.db`, the default) resolve against the
  current directory. Code that builds URLs uses `driftwise.config.sqlite_url(path)`, which turns
  any `Path` into this form. UNC paths (`\\server\share`) are not supported for SQLite.
* **Files** — every text file Driftwise writes is UTF-8 with `\n` line endings (stored datasets,
  the exported OpenAPI document), so files are byte-identical across operating systems and git
  shows no spurious diffs. Uploaded CSVs may be UTF-8 with or without a BOM (Excel's
  "CSV UTF-8") and with `\r\n` or `\n` line endings; a full Windows client path sent as the
  upload's file name is reduced to the bare name.
* **Paths** — `pathlib` everywhere; dataset paths are stored relative to `DATA_DIR` with `/`
  separators, so a `DATA_DIR` created on one OS can be mounted on another.

## Dependency lock files

`pyproject.toml` states the supported ranges; two lock files pin the exact versions that CI and
the Docker image install, for Python 3.11 and 3.12 on Linux, macOS and Windows (`uv`'s universal
resolution, with environment markers where versions differ):

| File | Contents | Used by |
|---|---|---|
| `requirements.lock` | runtime + `[postgres]` | `docker/backend.Dockerfile` (`uv pip install --constraint requirements.lock ".[postgres]"`) |
| `requirements-dev.lock` | runtime + `[postgres]` + `[dev]` | CI backend job, local development (`-c requirements-dev.lock`) |

They are *constraints*: they never add packages, they only pin what `pyproject.toml` asks for. To
refresh them (after changing a dependency, or to pick up new releases), run from the repository
root and commit both files after the test suite passes:

```bash
uv pip compile backend/pyproject.toml --extra postgres --universal --python-version 3.11 \
  -o backend/requirements.lock
uv pip compile backend/pyproject.toml --extra postgres --extra dev --universal --python-version 3.11 \
  -o backend/requirements-dev.lock
```

Add `--upgrade-package <name>` to bump a single dependency (for example after a security
advisory) while keeping everything else where it is.

The optional JupyterLab image has a third lock, `docker/notebooks/requirements.lock`, which
`docker/notebooks.Dockerfile` installs with (`--constraint requirements.lock -r requirements.in
./client`). It is compiled with `backend/requirements.lock` as constraints, so MLflow,
scikit-learn, pandas and NumPy match the platform and a model trained in a notebook loads the same
way in Driftwise. Refresh it right after the two backend locks, from the repository root:

```bash
uv pip compile docker/notebooks/requirements.in clients/python/pyproject.toml \
  -c backend/requirements.lock --universal --python-version 3.12 \
  -o docker/notebooks/requirements.lock
```

`tests/unit/test_notebooks_profile.py` fails when a package pinned in both locks has two different
versions.

## Database migrations

Migrations live in `src/driftwise/db/alembic` (shipped inside the package). They run on start-up
by default; to run them yourself:

```bash
driftwise migrate                       # uses DRIFTWISE_DATABASE_URL
alembic -c alembic.ini upgrade head     # same, via the Alembic CLI (run from backend/)
alembic -c alembic.ini revision --autogenerate -m "describe the change"   # after editing db/models.py
```

## Performance

Benchmarks live in `benchmarks/` (`python -m benchmarks.generate`, `bench_api`, `bench_predict`);
numbers and analysis are in `docs/performance.md`. With 50 k predictions the list/aggregate
endpoints answer in ~4–130 ms (median, SQLite and Postgres, on a heavily loaded 4-CPU box; the
overview is the slowest because it also asks MLflow), and a single-row prediction takes ≈ 7 ms
(logistic regression) to ≈ 15 ms (200-tree forest) in-process.

## Running the tests

```bash
pip install -e ".[dev]"
pytest                                        # unit + integration, ~1.5 min
pytest --cov=driftwise --cov-report=term      # with branch coverage, ~3 min
pytest -m "not integration"                   # fast unit tests only (~10 s)
pytest -m integration                         # everything under tests/integration
ruff check src tests && ruff format --check src tests && mypy
bandit -r src -q                              # security lint (pip install bandit); 0 issues
pip-audit --skip-editable --ignore-vuln CVE-2026-137940   # known CVEs in the installed env
```

CI's `security` job runs the same `bandit` and `pip-audit` (against the `[dev,postgres]`
environment, tools isolated with `uvx`) plus `npm audit --omit=dev --audit-level=high` for the
console. The one ignored advisory is documented next to the flag in
`.github/workflows/ci.yml` (Pillow `ImageMath`, no fixed release; Pillow arrives only via
matplotlib and Driftwise never opens images).

Every test under `tests/integration` carries the `integration` marker (added by that directory's
`conftest.py`), so the two `-m` selections above partition the suite exactly. Each test gets a
fresh SQLite app database and `DATA_DIR`; the MLflow store is shared per
session, so tests use unique model names. Notable integration tests: `test_closed_loop_api.py`
(the whole loop through the API and the worker), `test_api_rbac.py` (role matrix over every
endpoint), `test_worker.py` (claim race, cancel, log streaming, scheduler), `test_seed.py` and
`test_cli.py`.
