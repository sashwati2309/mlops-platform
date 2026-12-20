# Handoff log — workstream `api` (branch `wip/api`)

Scope: roadmap Phase 2 (P2-01 … P2-18): settings, logging, database + migrations, auth, the
REST API, services, the job worker and scheduler, the CLI, the demo seed and the backend tests.
The ML library (`driftwise.core`) is workstream `core`'s; this workstream merges `wip/core` and
codes against SPEC §5.

Environment for every entry: Python 3.12 venv (`uv`), FastAPI 0.168, SQLAlchemy 2.1, Alembic,
MLflow 3.18, pydantic 2.14. Commands run from `backend/` with `MLFLOW_DISABLE_AGENT_HINT=1`.

## Status summary (for the coordinator and the next workstreams)

* **Done:** P2-01 … P2-18, API guide + OpenAPI export, legacy `src/` removed.
* **Run it:** `cd backend && pip install -e ".[dev]" && driftwise dev --demo` → API on :8000,
  `admin@driftwise.dev` / `driftwise` (plus `editor@…` / `viewer@…` with the same password).
* **For web:** the contract is SPEC §7 plus the additive fields listed under *Spec deviations*;
  `docs/api/openapi.json` is the exact schema (kept current by a snapshot test). Demo data:
  iris is `drifting` with a recovered live-accuracy dip, breast cancer is `warning`.
* **For infra:** images should run `driftwise api`, `driftwise worker` (scheduler in one worker
  only), `driftwise seed --demo` and `driftwise simulate MODEL --forever`; migrations run on
  start-up (Postgres advisory lock makes API + worker safe). Use
  `postgresql+psycopg://…` URLs (install the `postgres` extra). `/healthz`, `/readyz` (DB + MLflow)
  and `/metrics` are unauthenticated. CI can run the suite against Postgres with
  `DRIFTWISE_TEST_POSTGRES_URL`. Legacy `docker/`, `docker-compose.yml`, `requirements.txt`,
  `data/reference/`, `reports/` and `misc` still reference the removed `src/`.
* **Known gaps:** 200-tree forest single-row latency ≈ 25 ms p95 server-side on the shared box
  (target 20 ms); MLflow prints registration lines to stdout; seeded registry versions use a
  `driftwise.created_at` tag for their backdated creation time (runs show real time).

---

### P2-01 (part), P2-02 — Settings, logging, domain errors, database and initial migration  (2026-12-20)
**What:**
- `driftwise.config.Settings` (pydantic-settings, prefix `DRIFTWISE_`, `.env` support) with every
  SPEC §4 variable. A random per-process `SECRET_KEY` and the `driftwise` admin password are used
  outside production; `ENVIRONMENT=production` refuses to start without `SECRET_KEY` and
  `ADMIN_PASSWORD` (and rejects the dev password). Helpers: `registry_uri`, `cors_origin_list`,
  `ensure_local_dirs()` (creates SQLite/MLflow/data folders).
- `driftwise.logging.configure_logging(level, json_logs=...)`: one idempotent root handler, text or
  one-JSON-object-per-line (extras such as `request_id` included), noisy libraries at WARNING.
- `driftwise.errors`: framework-agnostic domain errors (`NotFoundError`, `ConflictError`,
  `ValidationFailedError`, ...) carrying `code`, `status_code` and `details`.
- `driftwise.db`: typed SQLAlchemy 2.0 models for every SPEC §6 table, `UTCDateTime` (aware UTC on
  SQLite and Postgres), deterministic constraint naming, `Database` (engine + session factory,
  SQLite WAL/busy-timeout/foreign-keys pragmas, Postgres pre-ping), programmatic Alembic
  `upgrade()/downgrade()` with a Postgres advisory lock so API and worker can both migrate on start.
- Alembic environment + initial migration `0001` (packaged in `driftwise/db/alembic`, see deviations);
  `backend/alembic.ini` for the CLI (honours `DRIFTWISE_DATABASE_URL`).
**Why:** Every other layer (auth, services, worker, API) builds on typed settings and a portable
schema that works identically on SQLite (dev) and Postgres (compose).
**Tests / dry run:**
- `pytest tests/unit/api -q` → 25 passed (config defaults/env/production guards, JSON logging,
  `upgrade head` creates every table and is idempotent, **autogenerate diff against the models is
  empty**, downgrade to base, offline Postgres SQL renders `TIMESTAMP WITH TIME ZONE`, aware UTC
  round-trip, session rollback, WAL pragmas).
- `ruff check src tests`, `ruff format --check`, `mypy` (package) clean for the committed modules.
**Docs updated:** this file.
**Next / caveats:** Postgres migration verified with offline SQL here; executed against a real
Postgres later (see P2-18 entry).

### P2-01, P2-03, P2-04, P2-15 (+ events of P2-13) — App factory, auth, users, API keys, system  (2026-12-20)
**What:**
- `driftwise.api.app.create_app(settings=None, *, ctx=None)`: lifespan migrates (`AUTO_MIGRATE`),
  creates the bootstrap admin and optionally runs the in-process worker; Swagger `/api/docs`,
  ReDoc `/api/redoc`, OpenAPI `/api/v1/openapi.json` with tag descriptions, both security schemes
  and documented error responses; CORS; request-id + access-log + Prometheus middleware.
- Error envelope for domain errors, `HTTPException`, request validation (422 lists `fields` and
  `errors`), MLflow outages (503 `registry_unavailable`) and unhandled errors (500).
- `services.security`: bcrypt (SHA-256 pre-hash above 72 bytes), HS256 JWTs (`typ=access`),
  API keys `dw_` + 32 url-safe chars stored as SHA-256 with an 8-char display prefix.
- `services.users`: users CRUD with guards (cannot delete/deactivate yourself, cannot demote,
  deactivate or delete the last active admin), login with `last_login_at`, API keys (owner role,
  `last_used_at` stamped, revoke), bootstrap admin; `deps.require_role()` (viewer < editor < admin)
  accepting `Authorization: Bearer` or `X-API-Key`.
- `services.events` (emit + filtered pagination, prefix filters like `drift.`), `GET /events`.
- `/healthz`, `/readyz` (DB + MLflow, 503 when down), `/metrics` (HTTP counters/latency, predictions,
  prediction latency, drift share/dataset drift gauges, jobs by status refreshed from the DB at
  scrape time so they are right across processes), `/system/info` (public), `/system/health`.
- `services.context.AppContext`: settings + DB + lazy MLflow `RegistryClient` + serving cache.
**Why:** The console and machine clients need authenticated, consistently shaped endpoints before
the model lifecycle endpoints land.
**Tests / dry run:** see commit body (auth flows, error envelopes, RBAC matrix, guards, API-key
lifecycle incl. owner role and revocation, CORS preflight, OpenAPI security schemes, metrics
labels use route templates).
**Docs updated:** this file.
**Next / caveats:** Metric route labels are rebuilt from path params because FastAPI 0.16x keeps
included routes un-prefixed in `scope["route"]`.

### P2-05 … P2-14 — Model lifecycle, serving, feedback, monitoring, datasets and the job worker  (2026-12-20)
**What:**
- **Models & versions** (`services.models`, `/models...`): create from a built-in dataset or an
  uploaded one (`dataset:<id>`, optional `target`), reference data snapshotted to its own CSV
  (never overwritten), default policy, optional initial `train` job; `ModelSummary`/`ModelDetail`
  with champion/challenger refs, drift status (drifting / warning: any PSI > 0.1 or share > 0 /
  healthy / unknown), 24 h traffic and 7-day live accuracy; versions, version detail (confusion
  matrix, feature importance), compare, promote (serving cache invalidated), rollback to
  `previous`; events for every step.
- **Training & gate** (`services.training`): reference + labelled feedback → `build_training_frame`
  → `train` → `log_training_run` (tags `driftwise.trigger`, dataset info) → `decide` →
  promote / reject / leave as challenger per `auto_promote`. The champion is **re-scored on the
  candidate's hold-out** (apples-to-apples), falling back to its logged metrics.
- **Serving** (`services.serving`): thread-safe champion cache, alias re-resolution every
  `MODEL_CACHE_TTL_SECONDS`, immediate invalidation on promotion, keeps serving the cached model
  during a registry hiccup; batch predict with full probability vectors; one INSERT per request;
  409 `no_champion` (checked first), 422 `schema_error` listing missing/non-numeric/null fields;
  Prometheus counters/histograms.
- **Feedback & series** (`services.predictions`): labels as class name or index (single + bulk),
  prediction log with `labeled` filter, traffic buckets (empty buckets filled, class counts,
  mean/p95 latency) and daily live accuracy — aggregated in Python for SQLite/Postgres parity.
- **Monitoring** (`services.monitoring`): window query vs. reference, `compute_drift` with the
  policy's thresholds and prediction drift, stored report, `drift.detected` / `drift.cleared` only
  on state change, auto-queued `retrain_pipeline` (trigger `drift`) unless one is queued/running or
  a drift retrain succeeded within the policy window (cooldown); reports, detail, timeline
  (PSI per feature), fleet summary.
- **Datasets** (`services.datasets`): CSV upload (size limit, parse errors, schema validation with
  column lists), profile + 50-row preview, explicit `POST /models/{name}/reference`.
- **Overview** KPIs (+ models, recent events, 24 h hourly traffic), **experiments & runs** linked to
  model versions, **policies** with validated ranges.
- **Job system** (`services.jobs`, `driftwise.worker`): atomic claim via conditional UPDATE,
  worker loop with heartbeats and orphan recovery, per-job log capture (thread-filtered handler
  flushed by a background thread so logs stream while running), progress, cooperative cancel,
  failures store error + traceback and emit `job.failed`; handlers `train`, `drift_check`,
  `retrain_pipeline`, `simulate_traffic`; policy scheduler without duplicates; in-process worker
  thread for dev.
- **Simulation** (`services.simulation`): traffic through the real serving path (source
  `simulator`); ground truth is the true class of the sampled reference row (measurement drift via
  `generate_traffic(include_target=True)`), so accuracy genuinely drops under drift and recovers
  after retraining.
**Why:** This is the closed loop of SPEC §8 — the product's core promise.
**Tests / dry run:** closed-loop integration test (train → promote → traffic with drift + labels
→ drift detected → drift-triggered retrain with `n_production_rows > 0` → promoted because the
old champion lost accuracy on the shifted hold-out → serving switches → cooldown → events), RBAC
matrix over every endpoint, hot reload after a promotion made "elsewhere", job claim race with
three threads, cancel while running, log streaming, scheduler dedupe, in-process worker via the
app lifespan, upload validation, drift detected → cleared. Results in the commit body.
**Docs updated:** this file.
**Next / caveats:** MLflow prints "Registered model ..." lines to stdout during training (not
ours). The drift engine's false-positive rate depends on window size; small daily windows need
stricter thresholds (the demo uses PSI 0.25 / KS 0.01).

### P2-16, P2-17 — CLI and demo seed  (2026-12-20)
**What:**
- `driftwise` (Typer): `api`, `worker [--no-scheduler] [--once]` (SIGINT/SIGTERM finish the current
  job), `dev [--demo]` (SQLite + local MLflow + in-process worker; prints URLs and admin login),
  `migrate`, `seed [--demo]`, `train`, `promote`, `drift`, `simulate [--forever]`, `create-user`
  (hidden prompt), `export-openapi` (no DB/MLflow needed), `version`. `train`/`drift`/`simulate`
  queue a job and execute it inline so they work without a worker and leave a job record.
- `services.seed.seed_demo()` / `driftwise seed --demo` / `seed_demo` job: demo users
  (`editor@driftwise.dev`, `viewer@driftwise.dev`, password = `ADMIN_PASSWORD`) and a replayed
  14-day timeline with real training, serving, labels and daily drift checks, backdated:
  - *Iris classifier*: v1 random forest promoted → v2 over-regularised logistic regression rejected
    → petal measurements drift 3 days ago, live accuracy drops (≈0.95 → 0.65), the daily check
    flags drift, a drift-triggered retrain on production feedback is promoted (accuracy ≈0.89).
  - *Breast cancer screening*: v1 boosting baseline → v2 logistic regression promoted → v3 shallow
    forest rejected; mild recent drift shows as **warning**.
  - ~10k predictions (~40 % labelled), 29 drift reports, backdated jobs and a rich event history,
    a labelled-sample dataset per model. Idempotent (existing models are skipped). ~15 s.
**Why:** Recruiters and users should see a living console on first start, and every lifecycle step
must be scriptable from a terminal or CI.
**Tests / dry run:** `driftwise seed --demo` run twice in an empty directory (14 s, then 1.3 s with
both models skipped); per-day accuracy and drift reports inspected in the SQLite DB; CLI smoke tests
for every command (`--help`, inline train/promote/drift/simulate/worker, create-user prompt,
export-openapi, `api`/`dev` launch uvicorn with the right options, `simulate --forever` stops on
Ctrl-C); seed test asserts the story (statuses, triggers, dip in accuracy, idempotency, < 2 min).
**Docs updated:** `backend/README.md` (setup, CLI reference, env vars, migrations, tests).
**Next / caveats:** MLflow cannot backdate registry versions, so seeded versions carry a
`driftwise.created_at` tag that the API prefers for `created_at`; runs show their real time.

### P2-18 — Backend test suite, coverage and Postgres verification  (2026-12-20)
**What:** Unit tests (`tests/unit/api`: settings, logging, DB/migrations, security, users, policies,
events, job queue) and integration tests (`tests/integration`: auth, system, health, RBAC matrix
over 40 endpoints, models, serving, datasets, monitoring, jobs, worker, closed loop, CLI, seed).
Fixtures: fresh SQLite app DB + `DATA_DIR` per test, session-wide MLflow store with unique model
names, module-scoped app with a trained model for read-heavy modules, role-based auth helpers,
synchronous job draining. Setting `DRIFTWISE_TEST_POSTGRES_URL` runs every test against its own
throw-away Postgres database (plus a migration-parity test that only runs there).
**Why:** The owner asked for thorough, honest testing; Postgres is the production database.
**Tests / dry run:**
- `pytest tests -q --cov=driftwise` → 409 passed, 1 skipped; total coverage 97 % (branch);
  96 % excluding `driftwise.core`; lowest modules `services/serving.py` 83 % (raised later by the
  registry-outage test) and `cli.py` 88 %.
- `DRIFTWISE_TEST_POSTGRES_URL=postgresql+psycopg://postgres:pw@127.0.0.1:55432/postgres pytest
  tests/unit/api tests/integration` against `postgres:16-alpine` (container `api-pg`, removed
  afterwards) → 190 passed: migrations upgrade/downgrade, autogenerate parity, every endpoint,
  aggregations, the claim race and the closed loop all work on Postgres.
- Runtime: ~1.5 min without coverage, ~3–3.5 min with branch coverage on the shared 4-CPU box.
**Docs updated:** `backend/README.md` (running the tests).
**Next / caveats:** Branch coverage on Python 3.12 cannot use `sys.monitoring`, which roughly
doubles the runtime; CI may prefer `--cov` without branch data if speed matters.

### P2 docs — API guide, exported OpenAPI, end-to-end dry run  (2026-12-20)
**What:** `docs/api.md` (auth, roles, conventions, error codes, and every endpoint group with curl
examples and real, trimmed responses), `docs/api/openapi.json` (41 paths, exported by
`driftwise export-openapi`), and a snapshot test that fails when the committed OpenAPI is stale.
**Dry run (as requested):** in an empty directory, `driftwise dev --port 8765` in the background →
`POST /auth/login` (admin) → `driftwise seed --demo` (14.3 s) → predictions with a bearer token and
with an API key → feedback → `POST /models/iris-classifier/drift/check` → job 37 succeeded in
0.04 s with `dataset_drift=true` and queued drift retrain job 38 → job 38 trained v4 on 219
production rows and the gate **rejected** it (champion re-scored 0.9375 vs 0.9000 on the same
hold-out) → policy update, dataset upload (valid + schema mismatch), user creation, 403/409/422
examples, `/system/health` healthy with the in-process worker, `/readyz`, `/metrics` → server
stopped cleanly ("Worker … stopped after 4 job(s)"). A second run verified the Python example
(`200 setosa 200 True`) and the traffic numbers after the seed-latency fix.
**Measured latency (shared, loaded 4-CPU container):** iris random forest (200 trees) single-row
inference ≈ 7–12 ms, server-side request p95 ≈ 25 ms; breast-cancer logistic regression inference
≈ 6 ms. The P2-06 target (p95 < 20 ms) is met for linear models but not for the 200-tree forest
under this load: sklearn's per-tree dispatch dominates. See caveats.
**Docs updated:** `docs/api.md`, `docs/api/openapi.json`.
**Next / caveats:** Tokens and keys in the guide are placeholders. To speed up forest inference,
the core could train forests with fewer trees or serve a compiled model (e.g. ONNX) — not done.

### Legacy removal — `src/` replaced by the `driftwise` package  (2026-12-20)
**What:** Removed the legacy script tree after checking feature parity (ROADMAP "Legacy → new
mapping"): `src/training/train.py` → `core/training.py` + `services/training.py` (trains on
reference + labelled production data, never overwrites the reference, three algorithms);
`src/promotion/evaluate_promote.py` → `core/promotion.py` + `core/registry.py` + the gate in
`services/training.py` (aliases instead of deprecated stages, runs after every training,
`auto_promote=false` replaces the old dry-run flag); `src/inference/main.py` →
`api/routers/predictions.py` + `services/serving.py` (lazy load + hot reload, 409 instead of a crash
without a champion, one DB insert per request instead of an MLflow run per prediction, no
legacy column-name mapping needed); `src/monitoring/detect_drift.py` → `core/drift.py` +
`services/monitoring.py` (KS/PSI/JS per feature, stored history, windowed, scheduled; Evidently
HTML optional in core); `src/automation/retrain_if_drift.py` → worker scheduler +
`retrain_pipeline` job (no shelling out to Docker); `src/api/*` → `driftwise.api`;
`src/dashboard/app.py` (Streamlit) → the React console (workstream web).
**Why:** One supported code path; the old scripts relied on removed MLflow stage APIs and Docker
CLI access.
**Tests / dry run:** `grep -rn "from src\|import src" backend` → nothing; full suite green.
**Next / caveats (infra):** `docker/Dockerfile.*`, `docker-compose.yml`, `requirements.txt`,
`data/reference/`, `reports/` and `misc` are legacy and still reference `src/`; they are left for
the infra workstream to replace (legacy images will not build until then). The root `README.md`
tree still lists `src/` (README rewrite is P5-04).

## Spec deviations
- **Alembic location:** the migration environment lives in `backend/src/driftwise/db/alembic/`
  (not `backend/alembic/`) so migrations ship inside the wheel/container image and run via
  `driftwise migrate` or automatically on start-up. `backend/alembic.ini` points there.
- **Additional columns/tables:** `jobs.worker_id`, `jobs.cancel_requested` (cooperative cancel of
  running jobs, which SPEC §7.6 mentions) and a `worker_heartbeats` table (worker liveness for
  `/system/health`).
- **Additional settings:** `AUTO_MIGRATE` (default `true`) and `MAX_UPLOAD_MB` (default `50`).
- **Additional fields:** `ModelDetail.reference_dataset_id` and `initial_job_id`;
  `Job.cancel_requested`; `DriftReportSummary.job_id`;
  `POST /models` accepts an optional `target` for `dataset:<id>`; drift reports and job results
  carry `job_id` / `skipped` / `reason`; train results add `champion_metrics`,
  `champion_metrics_source`, `n_train`, `n_test`, `n_production_rows`, `algorithm`, `trigger`.
- **`GET /events` lives in its own router**; `type` also accepts a prefix ending in `.`;
  `GET /jobs` `status`/`type` accept comma-separated lists.
- **Promotion gate fairness:** the champion is re-evaluated on the candidate's hold-out set instead
  of comparing against metrics logged at its own training time (SPEC §8 says "decide(candidate,
  champion, policy)"; this is the same call with comparable inputs).
- **Auto-retrain cooldown:** no new drift-triggered retrain while a drift retrain succeeded within
  the policy's `window_hours` (otherwise a persisting shift would retrain on every check because the
  reference never changes silently).
- **Simulator ground truth:** labels are the true class of the sampled reference row (measurement
  drift) rather than a separately trained oracle — measured degradation instead of model
  disagreement.
