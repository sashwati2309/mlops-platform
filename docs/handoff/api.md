# Handoff log — workstream `api` (branch `wip/api`)

Scope: roadmap Phase 2 (P2-01 … P2-18): settings, logging, database + migrations, auth, the
REST API, services, the job worker and scheduler, the CLI, the demo seed and the backend tests.
The ML library (`driftwise.core`) is workstream `core`'s; this workstream merges `wip/core` and
codes against SPEC §5.

Environment for every entry: Python 3.12 venv (`uv`), FastAPI 0.168, SQLAlchemy 2.1, Alembic,
MLflow 3.18, pydantic 2.14. Commands run from `backend/` with `MLFLOW_DISABLE_AGENT_HINT=1`.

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

## Spec deviations
- **Alembic location:** the migration environment lives in `backend/src/driftwise/db/alembic/`
  (not `backend/alembic/`) so migrations ship inside the wheel/container image and run via
  `driftwise migrate` or automatically on start-up. `backend/alembic.ini` points there.
- **Additional columns/tables:** `jobs.worker_id`, `jobs.cancel_requested` (cooperative cancel of
  running jobs, which SPEC §7.6 mentions) and a `worker_heartbeats` table (worker liveness for
  `/system/health`).
- **Additional settings:** `AUTO_MIGRATE` (default `true`) and `MAX_UPLOAD_MB` (default `50`).
