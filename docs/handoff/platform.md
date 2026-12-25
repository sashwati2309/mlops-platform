# Handoff log — workstream `platform` (wave 2: object store, real full-stack run, CI)

Branch `wip/platform`. One entry per task, newest at the bottom. Every Docker command used the
compose project name `dwstack` (and `DRIFTWISE_IMAGE_TAG=dwstack`), so no other workstream's
containers, images or volumes were touched. Image builds in this sandbox need the proxy CA as a
BuildKit secret; a test-only compose file outside the repository
(`COMPOSE_FILE=docker-compose.yml:<tmp>/build-ca.yml`, adding `build.secrets: [extra_ca]`)
provided it. Nothing else differed from what a user runs.

---

### PL-01 — Replace MinIO with RustFS as the default object store  (2026-12-20)
**What:**
- Compose: services `minio` / `minio-init` → `objectstore` / `objectstore-init`, volume
  `minio-data` → `objectstore-data`. Default image `rustfs/rustfs:1.1.0` (Apache-2.0; `1.1.0`
  has the same digest as `latest` on Docker Hub, `sha256:2b7ab5b9…`). Command
  `server /data --console-address :9001` (accepted by both RustFS and MinIO), console enabled,
  logs to stdout (`RUSTFS_OBS_LOG_DIRECTORY=""`), credentials passed as `RUSTFS_ACCESS_KEY` /
  `RUSTFS_SECRET_KEY` **and** `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` so a MinIO image is a
  drop-in. Health check: `curl -fsS http://127.0.0.1:9000/health/ready` (RustFS readiness:
  storage, IAM, locks), overridable via `DRIFTWISE_OBJECT_STORE_HEALTHCHECK`.
  `objectstore-init` now waits for `objectstore` to be **healthy** (was: started).
- New/renamed variables: `DRIFTWISE_OBJECT_STORE_{IMAGE,HEALTHCHECK,ENDPOINT,REGION,ACCESS_KEY,
  SECRET_KEY,API_PORT,CONSOLE_PORT,CONSOLE_URL}` (replacing `MINIO_ROOT_*`,
  `DRIFTWISE_MINIO_*`). `DRIFTWISE_OBJECT_STORE_ENDPOINT` feeds `MLFLOW_S3_ENDPOINT_URL`
  everywhere, so an external S3 service is a configuration change.
- Backend: setting `minio_console_url` → `object_store_console_url` (default
  `http://localhost:9001/rustfs/console/`; RustFS serves its console under that path and answers
  `403` at `/`). Env `DRIFTWISE_OBJECT_STORE_CONSOLE_URL`, with `DRIFTWISE_MINIO_CONSOLE_URL` read
  as a deprecated alias via `AliasChoices`; `validate_by_name=True` keeps the field settable by
  name in code. API field `minio_console_url` → `object_store_console_url`;
  `docs/api/openapi.json` regenerated with `driftwise export-openapi`.
- Frontend (only the four agreed files): type, mock handler, System page link labelled
  "Object storage console", page test.
- Scripts: `dev.sh` / `dev.ps1` print "Storage" with the configured console URL.
- Docs: `docs/configuration.md` (variables + new "Object storage" section: MinIO swap and
  external S3 with a tested override), `docs/deployment.md`, `SECURITY.md`, `CHANGELOG.md`,
  ADR 0005 (dated update section), SPEC §3 table + §4 row, ROADMAP P4-03/P4-04 rows,
  `backend/README.md`, `docs/api.md` sample, `docs/ml-core.md` mention.
**Why:** MinIO CE stopped publishing images in Oct 2025 and its repository was archived in
2026; `quay.io` is unreachable here and the previous default had never been run.
**Tests / dry run:**
- RustFS probe container: `/health`, `/health/ready`, `/health/live` → 200; console
  `/rustfs/console/` → 200 (`/` → 403); boto3 create bucket + put + list OK with both RUSTFS_*
  and MINIO_ROOT_* set; restart with different credentials → new keys work, old keys rejected
  (RustFS reads root credentials on every start — documented).
- `docker compose up -d --wait postgres objectstore objectstore-init mlflow` (`-p dwstack`) →
  all healthy in 19.4 s, `objectstore-init` exit 0 (`created bucket 'mlflow-artifacts'`).
- External-S3 override exactly as documented (`objectstore: profiles: [...]`,
  `objectstore-init: depends_on: !reset {}`) with a test-only stand-in S3 service, endpoint,
  credentials and bucket from env (`-p dwext`): bundled store not started, bucket `ext-bucket`
  created, MLflow healthy; `down -v` afterwards.
- `DRIFTWISE_OBJECT_STORE_HEALTHCHECK="mc ready local"` renders into the health check.
- Compose: `config -q` (default, demo, dev override, Caddy overlay) OK; config rendered with
  `.env` copied from `.env.example` is **identical** to the one without `.env`.
- Backend: `ruff check`, `ruff format --check`, `mypy` clean; `pytest --cov` → **412 passed,
  2 skipped, 97 % coverage** (new test: new name, deprecated alias, precedence, no unprefixed
  read, settable by name; system-info test asserts the new field and absence of the old one).
- Frontend: `lint`, `format:check`, `typecheck` clean; `vitest run` → 144 passed (one earlier run
  had 1 unrelated failure that did not reproduce in two further runs — see caveats).
- `ruff` + `pytest docker/mlflow` → 4 passed; `bash -n` + shellcheck clean;
  `check-powershell.ps1` → all scripts parse.
**Docs updated:** listed above.
**Next / caveats:**
- README (docs workstream) must say RustFS / "S3-compatible object storage" instead of MinIO and
  list the console at `http://localhost:9001/rustfs/console/`.
- MinIO itself could not be pulled here, so the MinIO swap is verified at the configuration
  level (shared command/credential names, health check override) but not run.
- One frontend vitest run showed a single failing test that passed in the next two full runs —
  likely timing-sensitive under load; the e2e/web owners may want to look.

### PL-02 — Remove remaining legacy files  (2026-12-20)
**What:** Deleted `requirements.txt` (pins of the removed `src/` scripts, e.g. `mlflow==2.12.1`),
`data/reference/reference.csv` and `reports/README.md` (described the removed Evidently script),
plus the now empty `data/` and `reports/` directories. Dropped their legacy patterns from
`.gitignore` (`data/production.csv`, `reports/drift_*`) and `.dockerignore` (`reports`, `src`,
`requirements.txt`, `misc`; `data` stays excluded from build contexts).
**Why:** Leftovers of the pre-1.0 scripts; the backend ships its own datasets and declares its
dependencies in `backend/pyproject.toml`.
**Tests / dry run:** `git grep` for `requirements.txt`, `reference.csv`, `reports/README`,
`data/reference` outside history docs → only `docker/mlflow/requirements.txt` (unrelated, used by
the MLflow image) and a mock artifact name in `frontend/src/mocks/db.ts`; nothing in CI,
Dockerfiles, scripts, Makefile or pre-commit. `docker compose --profile demo build` (all four
images) → success; `docker compose config -q` → OK.
**Docs updated:** this file.
**Next / caveats:** none.

### PL-03 — Real full-stack run (`make demo`), closed loop, restart, measurements  (2026-12-20)
**What:** Built every image and ran the stack exactly as a user does (`make demo`, which runs
`docker compose --profile demo up -d --build --wait`), with `COMPOSE_PROJECT_NAME=dwstack` and
`DRIFTWISE_IMAGE_TAG=dwstack`. First run: every service healthy, `seed` exit 0 (28.7 s),
simulator sending batches, worker processing jobs, scheduler queuing drift checks,
`scripts/smoke.sh` 6/6 (first time against the real backend instead of the stub CLI).
**Closed loop through nginx on :3000** (`/api/v1`, curl script kept outside the repo):
login (JWT) → list models (`iris-classifier` v3 drifting, `breast-cancer-screening` v2) →
predict 2 rows (served by v3) → feedback on one prediction → manual drift check job
(succeeded; on the restarted stack it detected drift and auto-queued `retrain_pipeline`) →
`train` job with `gradient_boosting` (succeeded in 4–6 s; the promotion gate rejected it) →
promote the new version (predictions served by it) → rollback (served by v3 again) →
`/system/health` healthy (database, MLflow, worker up).
MLflow (:5000): both registered models with `champion`/`previous` aliases, experiments
`driftwise/<model>`, 7+ runs. Object store: boto3 in a throwaway container on the compose
network listed bucket `mlflow-artifacts` with 77 objects (MLmodel, model.skops, schema,
confusion matrix, feature importance, … for every version).
**Web container:** `/`, `/models/iris-classifier`, `/settings/system`, `/monitoring/reports/1`
→ SPA shell (200, `no-cache`, CSP); `/healthz`, `/readyz`, `/api/v1/system/info`, `/api/docs`,
`/metrics` proxied; `/assets/nope.js` → 404; hashed asset gzip + `immutable` + security headers.
RustFS console reachable on `http://localhost:9001/rustfs/console/` (200).
**Restart:** `make down` (3 volumes kept) → `make up` → row counts identical
(10,281 predictions, 35 jobs, 29 drift reports, 3 users), smoke 6/6, closed loop again OK;
`make demo` on top → seed idempotent (0.1 s, skipped), `objectstore-init` idempotent;
`pwsh scripts/smoke.ps1` 6/6; finally `make clean YES=1` → no `dwstack` containers or volumes.
**Issues found and fixed (separate commits):**
1. `fix(compose)`: MLflow 3 started its GenAI job runner (~10 extra processes): mlflow used
   2.21 GiB idle → disabled by default (`MLFLOW_ENABLE_JOB_EXECUTION=false`) → 695 MiB.
2. `fix(compose)`: demo simulator sent 200 predictions / 10 s (~1.7 M rows/day) → 20 / 10 s;
   `DRIFTWISE_SIMULATOR_ARGS` still overrides.
3. `fix(seed)`: the worker's scheduler queued a real, empty drift check for a model whose
   history was still being seeded (race between `seed` and `worker`) → policy paused during
   seeding, re-enabled afterwards (also on failure), regression test added.
**Measured** (4 vCPU / 15 GB, Docker 29.10, Compose 5.8; also in `docs/deployment.md`):
| | |
|---|---|
| Image build, all images (warm layer cache) | 66–82 s |
| Cold start to healthy incl. seed (`make clean` → `make demo`) | 69.8 s first run, 63.3 s after the fixes |
| Seed duration | 28.7 s / 24.2 s |
| Warm restart (`make down` → `make up`) | 27.6 s |
| Predict via nginx, 100 sequential single-row requests | p50 30.7 ms, p95 42.0 ms, p99 46.9 ms (server `latency_ms` p50 13.1, p95 17.8) |
| Images (uncompressed) | backend 1.45 GB, mlflow 1.39 GB, frontend 108 MB, rustfs 1.1 GB, postgres 435 MB |
| Idle memory (demo running) | api 280 MiB, worker 290 MiB, simulator 232 MiB, mlflow 695 MiB, postgres 66–91 MiB, rustfs 40–83 MiB, web 6 MiB |
**Not fixed (noted):**
- Postgres logs `duplicate key … "registered_model_pk"` / `"metric_pk"` and MLflow logs
  `error ignored terminating <psycopg.Pipeline …>` during training. These come from MLflow's own
  "create, catch already-exists" registration path and its re-linking of run metrics to the
  MLflow 3 logged model; they are handled inside MLflow and harmless, just noisy.
- Swagger UI (`/api/docs`) loads its JS/CSS from cdn.jsdelivr.net (FastAPI default), so it needs
  internet access in the browser; nginx adds no CSP to proxied API responses, so it works.
- The predict path through nginx adds ~17 ms over model serving (JWT check, user lookup,
  prediction log insert, proxy); fine for the demo, an obvious place to look if latency matters.
**Docs updated:** `docs/deployment.md` (reference numbers, measured memory).
**Next / caveats:** the e2e workstream can point Playwright at a running stack with
`E2E_BASE_URL=http://localhost:3000` (see `frontend/playwright.config.ts`).

### PL-04 — CI alignment with the integrated project  (2026-12-20)
**What (`.github/workflows/ci.yml`):**
- **backend** matrix now covers both databases: Python 3.11 / SQLite, 3.12 / SQLite, 3.12 /
  Postgres. Before, `DRIFTWISE_TEST_POSTGRES_URL` was set for every job, and because
  `tests/conftest.py` then gives *every* test a Postgres database, the SQLite path (the no-Docker
  dev default) was never tested in CI. The variable is now empty for the SQLite jobs.
  Job names and artifact names include the database.
- **backend** `pytest` enforces the documented floor with `--cov-fail-under=85` (CONTRIBUTING
  said 85 % but nothing enforced it). Kept out of `pyproject.toml` on purpose so local subset
  runs with `--cov` (e.g. `scripts/dev.sh test-backend -k foo`) still pass.
- **compose-smoke** also runs `scripts/smoke.ps1` under `pwsh` against the real demo stack.
- `.gitignore`: `junit.xml` (written by the CI pytest command into `backend/`).
- `CONTRIBUTING.md`: CI job list and coverage floors match the workflow.
**Checked and already correct:** frontend script names (`lint`, `format:check`, `typecheck`,
`test:coverage`, `build`, `build:demo`, `test:e2e`); Playwright config at
`frontend/playwright.config.ts` with a `webServer` running `npm run dev:mock`; compose-smoke uses
no service names (works with `objectstore`), the demo profile, `--wait-timeout 420` (measured
cold start 63 s) and `smoke.sh --timeout 240`; `uv pip install --system -e ".[dev,postgres]"`.
**Tests / dry run (each CI step's command run locally):**
- backend, exact CI steps on **Python 3.11 + Postgres 16** (throwaway container, same
  credentials/DB as the CI service): `ruff check --output-format=github`, `ruff format --check`,
  `mypy` clean; `pytest --cov --cov-report=xml --cov-report=term-missing --junitxml=…` →
  **414 passed, 1 skipped, 97 %, 190 s**; `coverage report --format=markdown` OK.
- Python 3.11 / SQLite → 413 passed, 2 skipped (148 s); Python 3.12 / Postgres → 414 passed,
  1 skipped (233 s); exact new CI command on 3.12 / SQLite (`--cov-fail-under=85`) → 413 passed,
  "Required test coverage of 85% reached. Total coverage: 96.78%" (224 s). All well under the
  ~6 min budget. A subset run with `--cov=driftwise` fails the floor as intended.
- frontend: `lint`, `format:check`, `typecheck`, `build`, `build:demo` OK; `test:coverage`
  144 tests — see the flaky test below.
- e2e: `CI=true npm run test:e2e` in `mcr.microsoft.com/playwright:v1.66.1-noble` (same
  Playwright version as `package.json`). On this branch 6 tests fail: `getByLabel("Password")`
  also matches the new "Show password" button (strict-mode violation). `wip/e2e` already fixes
  this (`{ exact: true }`); the same command against a `git archive` of `wip/e2e` → 4 passed,
  2 skipped (opt-in screenshots), 27 s. Nothing changed here to avoid a conflict.
- infra job: all compose checks (incl. `.env.example` = defaults diff), `bash -n` + shellcheck,
  `check-powershell.ps1`, `actionlint` (0 findings), `check-jsonschema` (dependabot, issue
  forms), `ruff` + `pytest docker/mlflow` (4 passed).
- compose-smoke replayed with the CI commands (`-p dwstack`, `DRIFTWISE_DEMO_MODE=true`):
  `docker compose --profile demo up -d --no-build --wait --wait-timeout 420` → healthy in 63 s,
  `./scripts/smoke.sh --timeout 240` 6/6, `down -v`. `smoke.ps1` against the real stack 6/6
  (PL-03).
- Developer commands: `scripts/dev.sh setup` (uv venv on Python 3.12 + `npm ci`, 15 s) →
  `make lint` OK → `make test`: backend 413 passed / 97 %, frontend 1 flaky failure (below);
  `pwsh scripts/dev.ps1 lint` OK; `pwsh scripts/dev.ps1 test` → backend 413 passed, frontend
  144/144 passed; `pwsh scripts/dev.ps1 help` OK; PowerShell parser check clean.
**Docs updated:** `CONTRIBUTING.md`, this file.
**Next / caveats:**
- **Flaky frontend test (owner: web/e2e):** `src/pages/__tests__/models.test.tsx` › "creates a
  model and queues its first training job" waits for the navigation with the default 1 s
  `waitFor` timeout; under full-suite load (vitest runs files in parallel, worse with coverage)
  it failed in 3 of 4 full `test:coverage` runs here (plus 1 of 3 plain runs) and passes
  alone. It will flake in CI's `test:coverage`. Fix: `waitFor(…, { timeout: 5000 })` on line 34, or
  `configure({ asyncUtilTimeout: 5000 })` in `src/test/setup.ts`.
- Merge `wip/e2e` before relying on the CI e2e job (Password label fix).
- Python 3.11 + Postgres passes locally but is not a CI combination (3 jobs keep CI fast).

## Spec deviations
| Spec | Deviation | Reason |
|---|---|---|
| SPEC §3 `minio` / `minio-init` (`minio/minio`, `minio/mc`) | `objectstore` (`rustfs/rustfs:1.1.0`) / `objectstore-init` (boto3 in the MLflow image); SPEC updated for this rename as instructed | MinIO CE images are no longer published (coordinator decision). |

---

## Summary for the coordinator

### Verified quickstart (for the README)
```bash
git clone https://github.com/sashwati2309/mlops-platform.git && cd mlops-platform
make demo            # Windows: .\scripts\dev.ps1 demo  ·  no make: DRIFTWISE_DEMO_MODE=true docker compose --profile demo up -d --build --wait
make smoke           # Windows: .\scripts\smoke.ps1
make down            # stop, keep data   ·  make clean YES=1  deletes all data
```
| What | URL | Sign-in |
|---|---|---|
| Web console | http://localhost:3000 | `admin@driftwise.dev` / `driftwise` |
| API docs (Swagger UI) | http://localhost:8000/api/docs | — |
| MLflow UI | http://localhost:5000 | — |
| Object storage console (RustFS) | http://localhost:9001/rustfs/console/ | `driftwise` / `driftwise-dev-password` |

Local development without Docker: `make setup && make lint && make test` (Windows:
`.\scripts\dev.ps1 setup`, `lint`, `test`). First demo start: ≈ 65–80 s image build plus ≈ 63 s
to healthy with seeded data.

README must say "S3-compatible object storage (RustFS)" instead of MinIO, and the storage console
URL above (RustFS answers 403 at `/`).
