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

## Spec deviations
| Spec | Deviation | Reason |
|---|---|---|
| SPEC §3 `minio` / `minio-init` (`minio/minio`, `minio/mc`) | `objectstore` (`rustfs/rustfs:1.1.0`) / `objectstore-init` (boto3 in the MLflow image); SPEC updated for this rename as instructed | MinIO CE images are no longer published (coordinator decision). |
