# Handoff log — workstream `infra` (Phase 4: platform, DevEx, CI)

Branch `wip/infra`. One entry per task, newest at the bottom. Task IDs refer to
[`docs/ROADMAP.md`](../ROADMAP.md) Phase 4. All compose dry runs in this log used the
project name `-p infra-test` and image tag `infra-test` so they never touched other
workstreams' containers, images or volumes.

**Sandbox notes that shaped the tests.** Containers here reach PyPI/npm only through a
TLS-intercepting proxy, so every build was run with the proxy CA passed as a BuildKit
secret (`--secret id=extra_ca,src=$HOME/.ccr/ca-bundle.crt`). The Dockerfiles support
that secret as a first-class, optional feature (corporate proxies) and the CA never lands
in an image layer. `ghcr.io` blobs, `quay.io` and the GitHub API are blocked here, and
`minio/minio` / `minio/mc` no longer exist on Docker Hub (see P4-04).

---

### P4-01 — Backend image (`docker/backend.Dockerfile`, `.dockerignore`)  (2026-12-20)
**What:** Multi-stage image. Builder installs `uv` and resolves `backend[postgres]` into
`/opt/venv` in two layers (dependencies keyed on `pyproject.toml` + `__init__.py`, then the
application with `--no-deps`), copies `alembic.ini`/`alembic/` to `/app` when they exist.
Runtime is `python:3.12-slim`, non-root user `driftwise` (UID/GID 10001), `/data` volume,
`ENTRYPOINT ["driftwise"]`, `CMD ["api", "--host", "0.0.0.0", "--port", "8000"]`,
stdlib-only `HEALTHCHECK` on `/healthz` (honours `DRIFTWISE_PORT`), OCI labels
(`VERSION`, `VCS_REF` build args) and container-friendly env defaults: `LOG_JSON=true`,
SQLite/MLflow/data paths under `/data` so a bare `docker run … dev` works with a volume.
Root `.dockerignore` keeps the context to ~128 KB and excludes `.env*`, keys, `.driftwise`,
venvs, `node_modules`, `frontend/dist`, legacy `src/`, data and docs.
**Why:** One image for api / worker / seed / simulator (SPEC §3); small, reproducible,
unprivileged, cache-friendly rebuilds.
**Tests / dry run:**
- `docker buildx build --load --secret id=extra_ca,src=… -f docker/backend.Dockerfile -t driftwise-infra-test/backend:dev .` → success (62 s cold).
- `docker run --rm --entrypoint python … -c "import driftwise, mlflow, psycopg, sqlalchemy, fastapi"` → `ok 1.0.0 3.18.2 3.3.10`.
- `id` inside → `uid=10001(driftwise)`; `/app` and `/data` owned by `driftwise`; `driftwise` console script at `/opt/venv/bin/driftwise`.
- `docker run --rm … --help` → `ModuleNotFoundError: driftwise.cli` — expected until the API workstream lands `cli.py`; the entry point is wired.
- Context check with a throwaway `COPY . /ctx` build and a dummy `.env` present: `.env` and `.driftwise/` absent, context 128 KB.
- Image size 1.45 GB, dominated by MLflow's full dependency set (pyarrow 173 MB, scipy, pandas, matplotlib, databricks SDK).
**Docs updated:** this file; `docs/deployment.md` / `docs/configuration.md` (P4-04 commit).
**Next / caveats:**
- Contract for the API workstream: `driftwise api` must accept `--host` and `--port` (and `--reload` for the dev override), and serve `GET /healthz`.
- Alembic: the image copies `backend/alembic.ini` and `backend/alembic/` to `/app` (the working directory). Packaging migrations inside `driftwise/` would be more robust; either works.
- Size: depending on `mlflow-skinny` + explicit scikit-learn instead of full `mlflow` would cut roughly 300 MB — backend decision.

### P4-02 — Frontend image (`docker/frontend.Dockerfile`, `docker/nginx/templates/`)  (2026-12-20)
**What:** `node:22-alpine` build stage (`npm ci` cached on the lockfile, then
`npm run build` or `npm run build:demo` chosen by `--build-arg BUILD_MODE=production|demo`,
anything else fails the build) → `nginxinc/nginx-unprivileged:1.31-alpine` runtime (UID
101, port 8080). The nginx config is an envsubst template rendered at start-up:
- SPA fallback (`try_files $uri $uri/ /index.html`), but a missing `/assets/*` file is a real 404.
- `/api/`, `/healthz`, `/readyz`, `/metrics` proxied to `$DRIFTWISE_API_UPSTREAM` (default
  `api:8000`) with `X-Forwarded-*` headers; `X-Forwarded-Proto` from an outer TLS proxy is kept.
- The upstream is resolved at request time via the container's resolvers
  (`NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1`), so the console starts before the API and recovers
  when the API container is replaced.
- gzip; `/assets/*` → `public, max-age=31536000, immutable`; `index.html`, deep links and
  `mockServiceWorker.js` → `no-cache`.
- Security headers on every static response: CSP (overridable via `DRIFTWISE_CSP`),
  `nosniff`, `X-Frame-Options: DENY` + `frame-ancestors 'none'`, `Referrer-Policy`,
  `Permissions-Policy`, `Cross-Origin-Opener-Policy`; `server_tokens off`.
- `client_max_body_size` from `DRIFTWISE_MAX_UPLOAD_SIZE` (default `100m`) for dataset uploads.
- `/web-healthz` for the container's own `HEALTHCHECK` (busybox `wget`).
**Why:** SPEC §3/§9: one origin for the SPA and the API (no CORS in production), deep links,
correct caching, safe defaults.
**Tests / dry run:** throwaway Vite 8 app in `/tmp/infra-fe-test` (outside the repo) with the
same `build`/`build:demo` scripts and a fake `public/mockServiceWorker.js`, plus a Python echo
server as dummy upstream on a private network (`infra-test-fe`):
- both modes build; `BUILD_MODE=bogus` fails with the explicit message.
- API down → `/api/v1/system/info` 502; echo started afterwards → 200 without restarting nginx (lazy DNS works).
- `/`, `/index.html`, `/models/iris-classifier`, `/settings/api-keys` → 200 `text/html` (SPA shell).
- `/healthz`, `/readyz`, `/metrics`, `/api/v1/models?limit=5` → proxied with path and query intact.
- `/assets/does-not-exist.js` → 404; `/healthzfoo`, `/apix` → SPA (not proxied).
- asset headers: `immutable` cache + CSP + nosniff + DENY + Referrer-Policy; deep link `no-cache`.
- 6 KB asset served with `Content-Encoding: gzip`, `Vary: Accept-Encoding`.
- `X-Forwarded-Proto: https` from the client reaches the upstream as `https`.
- 5 MB POST to `/api/v1/datasets` reaches the upstream intact.
- `DRIFTWISE_API_UPSTREAM=echo-alt:8000` override routes to the other container.
- `nginx -t` passes; process runs as `uid=101(nginx)`; demo image `HEALTHCHECK` → `healthy`; demo bundle contains the demo mode string.
- Cleaned up: containers, network and `/tmp/infra-fe-*` removed.
**Docs updated:** this file.
**Next / caveats:**
- The CSP allows only same-origin scripts, fonts and XHR (fonts are self-hosted via
  `@fontsource`, as the web workstream already does). Anything loaded from a CDN would need
  `DRIFTWISE_CSP` widened.
- Sourcemaps are built (`build.sourcemap: true` in vite.config.ts) and served; harmless for an
  open-source project.

### P4-03 — MLflow image (`docker/mlflow.Dockerfile`, `docker/mlflow/`)  (2026-12-20)
**What:** `python:3.12-slim` image with MLflow **3.18.2**, `psycopg[binary]` 3.3.10 and boto3
1.45.5 pinned in `docker/mlflow/requirements.txt` (Dependabot-watchable), non-root user
`mlflow` (UID 10002), stdlib `HEALTHCHECK` on `/health`, default `CMD mlflow server --host
0.0.0.0 --port 5000` (compose passes the full command). The image also ships
`docker/mlflow/create_bucket.py`, used by the one-shot `minio-init` service: waits for the
S3 endpoint (timeout configurable), creates `MLFLOW_ARTIFACT_BUCKET` if missing, treats an
existing/concurrently created bucket as success, exits non-zero on real errors.
MLflow 3 security middleware: the server rejects Host headers that are not localhost or a
private IP, so compose sets `MLFLOW_SERVER_ALLOWED_HOSTS` to include `mlflow` / `mlflow:*`
(the name the api/worker use) and `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS`. `/health` is exempt,
so health checks work with any setting.
**Why:** SPEC §3 (MLflow 3.x, Postgres backend store, proxied S3 artifacts).
`ghcr.io/mlflow/mlflow` blobs are blocked in this sandbox, so the documented fallback was
used — which is also the better image: non-root and fully pinned.
**Tests / dry run:**
- `docker buildx build … -f docker/mlflow.Dockerfile -t driftwise-infra-test/mlflow:dev .` → success (91 s cold), `mlflow --version` checked at build time.
- `pytest docker/mlflow` → **4 passed** (moto: creates missing bucket; idempotent on re-run; custom bucket + non-us-east-1 region; gives up with exit 1 on an unreachable endpoint).
- `ruff check` (E,F,W,I,B,UP,SIM,RUF,PT) and `ruff format --check` → clean.
- Stack test (`-p infra-test`, see P4-04 for the S3 stand-in): `docker compose up -d --wait postgres minio minio-init mlflow` → all healthy in 18.6 s, `minio-init` exited 0 (`created bucket 'mlflow-artifacts'`), Postgres lists databases `driftwise` and `mlflow`, `curl /health` → `OK 200`.
- Throwaway client container on the compose network (MLflow 3.18.2): `set_experiment` + run + `log_param/metric` + `log_artifact` → artifact URI `mlflow-artifacts:/1/<run>/artifacts`, `list_artifacts` and `download_artifacts` round-trip the JSON, object visible in the bucket via boto3 (`1/<run>/artifacts/hello.json`); registered model + version + `champion` alias set and resolved; a request with `Host: evil.example.com` → **403**.
- `docker compose run --rm minio-init` again → `already exists - nothing to do`.
- `docker compose down` + `up` → experiments persisted in Postgres.
**Docs updated:** this file; `.gitignore` anchored `/mlflow/` and `/minio-data/` to the repo
root (the unanchored legacy patterns were silently ignoring `docker/mlflow/`).
**Next / caveats:** the backend talks to `http://mlflow:5000`; when MLflow is exposed under a
public hostname, add it to `MLFLOW_ALLOWED_HOSTS`.

### P4-04 — Compose stack rewrite, `.env.example`, dev override, Caddy overlay, docs  (2026-12-20)
**What:**
- `docker-compose.yml` (project name `driftwise`): `postgres:16-alpine` (+ `docker/postgres/init.sql`
  creating the `mlflow` database), `minio` (named volume, `mc ready local` health check),
  `minio-init` (one-shot bucket creation, `service_completed_successfully` gate), `mlflow`
  (Postgres backend store, `--artifacts-destination s3://…`, `--serve-artifacts`, allowed hosts /
  CORS via env), `api`, `worker`, `web`; profile `demo` with `seed` (`seed --demo`, after `api` is
  healthy) and `simulator` (`simulate <model> --forever $DRIFTWISE_SIMULATOR_ARGS`, after `seed`
  completed). Shared backend config through YAML anchors; `init: true` for backend containers;
  log rotation (3 × 10 MB); `restart: unless-stopped`; health checks everywhere a server runs.
- Every value is `${VAR:-default}`; all host ports bind to `${DRIFTWISE_BIND_ADDRESS:-127.0.0.1}`;
  images are `${DRIFTWISE_IMAGE_PREFIX:-driftwise}/<name>:${DRIFTWISE_IMAGE_TAG:-local}` so release
  images from GHCR are a two-variable switch.
- `.env.example` documents every compose variable with the same defaults.
- `docker-compose.override.example.yml`: api `--reload` on bind-mounted `backend/` via `PYTHONPATH`,
  worker on the same source, `web-dev` (Vite HMR on :5173, `DRIFTWISE_API_URL=http://api:8000`,
  container-only `node_modules` volume), Postgres on `127.0.0.1:5432`. `docker-compose.override.yml`
  added to `.gitignore`.
- `docker/caddy/{Caddyfile,compose.caddy.yml}`: production HTTPS overlay (HSTS, compression,
  required `DRIFTWISE_DOMAIN`/`DRIFTWISE_ACME_EMAIL`, commented MLflow basic-auth block).
- Removed legacy `docker/Dockerfile.*` and `misc`; its two Windows notes are now
  `docs/deployment.md#legacy-troubleshooting` (both steps are automated).
- `docs/configuration.md` (every variable: secrets, `DRIFTWISE_*`, MLflow/S3 passthrough, nginx,
  ports/images, demo, frontend build, build secrets, production checklist) and
  `docs/deployment.md` (architecture, sizing, single VM, Caddy TLS, GHCR images, backup/restore,
  upgrading/rollback, monitoring, production checklist, troubleshooting, legacy troubleshooting).
**Why:** ROADMAP P4-04 / SPEC §3; fixes the legacy `D:/` bind mount, hard-coded secrets, missing
health checks and the manual bucket step.
**Tests / dry run:** (all with `-p infra-test`, `DRIFTWISE_IMAGE_TAG=dev`, non-default host ports)
- `docker compose config -q` → OK without `.env`, with `.env` copied from `.env.example`, with
  `--profile demo`, and with the override example; rendered config **identical** with and without
  `.env` (defaults and example in sync). `DRIFTWISE_SIMULATOR_ARGS="--rate 2 --drift 0.3"` splits
  into separate argv items.
- S3 stand-in: `minio/minio` and `minio/mc` no longer exist on Docker Hub and `quay.io` is blocked
  here, so a test-only override (outside the repo) swapped the `minio` service for `moto_server`
  on port 9000. Everything else ran unmodified.
- Infra services: see P4-03 (bucket created, MLflow healthy, experiment/artifact/alias round trip,
  foreign Host header 403, idempotent re-run, persistence across `down`/`up`).
- Full stack with a **test-only stub** `driftwise.cli` (stdlib HTTP server implementing `/healthz`,
  `/readyz`, system info, login, models, model detail, predict; `seed` touches `/data/seeded`)
  baked into a throwaway backend image, and a minimal Vite app as frontend: `docker compose up -d
  --wait` → all services healthy in 33 s, worker up (health check disabled), web healthy.
  `scripts/smoke.sh` via the web port: 6/6 checks (predict skipped before seeding).
- `DRIFTWISE_DEMO_MODE=true docker compose --profile demo up -d --wait` → `seed` exited 0 after
  `api` healthy, `simulator` started only after `seed` completed with argv
  `simulate iris-classifier --forever`, api saw `DRIFTWISE_DEMO_MODE=true`; the api read the file
  the seed container wrote (shared `driftwise-data` volume, UID 10001 can write it).
  Smoke: 6/6 incl. predict; wrong password → exit 1 with the API error shown.
- Caddy overlay with `DRIFTWISE_DOMAIN=localhost` on ports 18880/18443: `caddy fmt` and
  `caddy validate` clean; `https://localhost:18443/` 200 with HSTS + CSP + `no-cache`; HTTP → 308
  to HTTPS; missing domain/email → compose refuses with the explanatory message.
- Backup/restore exactly as documented (volume prefix adapted): backup script wrote
  `postgres.sql.gz` + two volume archives; `down -v` → `create` → restore → a probe row, MLflow
  experiments and the seeded file were back; smoke passed afterwards. The 3 `ERROR`s during
  restore are the documented "already exists" ones.
- Teardown: `docker compose -p infra-test down -v`; no `infra-test` containers or volumes remain.
**Docs updated:** `docs/configuration.md`, `docs/deployment.md`, `.env.example`, compose comments.
**Next / caveats:**
- **The real MinIO image was not pulled or run here.** The default
  `quay.io/minio/minio:latest` must be verified once on an unrestricted network (coordinator
  smoke test below). If quay.io is a problem for the owner too, set `DRIFTWISE_MINIO_IMAGE`.
- Contracts for the API workstream (see also P4-01): `driftwise worker`, `driftwise seed --demo`
  (must be **idempotent** — `docker compose --profile demo up` re-runs it), and
  `driftwise simulate <model> --forever` must default to a low rate and should tolerate a model
  that is still training (seed just finished). The simulator gets `DRIFTWISE_API_URL=http://api:8000`
  plus the DB/MLflow settings, so either transport works. The docs say the backend applies
  migrations on start-up — adjust `docs/deployment.md#upgrading` if that changes.
- Contract for the web workstream: `vite.config.ts` already honours `DRIFTWISE_API_URL`; keep it.

## Spec deviations
| Spec | Deviation | Reason |
|---|---|---|
| SPEC §3: `minio` image `minio/minio` | `quay.io/minio/minio:latest`, overridable with `DRIFTWISE_MINIO_IMAGE` | `minio/minio` no longer exists on Docker Hub (MinIO stopped publishing community images there in 2025). |
| SPEC §3: `minio-init` image `minio/mc` | runs `create_bucket.py` (boto3) in the MLflow image | `minio/mc` is gone from Docker Hub too; boto3 is provider-neutral (any S3 store) and saves an image. |
| ROADMAP P4-03: `ghcr.io/mlflow/mlflow` base | `python:3.12-slim` + pinned `mlflow==3.18.2` | ghcr blobs blocked in the sandbox (the prompt's documented fallback); also non-root and fully pinned. |
| Prompt: `docker/nginx.conf` | `docker/nginx/templates/default.conf.template` + `snippets/security-headers.conf.template` | envsubst templates for a configurable upstream/CSP; headers re-included per location. |
| SPEC §3 web port | container listens on 8080 (host 3000) | unprivileged nginx cannot bind ports below 1024. |

### P4-05 — One-command scripts: `Makefile`, `scripts/dev.sh`, `scripts/dev.ps1`, smoke tests  (2026-12-20)
**What:**
- `scripts/dev.sh` (bash) and `scripts/dev.ps1` (PowerShell 5.1 + 7, `param()` with
  `ValidateSet` tab completion, `-Yes` switch, comment-based help, coloured `Write-Host`,
  `Set-StrictMode`, native exit codes checked) expose the same commands: `up`, `demo`, `down`,
  `clean` (confirmation prompt; refuses without a TTY unless `--yes`/`-Yes`), `logs [service]`,
  `ps`, `build`, `smoke`, `setup` (backend/.venv via uv or venv + `npm ci`), `dev` (no Docker:
  `driftwise dev` + `npm run dev`, both stopped on Ctrl+C — process tree on Windows), `dev-mock`,
  `test`, `test-backend`, `test-frontend`, `test-infra`, `lint`, `format`, `doctor`
  (Docker running + Compose v2, Python ≥ 3.11 — skips the Microsoft Store alias, Node ≥ 20.19).
  `up`/`demo` print the URLs and sign-in using shell env → `.env` → defaults.
- `Makefile`: thin wrapper over `dev.sh` (one implementation per shell), `help` is the default
  goal with grouped descriptions; `SERVICE=`, `YES=1`, `SMOKE_ARGS=` variables.
- `scripts/smoke.sh` / `scripts/smoke.ps1`: wait for `/healthz` then `/readyz`, system info,
  login, list models (bare list or `{items}`), predict with `--model`/`iris-classifier`/first
  model with a champion using a payload built from the model schema; skip (not fail) prediction
  when no champion exists; green summary; `--insecure` / `-SkipCertificateCheck`; non-zero exit
  with the API's error body on failure.
- `scripts/check-powershell.ps1`: parser-based syntax check of every `*.ps1` (+ PSScriptAnalyzer
  when installed), used by CI and `test-infra`.
- PowerShell files are pure ASCII (Windows PowerShell 5.1 reads BOM-less files as ANSI) and are
  CRLF in the working tree via the existing `.gitattributes` (`git ls-files --eol` →
  `i/lf w/crlf attr/text eol=crlf`). `#Requires` sits after the help block (before it, PowerShell
  silently ignores comment-based help — found and fixed during the dry run).
**Why:** ROADMAP P4-05: one command on every OS; the owner develops on Windows.
**Tests / dry run:**
- `bash -n` + `shellcheck` 0.11 (`shellcheck-py`) on all `scripts/*.sh` → clean.
- PowerShell 7.7.1 installed from packages.microsoft.com; `check-powershell.ps1` → all three files
  parse (with LF and with CRLF line endings). PSScriptAnalyzer could not be installed (PowerShell
  Gallery blocked here) — parser check only.
- `make` (help), `make -n up|clean YES=1|logs SERVICE=api`, `make doctor`, `dev.sh doctor|help`,
  `dev.ps1 doctor|help`, unknown command (dev.sh exit 1; dev.ps1 ValidateSet error), `clean`
  without a TTY → refuses (exit 1) in both, `dev` without a venv → clear message (exit 1).
- Against the stub stack (`COMPOSE_PROJECT_NAME=infra-test`, test overrides via `COMPOSE_FILE`):
  `make up` → healthy + URLs; `make ps`; `make smoke` 6/6; `make demo` (seed exited 0, simulator
  up); `smoke.ps1` 6/6 incl. predict; wrong password → FAIL with compact API error, exit 1;
  unreachable URL → FAIL "Connection refused", exit 1; `dev.ps1 smoke` → pass; `make logs
  SERVICE=seed` streams; `dev.ps1 down` keeps the 3 volumes; `dev.ps1 demo` → up + URLs;
  `make clean YES=1` → 0 containers, 0 volumes.
- `.env` parsing for the printed URLs (quoted value, CRLF line, env override) checked in both shells.
**Docs updated:** script headers/help; CONTRIBUTING.md (P4-07) documents the commands.
**Next / caveats:** `dev`, `setup`, `test*`, `lint`, `format` were only dry-run up to their
prerequisite checks: the backend package and frontend app are not in this branch yet. Run
`make setup && make test && make lint` (or the `dev.ps1` equivalents) after the merge.

### P4-06 — CI workflow (`.github/workflows/ci.yml`)  (2026-12-20)
**What:** Triggers: push to `master`, every pull request, manual dispatch. `concurrency` cancels
superseded PR runs (master runs always finish); top-level `permissions: contents: read`.
Jobs (all with timeouts):
- **backend** — matrix Python 3.11/3.12, Postgres 16 service (`DRIFTWISE_TEST_POSTGRES_URL` exported
  for Postgres-backed integration tests), `setup-uv` with cache keyed on `backend/pyproject.toml`,
  `uv pip install --system -e ".[dev,postgres]"`, `ruff check` (GitHub annotations),
  `ruff format --check`, `mypy`, `pytest --cov` (XML + JUnit), Markdown coverage table in the job
  summary, artifacts per Python version.
- **frontend** — Node 22 with npm cache, `npm ci`, `lint`, `format:check`, `typecheck`,
  `test:coverage`, `build`, `build:demo`; coverage artifact.
- **e2e** — `npx playwright install --with-deps chromium`, `npm run test:e2e` (`CI=true`);
  report + traces uploaded on failure.
- **infra** — compose config (default, demo profile, dev override, Caddy overlay, and a diff proving
  `.env.example` = compose defaults), `bash -n` + shellcheck, `check-powershell.ps1` under `pwsh`,
  `actionlint`, `pytest docker/mlflow`.
- **docker** — Buildx builds of backend, frontend, frontend-demo and mlflow images (no push) with
  per-image GitHub Actions cache.
- **compose-smoke** (after docker) — reloads the three images from that cache under the names
  compose expects, `docker compose --profile demo up -d --no-build --wait`, `scripts/smoke.sh`,
  `ps` + logs artifact on failure, `down -v` always.
**Why:** ROADMAP P4-06 — every PR proves lint, types, tests, builds and a real stack.
**Tests / dry run:**
- `actionlint` 1.7.12 (`actionlint-py`, with shellcheck integration) → 0 findings.
- Every command of the **infra** job executed locally in sequence → all passed (4 bucket tests).
- docker / compose-smoke steps are the same builds and commands verified in P4-01…P4-05
  (`up --wait` with the demo profile, smoke 6/6 on the stub stack).
- Not executable here (no GitHub runner; backend/frontend code not in this branch): backend,
  frontend and e2e jobs. Script names match `frontend/package.json` on `wip/web` (`lint`,
  `format:check`, `typecheck`, `test:coverage`, `build`, `build:demo`, `test:e2e`).
**Docs updated:** this file; CONTRIBUTING.md (P4-07) describes the checks.
**Next / caveats:**
- **e2e** needs `frontend/playwright.config.ts` with a `webServer` that starts the mock-mode app
  (`npm run dev:mock` or a preview of `build:demo`) — web/docs workstream (P5-01).
- **backend**: if Postgres integration tests use another variable name than
  `DRIFTWISE_TEST_POSTGRES_URL`, rename it in `ci.yml`.
- `compose-smoke` waits up to 420 s for the demo seed; ROADMAP P2-17 targets < 2 min.
- Action majors pinned by tag (`checkout@v5`, `setup-python@v6`, `setup-node@v6`, `setup-uv@v7`,
  `upload-artifact@v5`, `docker/*@v3/v5/v6`); Dependabot keeps them current.

### P4-08 — Release workflow (`.github/workflows/release.yml`) — prepared, not triggered  (2026-12-20)
**What:** Triggered **only** by pushing a tag matching `v*.*.*` (no branch, PR or schedule
triggers; each job is additionally guarded by `startsWith(github.ref, 'refs/tags/v')` through
the `verify` dependency). Jobs:
1. **verify** — fails unless the tag equals `__version__` in `backend/src/driftwise/__init__.py`
   and `version` in `frontend/package.json`.
2. **images** — matrix backend/frontend/mlflow; QEMU + Buildx multi-arch (`linux/amd64`,
   `linux/arm64` for Apple-silicon users), GHCR login with `GITHUB_TOKEN` (`packages: write` on
   this job only), `docker/metadata-action` tags `{{version}}`, `{{major}}.{{minor}}`, `{{major}}`
   (not for 0.x), short SHA and `latest` (auto: stable releases only), OCI labels, `VERSION` /
   `VCS_REF` build args, provenance + SBOM attestations, GHA cache. Images:
   `ghcr.io/${{ github.repository }}/{backend,frontend,mlflow}`.
3. **github-release** — `gh release create --verify-tag --generate-notes` with a prepended block
   listing the image references and how to run them; tags with a `-` suffix become pre-releases.
   `contents: write` on this job only.
**Why:** ROADMAP P4-08. Reproducible, attested images for the deployment guide's "published
images" path; nothing publishes without an explicit tag.
**Tests / dry run:**
- `actionlint` → 0 findings (both workflows).
- The `verify` script was extracted and run against copies of the version files: `v1.0.0` → pass,
  `v1.0.1` → `::error::Tag v1.0.1 does not match: backend is 1.0.0, frontend is 1.0.0`, exit 1.
- `gh release create --help` confirms `--generate-notes` + `--notes-file` combine (notes prepended)
  and `--verify-tag`.
- No tag was created and nothing was pushed.
**Docs updated:** `docs/deployment.md#using-published-images` (P4-04 commit) documents the image
names; CONTRIBUTING.md (P4-07) documents how to cut a release.
**Next / caveats:** after the first release, make the GHCR packages public in the GitHub UI
(packages are private by default) so `docker compose pull` works without a login.

### P4-07 — Repository hygiene  (2026-12-20)
**What:**
- `.pre-commit-config.yaml`: pre-commit-hooks v6.0.0 (trailing whitespace with Markdown line
  breaks kept, end-of-file, mixed line endings, YAML/TOML, merge conflicts, large files > 1 MB,
  private keys, shebang/executable consistency), ruff v0.17.8 check + format **limited to Python
  files under `backend/`, `docker/`, `scripts/`** (ruff now also formats Python blocks inside
  Markdown — the first dry run rewrote SPEC.md's code samples, so it is scoped), shellcheck
  v0.12.0.1, local hooks for Prettier (`npm --prefix frontend exec --no -- prettier`, works on
  Windows without bash), actionlint (via `actionlint-py`) and PowerShell syntax (pwsh or Windows
  PowerShell, skipped if neither exists). `docker/ruff.toml` gives the docker/ helpers the same
  style as the backend.
- `.github/dependabot.yml`: weekly, grouped minor/patch updates for pip (`/backend`,
  `/docker/mlflow`), npm (`/frontend`), GitHub Actions, Dockerfiles (`/docker`) and compose image
  tags; Conventional Commit prefixes (`build(deps)`, `ci(deps)`).
- Issue forms (`bug_report.yml` with area/run mode/version/OS/logs, `feature_request.yml`),
  `config.yml` (blank issues off, links to private vulnerability reporting and the config docs),
  `pull_request_template.md` (summary, before/after, how, tests-run checklist, docs-updated
  checklist, Conventional Commits / secrets / Windows parity).
- `CONTRIBUTING.md` (prerequisites, `doctor`, Docker and no-Docker setup, pre-commit, layout,
  branches, Conventional Commits with `Tests:` section, PR flow, testing rules incl. "dry-run and
  test before every commit" and coverage floors, code style, docs + handoff log, releasing),
  `SECURITY.md` (private reporting via GitHub advisories, response targets, supported versions,
  security model: bcrypt, JWT, hashed API keys, RBAC, audit log, non-root containers, operator
  duties incl. changing dev-default secrets, out of scope), `CODE_OF_CONDUCT.md` (Contributor
  Covenant 2.1 summary + links), `CHANGELOG.md` (Keep a Changelog, `[1.0.0] - Unreleased`
  highlights from the roadmap).
- CI infra job now also runs `ruff` on `docker/` and validates Dependabot/issue-form schemas.
**Why:** ROADMAP P4-07 — a repository that looks and behaves like a maintained product.
**Tests / dry run:**
- `pre-commit run --all-files` (hooks cloned from GitHub) → all 16 hooks pass on this branch
  (Prettier skipped: no frontend files here). The first run exposed the Markdown and legacy
  `src/` side effects; those edits were reverted (`git checkout -- docs/design/SPEC.md src/`) and
  the ruff hooks scoped.
- `check-jsonschema` (SchemaStore schemas): dependabot, both issue forms, issue config, both
  workflows and all three compose files → valid.
- `actionlint` after the CI change → 0 findings.
- Relative links and `#anchors` in every Markdown file I own → 0 broken.
**Docs updated:** the files above.
**Next / caveats:**
- README (docs workstream, P5-04) should link CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG,
  `docs/configuration.md` and `docs/deployment.md` (ROADMAP AC "linked from README").
- `SECURITY.md` describes the security model from SPEC §7 (bcrypt, JWT, hashed keys, RBAC,
  production refuses default secrets); the P6-01 security review should confirm each claim
  against the implementation.
- Enable *Private vulnerability reporting* in the repository settings so the SECURITY.md link works.

### Integration check against the API workstream (`wip/api` @ 2ae462d)  (2026-12-20)
**What:** Built the backend image from `git archive wip/api backend` (outside this worktree —
nothing merged) and ran it in the compose stack. `driftwise.cli` does not exist on `wip/api` yet,
so a test-only override started `uvicorn driftwise.api.app:create_app --factory`.
**Results:**
- Packaged Alembic environment present in the image (`driftwise/db/alembic`, `0001_initial_schema`).
- API start-up against Postgres: `Database schema is at head`, bootstrap admin created,
  `Driftwise API 1.0.0 ready`; container healthy via the image `HEALTHCHECK`.
- Through the web container's nginx: `/readyz` 200 with `database: up (postgresql)` and
  `mlflow: up (http)` — confirms the `MLFLOW_SERVER_ALLOWED_HOSTS` setting accepts the backend's
  `mlflow:5000` Host header; `/api/v1/system/info` 200; login 200; `/api/v1/system/health`
  `degraded` only because the stub worker sends no heartbeat (expected); `/metrics` serves
  Prometheus text. `smoke.sh` passed liveness, readiness, system, login and stopped at
  `GET /api/v1/models` → 404 (router not on `wip/api` yet) — expected at this stage.
**Fixes from this check (this commit):**
- `/readyz` checks the database and MLflow only, so the smoke scripts and the deployment guide no
  longer claim it covers the worker (`/api/v1/system/health` does).
- `wip/api` commits `backend/mlflow.db`; `.dockerignore` now excludes `**/*.db`, `**/*.sqlite`,
  `**/mlruns`, `**/mlartifacts` so local state never enters an image (context probe: excluded).
  The API workstream should delete that file and the coordinator should keep it out of the merge.
**Tests / dry run:** commands above; `bash -n` + shellcheck + PowerShell parse after the edits;
`docker compose down -v` afterwards.

---

## Summary for the coordinator

### Full-stack smoke test after merging backend + frontend + infra
Run from the merged repository root (Linux/macOS shell; PowerShell equivalents in brackets):

```bash
docker compose pull minio postgres          # proves quay.io/minio/minio is reachable (never pulled in the sandbox)
make test-infra                             # compose configs, shellcheck, PowerShell parse, bucket tests
make setup && make lint && make test        # backend + frontend suites            [.\scripts\dev.ps1 setup|lint|test]
make demo                                   # build all images, start with demo data, wait for healthy
                                            #                                       [.\scripts\dev.ps1 demo]
make smoke                                  # health, readiness, login, models, predict  [.\scripts\smoke.ps1]
docker compose --profile demo ps -a         # seed: Exited (0); simulator, api, worker, web, mlflow: Up
docker compose logs minio-init seed --tail=20
make down && make up && make smoke          # data survives a restart (predict still works)
make clean YES=1                            # remove containers and volumes
```

If the demo seed takes longer than the default wait, `docker compose --profile demo up -d --wait
--wait-timeout 420` matches the CI setting.

### Contracts other workstreams must meet (all listed in the entries above)
- `driftwise api --host 0.0.0.0 --port 8000 [--reload]`, `driftwise worker`,
  `driftwise seed --demo` (idempotent), `driftwise simulate <model> --forever` (low default rate),
  `driftwise dev`; `GET /healthz` returns 200 without auth.
- Backend Postgres integration tests read `DRIFTWISE_TEST_POSTGRES_URL` in CI (rename in `ci.yml`
  if needed). Remove the committed `backend/mlflow.db` on `wip/api`.
- Frontend: keep `DRIFTWISE_API_URL` in `vite.config.ts`, add `playwright.config.ts` with a
  `webServer` for mock mode (CI `e2e` job), keep fonts self-hosted (CSP).
- README (P5-04) should link CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG,
  `docs/configuration.md`, `docs/deployment.md`; the setup guide (P5-05) can reuse
  `docs/deployment.md#legacy-troubleshooting` and the troubleshooting table.

### Environment notes
- Installed in this container for testing: PowerShell 7.7.1 (packages.microsoft.com), and in
  `/home/claude/venvs/infra`: mlflow 3.18.2, shellcheck-py, actionlint-py, pre-commit, ruff,
  pytest, moto, boto3, check-jsonschema.
- Base images pulled and left in place for reuse: `postgres:16-alpine`, `node:22-alpine`,
  `nginxinc/nginx-unprivileged:1.31-alpine`, `caddy:2-alpine`, `alpine`, `busybox:stable`,
  `python:3.12-slim`. All `driftwise-infra-test/*` images, `infra-test` containers, networks and
  volumes were removed.
