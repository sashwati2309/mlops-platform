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
