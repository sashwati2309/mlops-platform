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
