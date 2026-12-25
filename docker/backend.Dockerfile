# syntax=docker/dockerfile:1.7
#
# Driftwise control plane image: one image, several roles.
#   docker run driftwise/backend api        # REST API on :8000 (default)
#   docker run driftwise/backend worker     # job runner + scheduler
#   docker run driftwise/backend seed --demo
#
# Build from the repository root:
#   docker build -f docker/backend.Dockerfile -t driftwise/backend:local .
#
# Behind a TLS-intercepting proxy, pass its CA bundle as a build secret (it is
# never written into an image layer):
#   docker build --secret id=extra_ca,src=/path/to/ca.pem -f docker/backend.Dockerfile .

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.14.0

# ---------------------------------------------------------------------------
# Stage 1 — builder: resolve and install dependencies into an isolated venv.
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

ARG UV_VERSION
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

WORKDIR /src/backend

# Use the optional CA bundle for every network call in this stage.
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install "uv==${UV_VERSION}"; \
    python -m venv "$VIRTUAL_ENV"

# 1) Dependencies only (cached until pyproject.toml or the lock changes). The
#    package version lives in __init__.py, so copy that alone to let hatchling
#    build. requirements.lock pins every transitive dependency (`uv pip compile`,
#    see backend/README.md), so the same commit always builds the same image.
COPY backend/pyproject.toml backend/README.md backend/requirements.lock ./
COPY backend/src/driftwise/__init__.py ./src/driftwise/__init__.py
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi; \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --constraint requirements.lock ".[postgres]"

# 2) The application itself (fast layer, no dependency resolution).
COPY backend/ ./
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi; \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --reinstall-package driftwise . ; \
    mkdir -p /opt/app; \
    for f in alembic.ini alembic; do \
      if [ -e "$f" ]; then cp -r "$f" /opt/app/; fi; \
    done; \
    python -c "import driftwise; print('driftwise', getattr(driftwise, '__version__', 'unknown'))"

# ---------------------------------------------------------------------------
# Stage 2 — runtime: slim, non-root, no compilers, no package manager caches.
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG VERSION=dev
ARG VCS_REF=unknown
LABEL org.opencontainers.image.title="driftwise-backend" \
      org.opencontainers.image.description="Driftwise control plane: API, worker, scheduler and CLI" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/sashwati2309/mlops-platform" \
      org.opencontainers.image.licenses="NOASSERTION"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet \
    DRIFTWISE_LOG_JSON=true \
    DRIFTWISE_DATA_DIR=/data/datasets \
    DRIFTWISE_DATABASE_URL=sqlite:////data/app.db \
    DRIFTWISE_MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db \
    DRIFTWISE_MLFLOW_ARTIFACT_ROOT=/data/mlartifacts

# Unprivileged user with a fixed UID so volume permissions are predictable.
RUN set -eu; \
    groupadd --system --gid 10001 driftwise; \
    useradd --system --uid 10001 --gid driftwise --home-dir /app --shell /usr/sbin/nologin driftwise; \
    mkdir -p /app /data/datasets; \
    chown -R driftwise:driftwise /app /data

COPY --from=builder --chown=root:root /opt/venv /opt/venv
COPY --from=builder --chown=driftwise:driftwise /opt/app /app

WORKDIR /app
USER driftwise:driftwise
VOLUME ["/data"]
EXPOSE 8000

# Liveness probe without curl: stdlib only. Roles that serve no HTTP (worker,
# seed, simulator) disable it in docker-compose.yml.
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD ["python", "-c", "import os, sys, urllib.request; port = os.environ.get('DRIFTWISE_PORT', '8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["driftwise"]
CMD ["api", "--host", "0.0.0.0", "--port", "8000"]
