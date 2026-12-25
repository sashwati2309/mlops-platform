# syntax=docker/dockerfile:1.7
#
# MLflow 3.x tracking server + model registry for Driftwise, with the Postgres
# driver (psycopg 3) and boto3 for S3 artifact storage (RustFS, MinIO, AWS S3, ...).
#
# Built on python:3.12-slim rather than ghcr.io/mlflow/mlflow so the image runs
# as a non-root user, pins every dependency in docker/mlflow/requirements.txt
# (watched by Dependabot) and builds wherever PyPI is reachable.
#
# The same image runs the one-shot `objectstore-init` service, which creates the
# artifact bucket with docker/mlflow/create_bucket.py.
#
# Build from the repository root:
#   docker build -f docker/mlflow.Dockerfile -t driftwise/mlflow:local .

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

COPY docker/mlflow/requirements.txt /tmp/requirements.txt
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    python -m venv "$VIRTUAL_ENV"; \
    pip install -r /tmp/requirements.txt; \
    mlflow --version

FROM python:${PYTHON_VERSION}-slim AS runtime

ARG VERSION=dev
ARG VCS_REF=unknown
LABEL org.opencontainers.image.title="driftwise-mlflow" \
      org.opencontainers.image.description="MLflow tracking server and model registry for Driftwise (Postgres + S3)" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/sashwati2309/mlops-platform" \
      org.opencontainers.image.licenses="NOASSERTION"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet \
    AWS_DEFAULT_REGION=us-east-1 \
    AWS_S3_ADDRESSING_STYLE=path

RUN set -eu; \
    groupadd --system --gid 10002 mlflow; \
    useradd --system --uid 10002 --gid mlflow --create-home --home-dir /home/mlflow --shell /usr/sbin/nologin mlflow

COPY --from=builder /opt/venv /opt/venv
COPY docker/mlflow/create_bucket.py /opt/driftwise/create_bucket.py

USER mlflow:mlflow
WORKDIR /home/mlflow
EXPOSE 5000

# /health is exempt from MLflow's Host-header validation, so this works for any
# --allowed-hosts setting.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4).status == 200 else 1)"]

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
