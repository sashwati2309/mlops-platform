# syntax=docker/dockerfile:1.7
#
# Optional JupyterLab workspace (compose profile `notebooks`, `make notebooks`): JupyterLab with the
# Driftwise Python client, MLflow, scikit-learn, pandas and matplotlib, and the example notebooks.
#
# A notebook can run any code, so this image gets no database password and no storage key. It talks
# to Driftwise through the API with an API key, and to MLflow through its server. It needs its own
# token or password (docker/notebooks/start.py never starts it without one).
#
# Build from the repository root:
#   docker build -f docker/notebooks.Dockerfile -t driftwise/notebooks:local .
#
# Behind a TLS-intercepting proxy, pass its CA bundle as a build secret (see backend.Dockerfile):
#   docker build --secret id=extra_ca,src=/path/to/ca.pem -f docker/notebooks.Dockerfile .

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.14.0

FROM python:${PYTHON_VERSION}-slim AS builder

ARG UV_VERSION
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv

WORKDIR /src
# docker/notebooks/requirements.in lists what the workspace adds. docker/notebooks/requirements.lock
# pins the whole tree and was compiled with backend/requirements.lock as constraints, so the
# libraries a model depends on get the same versions as in the platform. Refresh both locks together
# (backend/README.md, "Lock files").
COPY docker/notebooks/requirements.in docker/notebooks/requirements.lock ./
COPY clients/python/pyproject.toml clients/python/README.md ./client/
COPY clients/python/src ./client/src
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then \
      export PIP_CERT=/run/secrets/extra_ca SSL_CERT_FILE=/run/secrets/extra_ca; \
    fi; \
    pip install --no-cache-dir "uv==${UV_VERSION}"; \
    python -m venv "$VIRTUAL_ENV"; \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --constraint requirements.lock \
      -r requirements.in ./client; \
    "$VIRTUAL_ENV/bin/jupyter" lab --version > /dev/null; \
    "$VIRTUAL_ENV/bin/python" -c "import driftwise_client, mlflow, sklearn, pandas, matplotlib"

FROM python:${PYTHON_VERSION}-slim AS runtime

ARG VERSION=dev
ARG VCS_REF=unknown
LABEL org.opencontainers.image.title="driftwise-notebooks" \
      org.opencontainers.image.description="Optional JupyterLab workspace next to Driftwise" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/sashwati2309/mlops-platform" \
      org.opencontainers.image.licenses="NOASSERTION"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HOME=/home/driftwise \
    MPLCONFIGDIR=/home/driftwise/.config/matplotlib

RUN set -eu; \
    groupadd --system --gid 10001 driftwise; \
    useradd --system --uid 10001 --gid driftwise --create-home --home-dir /home/driftwise \
      --shell /bin/bash driftwise; \
    install -d -o driftwise -g driftwise /home/driftwise/work

COPY --from=builder --chown=root:root /opt/venv /opt/venv
COPY --chown=root:root notebooks/ /opt/driftwise/examples/
COPY --chown=root:root docker/notebooks/start.py /opt/driftwise/start.py

USER driftwise:driftwise
WORKDIR /home/driftwise/work
EXPOSE 8888

# GET /api answers without a sign-in and says nothing but the version.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8888/api', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["python", "/opt/driftwise/start.py"]
