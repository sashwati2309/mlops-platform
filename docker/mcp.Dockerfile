# syntax=docker/dockerfile:1.7
#
# MCP server image: the Python client with its `driftwise-mcp` command and nothing else. It talks to
# the REST API and holds no key: every caller sends their own.
#
# Build from the repository root:
#   docker build -f docker/mcp.Dockerfile -t driftwise/mcp:local .
#
# Behind a TLS-intercepting proxy, pass its CA bundle as a build secret (see backend.Dockerfile):
#   docker build --secret id=extra_ca,src=/path/to/ca.pem -f docker/mcp.Dockerfile .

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
# requirements-mcp.lock pins every dependency; clients/python/README.md says how to refresh it.
COPY clients/python/pyproject.toml clients/python/README.md clients/python/requirements-mcp.lock ./
COPY clients/python/src ./src
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then \
      export PIP_CERT=/run/secrets/extra_ca SSL_CERT_FILE=/run/secrets/extra_ca; \
    fi; \
    pip install --no-cache-dir "uv==${UV_VERSION}"; \
    python -m venv "$VIRTUAL_ENV"; \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --constraint requirements-mcp.lock ".[mcp]"; \
    "$VIRTUAL_ENV/bin/driftwise-mcp" --help > /dev/null

FROM python:${PYTHON_VERSION}-slim AS runtime

ARG VERSION=dev
ARG VCS_REF=unknown
LABEL org.opencontainers.image.title="driftwise-mcp" \
      org.opencontainers.image.description="Read-only MCP server in front of the Driftwise API" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/sashwati2309/mlops-platform" \
      org.opencontainers.image.licenses="NOASSERTION"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH

RUN set -eu; \
    groupadd --system --gid 10001 driftwise; \
    useradd --system --uid 10001 --gid driftwise --no-create-home --shell /usr/sbin/nologin driftwise

COPY --from=builder --chown=root:root /opt/venv /opt/venv

USER driftwise:driftwise
EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8090/healthz', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["driftwise-mcp"]
CMD ["--http", "--host", "0.0.0.0", "--port", "8090"]
