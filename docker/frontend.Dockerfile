# syntax=docker/dockerfile:1.7
#
# Driftwise web console: Vite build served by an unprivileged nginx that also
# proxies /api and /healthz to the control-plane API (/readyz and /metrics stay
# internal: scrape the API container directly).
#
# Build from the repository root:
#   docker build -f docker/frontend.Dockerfile -t driftwise/frontend:local .
#   # static demo with mocked API (no backend needed):
#   docker build -f docker/frontend.Dockerfile --build-arg BUILD_MODE=demo -t driftwise/frontend:demo .
#
# Behind a TLS-intercepting proxy, pass its CA bundle as a build secret:
#   docker build --secret id=extra_ca,src=/path/to/ca.pem -f docker/frontend.Dockerfile .

ARG NODE_VERSION=22
ARG NGINX_VERSION=1.31

# ---------------------------------------------------------------------------
# Stage 1 — build the single-page app.
# ---------------------------------------------------------------------------
FROM node:${NODE_VERSION}-alpine AS build

ENV CI=true \
    npm_config_fund=false \
    npm_config_audit=false \
    npm_config_update_notifier=false

WORKDIR /app

# Dependencies first so they are cached until the lockfile changes.
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.npm \
    set -eu; \
    if [ -s /run/secrets/extra_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/extra_ca; fi; \
    npm ci

COPY frontend/ ./

# production: talks to the real API through nginx.
# demo:       mock API (MSW) baked in; runs with no backend at all.
ARG BUILD_MODE=production
RUN set -eu; \
    case "$BUILD_MODE" in \
      production) npm run build ;; \
      demo)       npm run build:demo ;; \
      *) echo "BUILD_MODE must be 'production' or 'demo' (got '$BUILD_MODE')" >&2; exit 1 ;; \
    esac; \
    test -f dist/index.html

# ---------------------------------------------------------------------------
# Stage 2 — serve with nginx as UID 101, listening on 8080.
# ---------------------------------------------------------------------------
FROM nginxinc/nginx-unprivileged:${NGINX_VERSION}-alpine AS runtime

ARG VERSION=dev
ARG VCS_REF=unknown
ARG BUILD_MODE=production
LABEL org.opencontainers.image.title="driftwise-frontend" \
      org.opencontainers.image.description="Driftwise web console (React SPA on nginx)" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/sashwati2309/mlops-platform" \
      org.opencontainers.image.licenses="NOASSERTION" \
      dev.driftwise.build-mode="${BUILD_MODE}"

# Runtime knobs (rendered into the nginx config at start-up).
# The request-body limit is derived at start-up from DRIFTWISE_MAX_UPLOAD_MB
# (default 50) + 1 MB unless DRIFTWISE_MAX_UPLOAD_SIZE is set; see
# docker/nginx/entrypoint.d/15-driftwise-env.envsh.
ENV DRIFTWISE_API_UPSTREAM=api:8000 \
    DRIFTWISE_MAX_UPLOAD_MB=50 \
    DRIFTWISE_TRUSTED_PROXIES="" \
    DRIFTWISE_CSP="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; manifest-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'" \
    NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1 \
    NGINX_ENTRYPOINT_WORKER_PROCESSES_AUTOTUNE=1

COPY docker/nginx/templates/ /etc/nginx/templates/
COPY --chmod=0755 docker/nginx/entrypoint.d/ /docker-entrypoint.d/
COPY --from=build --chown=nginx:root /app/dist/ /usr/share/nginx/html/

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=4s --start-period=10s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8080/web-healthz || exit 1
