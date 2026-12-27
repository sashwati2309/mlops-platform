"""FastAPI application factory.

``create_app()`` wires settings, logging, the database, error handling, metrics middleware, CORS
and every router. Its lifespan migrates the database (``AUTO_MIGRATE``), creates the bootstrap
admin and — when ``RUN_WORKER_IN_PROCESS`` is on — runs the job worker as a background thread.

Run with ``driftwise api`` or ``uvicorn --factory driftwise.api.app:create_app``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from driftwise import __version__
from driftwise.api.docs import install_docs
from driftwise.api.errors import install_error_handlers
from driftwise.api.middleware import (
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from driftwise.api.routers import (
    accuracy,
    ai,
    alerts,
    assistant,
    auth,
    batch,
    datasets,
    demo,
    events,
    experiments,
    insights,
    jobs,
    live,
    models,
    monitoring,
    overview,
    predictions,
    shadow,
    system,
)
from driftwise.config import Settings, get_settings
from driftwise.logging import configure_logging
from driftwise.services import users
from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"

DESCRIPTION = """
**Driftwise** is a self-healing MLOps control plane: train models, gate promotions, serve
predictions, collect ground truth, detect data drift and retrain on production data — on autopilot.

### Authentication
* **Console users** log in with `POST /api/v1/auth/login` and send `Authorization: Bearer <token>`.
* **Machines** send `X-API-Key: dw_...` (create keys under *Settings → API keys*). A key acts with
  the role of the user who created it, narrowed by its access level: `read` (look only), `predict`
  (also predict and send feedback) or `full`. It can have an expiry.

### Roles
`viewer` can read everything · `editor` can also train, promote, predict, send feedback, upload
datasets and edit policies · `admin` can also manage users and alert channels.

### Conventions
JSON is snake_case and timestamps are ISO-8601 UTC. Lists that can grow are paginated with
`limit` (default 50, max 500) and `offset` and return `{"items": [...], "total": n}`.
Errors always look like `{"error": {"code": "not_found", "message": "...", "details": {}}}`.
"""

TAGS = [
    {"name": "auth", "description": "Log in and inspect the current user."},
    {"name": "users", "description": "User administration (admin only)."},
    {"name": "api-keys", "description": "Machine credentials for CI, scripts and services."},
    {"name": "system", "description": "Health, readiness, metrics and product info."},
    {"name": "overview", "description": "Fleet-level KPIs and activity."},
    {"name": "models", "description": "Models, versions, promotion and rollback."},
    {
        "name": "predictions",
        "description": "Online and batch serving, prediction log and feedback.",
    },
    {"name": "monitoring", "description": "Drift reports, timelines and checks."},
    {"name": "jobs", "description": "Background jobs: training, drift checks, retraining."},
    {"name": "experiments", "description": "MLflow experiments and runs."},
    {"name": "datasets", "description": "CSV uploads, profiles and reference data."},
    {"name": "policies", "description": "Per-model automation policies."},
    {
        "name": "shadow",
        "description": "Shadow tests: a challenger scores live requests before it is approved.",
    },
    {"name": "events", "description": "Audit and activity log."},
    {"name": "alerts", "description": "Outgoing webhooks for events (admin only)."},
    {
        "name": "ai",
        "description": "AI connection (admins), insights and the assistant. Off by default.",
    },
]


def create_app(settings: Settings | None = None, *, ctx: AppContext | None = None) -> FastAPI:
    """Build the Driftwise API application."""
    settings = settings or (ctx.settings if ctx else get_settings())
    configure_logging(settings.log_level, json_logs=settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        context: AppContext = app.state.ctx
        if settings.auto_migrate:
            context.migrate()
        with context.db.session() as session:
            users.ensure_bootstrap_admin(session, settings)
        worker_thread = None
        if settings.run_worker_in_process:
            from driftwise.worker.runner import WorkerThread

            worker_thread = WorkerThread(context)
            worker_thread.start()
            logger.info("In-process worker started")
        logger.info("%s API %s ready (%s)", settings.app_name, __version__, settings.environment)
        try:
            yield
        finally:
            if worker_thread is not None:
                worker_thread.stop()
            if owns_ctx:
                context.close()

    owns_ctx = ctx is None
    app = FastAPI(
        title=f"{settings.app_name} API",
        version=__version__,
        summary="Self-healing MLOps — train, ship, monitor and retrain models on autopilot.",
        description=DESCRIPTION,
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=None,  # served by install_docs() with pinned, integrity-checked assets
        redoc_url=None,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    app.state.ctx = ctx or AppContext(settings)
    app.state.settings = settings

    install_docs(app, openapi_url=f"{API_PREFIX}/openapi.json", title=app.title)
    install_error_handlers(app)
    # Middleware added last runs first: security headers wrap everything (also CORS and 413
    # answers), then CORS, then request ids / metrics / access logs, then the body limit.
    mib = 1024 * 1024
    app.add_middleware(
        BodySizeLimitMiddleware,
        default_limit=settings.max_request_mb * mib,
        # Multipart framing adds a little on top of the file itself.
        upload_limit=settings.max_upload_mb * mib + mib,
        upload_paths=(f"{API_PREFIX}/datasets", f"{API_PREFIX}/batch-predictions"),
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        # Credentials travel in the Authorization / X-API-Key headers, never in cookies, so
        # credentialed CORS is unnecessary (and would be dangerous with a broad origin list).
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
        max_age=600,
    )
    app.add_middleware(SecurityHeadersMiddleware)

    app.include_router(system.ops_router)
    for module in (
        auth,
        alerts,
        system,
        events,
        overview,
        live,
        models,
        predictions,
        batch,
        shadow,
        monitoring,
        accuracy,
        demo,
        jobs,
        experiments,
        datasets,
        ai,
        insights,
        assistant,
    ):
        app.include_router(module.router, prefix=API_PREFIX)
    return app
