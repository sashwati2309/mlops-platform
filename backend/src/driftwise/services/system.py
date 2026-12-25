"""System information and component health (database, MLflow, worker)."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from driftwise import __version__
from driftwise.db.base import utcnow
from driftwise.db.models import WorkerHeartbeat

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)


def info(ctx: AppContext) -> dict[str, Any]:
    s = ctx.settings
    return {
        "app_name": s.app_name,
        "version": __version__,
        "environment": s.environment,
        "demo_mode": s.demo_mode,
        "mlflow_ui_url": s.mlflow_ui_url,
        "object_store_console_url": s.object_store_console_url,
        "max_upload_mb": s.max_upload_mb,
    }


def _component(
    status: str, latency_ms: float | None = None, detail: str | None = None
) -> dict[str, Any]:
    return {
        "status": status,
        "latency_ms": None if latency_ms is None else round(latency_ms, 3),
        "detail": detail,
    }


def check_database(ctx: AppContext) -> dict[str, Any]:
    try:
        return _component("up", ctx.db.ping(), ctx.db.dialect)
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return _component("down", detail=str(exc)[:300])


def check_mlflow(ctx: AppContext) -> dict[str, Any]:
    try:
        return _component(
            "up", ctx.registry.ping(), ctx.settings.mlflow_tracking_uri.split("://")[0]
        )
    except Exception as exc:
        logger.warning("MLflow health check failed: %s", exc)
        return _component("down", detail=str(exc)[:300])


def worker_stale_after(ctx: AppContext) -> timedelta:
    """A worker is considered alive if it heart-beat within this window."""
    return timedelta(seconds=max(30.0, ctx.settings.worker_poll_seconds * 10))


def check_worker(ctx: AppContext) -> dict[str, Any]:
    try:
        with ctx.db.session() as session:
            beats = session.scalars(
                select(WorkerHeartbeat).order_by(WorkerHeartbeat.last_seen_at.desc())
            ).all()
    except Exception as exc:
        return _component("down", detail=f"heartbeat lookup failed: {exc}"[:300])
    cutoff = utcnow() - worker_stale_after(ctx)
    live = [b for b in beats if b.last_seen_at >= cutoff]
    if not live:
        detail = (
            "no worker heartbeat"
            if not beats
            else (f"last heartbeat {beats[0].last_seen_at.isoformat()}")
        )
        return _component("down", detail=detail)
    age_ms = (utcnow() - live[0].last_seen_at).total_seconds() * 1000
    return _component("up", age_ms, f"{len(live)} worker(s) alive")


def health(ctx: AppContext) -> dict[str, Any]:
    components = {
        "database": check_database(ctx),
        "mlflow": check_mlflow(ctx),
        "worker": check_worker(ctx),
    }
    if components["database"]["status"] == "down":
        status = "down"
    elif all(c["status"] == "up" for c in components.values()):
        status = "healthy"
    else:
        status = "degraded"
    return {
        "status": status,
        "version": __version__,
        "uptime_s": ctx.uptime_s,
        "components": components,
    }


def readiness(ctx: AppContext) -> tuple[bool, dict[str, Any]]:
    """Ready when the database and MLflow answer (the worker is optional for serving)."""
    components = {"database": check_database(ctx), "mlflow": check_mlflow(ctx)}
    ready = all(c["status"] == "up" for c in components.values())
    return ready, {"status": "ready" if ready else "not_ready", "components": components}
