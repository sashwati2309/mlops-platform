"""Component health, readiness and registry outages."""

from __future__ import annotations

from typing import Any

API = "/api/v1"


def test_health_and_readiness(client: Any, auth: Any, ctx: Any) -> None:
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["components"]["database"]["status"] == "up"
    assert r.json()["components"]["mlflow"]["status"] == "up"

    health = client.get(f"{API}/system/health", headers=auth.viewer).json()
    assert health["components"]["worker"]["status"] == "down"
    assert health["components"]["worker"]["detail"] == "no worker heartbeat"
    assert health["status"] == "degraded"
    assert health["uptime_s"] >= 0
    assert client.get(f"{API}/system/health").status_code == 401

    from driftwise.worker.runner import Worker

    Worker(ctx, worker_id="w-health").heartbeat()
    health = client.get(f"{API}/system/health", headers=auth.viewer).json()
    assert health["components"]["worker"]["status"] == "up"
    assert health["status"] == "healthy"


def test_readiness_fails_when_mlflow_is_down(client: Any, ctx: Any, monkeypatch: Any) -> None:
    def broken_ping() -> float:
        raise ConnectionError("mlflow down")

    monkeypatch.setattr(ctx.registry, "ping", broken_ping)
    r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "not_ready"
    assert "mlflow down" in r.json()["components"]["mlflow"]["detail"]


def test_health_reports_database_down(client: Any, auth: Any, ctx: Any, monkeypatch: Any) -> None:
    headers = auth.viewer

    def broken() -> float:
        raise RuntimeError("db gone")

    monkeypatch.setattr(ctx.db, "ping", broken)
    body = client.get(f"{API}/system/health", headers=headers).json()
    assert body["status"] == "down"
    assert body["components"]["database"]["status"] == "down"


def test_registry_unavailable_maps_to_503(
    client: Any, auth: Any, ctx: Any, monkeypatch: Any
) -> None:
    from driftwise.core.registry import RegistryUnavailableError

    def unavailable() -> list[dict[str, Any]]:
        raise RegistryUnavailableError("down")

    monkeypatch.setattr(ctx.registry, "list_experiments", unavailable)
    r = client.get(f"{API}/experiments", headers=auth.viewer)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "registry_unavailable"
