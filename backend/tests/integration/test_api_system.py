"""Operational endpoints, error handling, middleware and OpenAPI."""

from __future__ import annotations

from typing import Any

API = "/api/v1"


def test_healthz_and_request_id(client: Any) -> None:
    r = client.get("/healthz", headers={"X-Request-ID": "req-123"})
    assert r.json() == {"status": "ok"}
    assert r.headers["x-request-id"] == "req-123"
    assert len(client.get("/healthz").headers["x-request-id"]) == 32


def test_system_info_is_public(client: Any) -> None:
    body = client.get(f"{API}/system/info").json()
    assert body["app_name"] == "Driftwise"
    assert body["environment"] == "test"
    assert body["demo_mode"] is False
    assert body["version"]
    assert body["mlflow_ui_url"]
    assert body["object_store_console_url"]
    assert "minio_console_url" not in body


def test_unknown_route_and_method_use_envelope(client: Any, auth: Any) -> None:
    r = client.get(f"{API}/does-not-exist", headers=auth.viewer)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"
    r = client.delete("/healthz")
    assert r.status_code == 405
    assert r.json()["error"]["code"] == "method_not_allowed"


def test_unhandled_errors_become_internal_error(app: Any, ctx: Any) -> None:
    from fastapi.testclient import TestClient

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("kaboom")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
    assert r.status_code == 500
    assert r.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred",
            "details": {},
        }
    }


def test_http_exception_with_structured_detail(app: Any) -> None:
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    @app.get("/teapot")
    def teapot() -> None:
        raise HTTPException(418, detail={"code": "teapot", "message": "short and stout"})

    with TestClient(app) as c:
        r = c.get("/teapot")
    assert r.status_code == 418
    assert r.json()["error"]["code"] == "teapot"


def test_metrics_exposition(client: Any, auth: Any) -> None:
    client.get(f"{API}/events", headers=auth.viewer)
    text = client.get("/metrics").text
    assert "driftwise_http_requests_total" in text
    assert 'route="/api/v1/events"' in text
    assert "driftwise_jobs" in text
    assert "driftwise_http_request_duration_seconds_bucket" in text


def test_cors_preflight(client: Any) -> None:
    r = client.options(
        f"{API}/auth/login",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_openapi_document(client: Any) -> None:
    spec = client.get(f"{API}/openapi.json").json()
    assert spec["info"]["title"] == "Driftwise API"
    schemes = spec["components"]["securitySchemes"]
    assert {"BearerAuth", "ApiKeyAuth"} <= set(schemes)
    assert "/api/v1/auth/login" in spec["paths"]
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/redoc").status_code == 200


def test_system_info_reports_the_upload_limit(client: Any, ctx: Any) -> None:
    """W4 contract item 4: the console checks file sizes before uploading."""
    info = client.get("/api/v1/system/info").json()
    assert info["max_upload_mb"] == ctx.settings.max_upload_mb


def test_docs_pages_pin_their_assets_with_integrity(client: Any) -> None:
    """R-33: exact versions plus SRI hashes, so the docs page cannot change under us."""
    import re

    from driftwise.api import docs

    for path, assets in (
        ("/api/docs", (docs.SWAGGER_JS, docs.SWAGGER_CSS)),
        ("/api/redoc", (docs.REDOC_JS,)),
    ):
        html = client.get(path).text
        external = re.findall(r'(?:src|href)="(https://[^"]+)"', html)
        assert sorted(external) == sorted(a.url for a in assets), path
        for asset in assets:
            assert re.search(r"@\d+\.\d+\.\d+/", asset.url), asset.url
            tag = re.search(rf'<[^>]*"{re.escape(asset.url)}"[^>]*>', html)
            assert tag is not None
            assert f'integrity="{asset.integrity}"' in tag.group(0)
            assert 'crossorigin="anonymous"' in tag.group(0)
            assert re.fullmatch(r"sha384-[A-Za-z0-9+/]{64}", asset.integrity)
    assert "/api/v1/openapi.json" in client.get("/api/docs").text
    redirect = client.get("/docs/oauth2-redirect")
    assert redirect.status_code == 200
    assert "oauth2" in redirect.text.lower()
