"""Security review (P6-01): HTTP-layer hardening.

Request body limits enforced while streaming, security headers, CORS, request-id sanitising and
error responses that never leak internals.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_settings

API = "/api/v1"


def test_security_headers_on_api_responses(client: Any) -> None:
    for path in (f"{API}/system/info", "/healthz", f"{API}/auth/me"):
        r = client.get(path)
        assert r.headers["x-content-type-options"] == "nosniff", path
        assert r.headers["x-frame-options"] == "DENY", path
        assert r.headers["referrer-policy"] == "no-referrer", path
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"], path
    assert client.get(f"{API}/system/info").headers["cache-control"] == "no-store"


def test_docs_pages_keep_a_csp_that_lets_them_render(client: Any) -> None:
    """Swagger UI / ReDoc load scripts from a CDN, so they must not get ``default-src 'none'``."""
    r = client.get("/api/docs")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" not in r.headers.get("content-security-policy", "")


def test_oversized_json_body_is_rejected_before_parsing(client: Any, auth: Any) -> None:
    limit = 1024 * 1024  # make_settings below does not change max_request_mb (10 MB default)
    huge = b'{"name": "' + b"x" * (10 * limit + 10) + b'"}'
    r = client.post(
        f"{API}/api-keys",
        content=huge,
        headers={**auth.editor, "Content-Type": "application/json"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_body_limit_is_enforced_while_streaming(client: Any, auth: Any) -> None:
    """A chunked body without Content-Length is cut off once it passes the limit."""
    sent: list[int] = []

    def chunks() -> Iterator[bytes]:
        for _ in range(64):
            sent.append(1)
            yield b"x" * (256 * 1024)  # 16 MB in total, above the 10 MB limit

    r = client.post(
        f"{API}/api-keys",
        content=chunks(),
        headers={**auth.editor, "Content-Type": "application/json"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_upload_limit_uses_max_upload_mb(tmp_path: Any, mlflow_store: Any) -> None:
    from driftwise.api.app import create_app
    from tests.conftest import Auth

    settings = make_settings(tmp_path, mlflow_store, max_upload_mb=1, max_request_mb=1)
    with TestClient(create_app(settings)) as client:
        auth = Auth(client, client.app.state.ctx)  # type: ignore[attr-defined]
        csv = b"a,b\n" + b"1,2\n" * 700_000  # ~2.8 MB, above 1 MB + multipart allowance
        r = client.post(
            f"{API}/datasets",
            files={"file": ("big.csv", csv, "text/csv")},
            headers=auth.editor,
        )
        assert r.status_code == 413, r.text
        small = client.post(
            f"{API}/datasets",
            files={"file": ("small.csv", b"a,b\n1,2\n3,4\n", "text/csv")},
            headers=auth.editor,
        )
        assert small.status_code == 201, small.text


def test_cors_allows_only_configured_origins_without_credentials(client: Any) -> None:
    ok = client.options(
        f"{API}/auth/login",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
    # Bearer tokens and API keys travel in headers, never cookies: no credentialed CORS.
    assert "access-control-allow-credentials" not in ok.headers
    evil = client.options(
        f"{API}/auth/login",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in evil.headers
    simple = client.get(f"{API}/system/info", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


@pytest.mark.parametrize(
    "header",
    ["abc\r\nX-Injected: 1", "a" * 200, "<script>", "id with spaces"],
)
def test_unsafe_request_ids_are_replaced(client: Any, header: str) -> None:
    r = client.get("/healthz", headers={"X-Request-ID": header.replace("\r\n", " ")})
    returned = r.headers["x-request-id"]
    assert returned != header
    assert returned.isalnum()
    assert len(returned) == 32


def test_safe_request_ids_are_kept(client: Any) -> None:
    rid = "trace-01J9Z.abc:42"
    assert client.get("/healthz", headers={"X-Request-ID": rid}).headers["x-request-id"] == rid


@pytest.mark.parametrize("environment", ["production", "development"])
def test_unhandled_errors_never_leak_details(
    tmp_path: Any, mlflow_store: Any, environment: str
) -> None:
    from driftwise.api.app import create_app

    overrides: dict[str, Any] = {"environment": environment}
    if environment == "production":
        overrides["admin_password"] = "a-strong-admin-password"
    app = create_app(make_settings(tmp_path, mlflow_store, **overrides))

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret detail: postgresql://user:hunter2@db/app")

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
    assert "hunter2" not in r.text
    assert "Traceback" not in r.text
