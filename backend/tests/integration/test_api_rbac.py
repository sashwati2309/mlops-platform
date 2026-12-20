"""RBAC matrix over every endpoint: 401 without credentials, 403 below the required role."""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import Env

ROLES = ["viewer", "editor", "admin"]
M = "{model}"

# (method, path, json body, minimum role)
ENDPOINTS: list[tuple[str, str, dict[str, Any] | None, str]] = [
    ("GET", "/auth/me", None, "viewer"),
    ("GET", "/overview", None, "viewer"),
    ("GET", "/events", None, "viewer"),
    ("GET", "/system/health", None, "viewer"),
    ("GET", "/models", None, "viewer"),
    ("GET", f"/models/{M}", None, "viewer"),
    ("GET", f"/models/{M}/versions", None, "viewer"),
    ("GET", f"/models/{M}/versions/1", None, "viewer"),
    ("GET", f"/models/{M}/compare?versions=1", None, "viewer"),
    ("GET", f"/models/{M}/predictions", None, "viewer"),
    ("GET", f"/models/{M}/traffic", None, "viewer"),
    ("GET", f"/models/{M}/performance", None, "viewer"),
    ("GET", f"/models/{M}/drift/reports", None, "viewer"),
    ("GET", f"/models/{M}/drift/timeline", None, "viewer"),
    ("GET", f"/models/{M}/policy", None, "viewer"),
    ("GET", "/monitoring/summary", None, "viewer"),
    ("GET", "/jobs", None, "viewer"),
    ("GET", "/experiments", None, "viewer"),
    ("GET", "/runs", None, "viewer"),
    ("GET", "/datasets", None, "viewer"),
    (
        "POST",
        "/models",
        {"name": "rbac-x", "display_name": "x", "dataset": "iris", "train_now": False},
        "editor",
    ),
    ("PATCH", f"/models/{M}", {"description": "x"}, "editor"),
    ("POST", f"/models/{M}/versions/1/promote", {}, "editor"),
    ("POST", f"/models/{M}/rollback", {}, "editor"),
    ("PUT", f"/models/{M}/policy", {}, "editor"),
    ("POST", f"/models/{M}/reference", {"dataset_id": 1}, "editor"),
    ("POST", f"/models/{M}/predict", {"instances": [{"sepal_length": 1}]}, "editor"),
    ("POST", f"/models/{M}/feedback", {"items": [{"prediction_id": "x", "label": 0}]}, "editor"),
    ("POST", "/predictions/abc/feedback", {"label": 0}, "editor"),
    ("POST", f"/models/{M}/drift/check", {}, "editor"),
    ("POST", "/jobs", {"type": "drift_check", "model_name": "x"}, "editor"),
    ("POST", "/jobs/1/cancel", None, "editor"),
    ("GET", "/api-keys", None, "editor"),
    ("POST", "/api-keys", {"name": "k"}, "editor"),
    ("DELETE", "/api-keys/1", None, "editor"),
    ("GET", "/users", None, "admin"),
    ("POST", "/users", {"email": "z@example.com", "password": "longenough"}, "admin"),
    ("PATCH", "/users/1", {"name": "x"}, "admin"),
    ("DELETE", "/users/999", None, "admin"),
]


@pytest.mark.parametrize(
    ("method", "path", "body", "minimum"), ENDPOINTS, ids=[f"{m} {p}" for m, p, _, _ in ENDPOINTS]
)
def test_rbac(env: Env, method: str, path: str, body: dict[str, Any] | None, minimum: str) -> None:
    url = "/api/v1" + path.replace(M, env.model)
    anonymous = env.client.request(method, url, json=body)
    assert anonymous.status_code == 401, anonymous.text
    for role in ROLES[: ROLES.index(minimum)]:
        denied = env.client.request(method, url, json=body, headers=env.auth.headers(role))
        assert denied.status_code == 403, (role, denied.text)
        assert denied.json()["error"]["code"] == "forbidden"
    allowed = env.client.request(method, url, json=body, headers=env.auth.headers(minimum))
    assert allowed.status_code not in (401, 403), allowed.text


def test_public_endpoints(env: Env) -> None:
    for path in ("/healthz", "/readyz", "/metrics", "/api/v1/system/info", "/api/v1/openapi.json"):
        assert env.client.get(path).status_code == 200, path
