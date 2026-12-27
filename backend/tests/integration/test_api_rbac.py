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
    ("POST", "/auth/password", {"current_password": "x", "new_password": "longenough"}, "viewer"),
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
    ("GET", f"/models/{M}/accuracy", None, "viewer"),
    ("GET", "/monitoring/summary", None, "viewer"),
    ("GET", "/live", None, "viewer"),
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
    ("POST", "/models/not-there/archive", None, "editor"),
    ("POST", f"/models/{M}/restore", None, "editor"),
    ("GET", f"/models/{M}/versions/1/card", None, "viewer"),
    ("PUT", f"/models/{M}/card", {}, "editor"),
    ("GET", f"/models/{M}/lineage", None, "viewer"),
    ("GET", f"/models/{M}/shadow-tests", None, "viewer"),
    ("POST", f"/models/{M}/shadow-tests", {"version": 99}, "editor"),
    ("GET", f"/models/{M}/shadow-tests/999999", None, "viewer"),
    ("POST", f"/models/{M}/shadow-tests/999999/stop", None, "editor"),
    ("GET", f"/models/{M}/shadow-tests/999999/rows", None, "viewer"),
    ("PUT", f"/models/{M}/policy", {}, "editor"),
    ("POST", f"/models/{M}/reference", {"dataset_id": 1}, "editor"),
    ("POST", f"/models/{M}/predict", {"instances": [{"sepal_length": 1}]}, "editor"),
    ("POST", f"/models/{M}/feedback", {"items": [{"prediction_id": "x", "label": 0}]}, "editor"),
    ("POST", f"/models/{M}/explain", {"instance": {"sepal_length": 1}}, "editor"),
    ("POST", "/batch-predictions", None, "editor"),
    ("GET", "/batch-predictions/999999/download", None, "editor"),
    ("POST", "/predictions/abc/feedback", {"label": 0}, "editor"),
    ("POST", f"/models/{M}/drift/check", {}, "editor"),
    ("POST", "/models/not-there/demo-story", {}, "editor"),
    ("GET", f"/models/{M}/demo-story", None, "viewer"),
    ("POST", "/jobs", {"type": "drift_check", "model_name": "x"}, "editor"),
    ("POST", "/jobs/1/cancel", None, "editor"),
    ("GET", "/api-keys", None, "editor"),
    ("POST", "/api-keys", {"name": "k"}, "editor"),
    ("DELETE", "/api-keys/1", None, "editor"),
    ("DELETE", "/datasets/99999", None, "admin"),
    ("POST", "/datasets/99999/checks", None, "editor"),
    ("GET", "/users", None, "admin"),
    ("POST", "/users", {"email": "z@example.com", "password": "longenough"}, "admin"),
    ("PATCH", "/users/1", {"name": "x"}, "admin"),
    ("DELETE", "/users/999", None, "admin"),
    ("GET", "/alert-channels", None, "admin"),
    ("POST", "/alert-channels", {"name": "x", "url": "http://127.0.0.1:9/x"}, "admin"),
    ("PATCH", "/alert-channels/999", {"enabled": False}, "admin"),
    ("DELETE", "/alert-channels/999", None, "admin"),
    ("POST", "/alert-channels/999/test", None, "admin"),
    ("PATCH", "/system/features/playground", {"enabled": True}, "admin"),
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


#: Routes an API key may never use (W4 contract item 2), with a body that passes validation.
SESSION_ONLY: list[tuple[str, str, dict[str, Any] | None]] = [
    ("GET", "/api-keys", None),
    ("POST", "/api-keys", {"name": "successor"}),
    ("DELETE", "/api-keys/1", None),
    ("GET", "/users", None),
    ("POST", "/users", {"email": "k@example.com", "password": "longenough"}),
    ("PATCH", "/users/1", {"name": "x"}),
    ("DELETE", "/users/999", None),
    ("GET", "/alert-channels", None),
    ("POST", "/alert-channels", {"name": "x", "url": "http://127.0.0.1:9/x"}),
    ("PATCH", "/alert-channels/999", {"enabled": False}),
    ("DELETE", "/alert-channels/999", None),
    ("POST", "/alert-channels/999/test", None),
    ("PATCH", "/system/features/playground", {"enabled": True}),
    ("POST", "/auth/password", {"current_password": "x", "new_password": "longenough"}),
]


@pytest.mark.parametrize("role", ROLES)
def test_api_keys_cannot_use_session_only_routes(env: Env, role: str) -> None:
    """R-11: a key acts with its owner's role, except that it can never mint keys, manage users
    or change a password — whatever that role is, the answer is 403 session_required."""
    owner = "admin" if role == "admin" else "editor"
    created = env.client.post(
        "/api/v1/api-keys", json={"name": f"k-{role}"}, headers=env.auth.headers(owner)
    )
    assert created.status_code == 201, created.text
    key = {"X-API-Key": created.json()["key"]}
    if role == "viewer":  # keys follow their owner: demote the editor for this case
        users = env.client.get("/api/v1/users", headers=env.auth.admin).json()
        editor_id = next(u["id"] for u in users if u["email"] == "editor@driftwise.dev")
        env.client.patch(
            f"/api/v1/users/{editor_id}", json={"role": "viewer"}, headers=env.auth.admin
        )
    try:
        for method, path, body in SESSION_ONLY:
            r = env.client.request(method, "/api/v1" + path, json=body, headers=key)
            assert r.status_code == 403, (method, path, r.text)
            assert r.json()["error"]["code"] == "session_required", (method, path)
        # the same key still works where keys belong
        assert env.client.get("/api/v1/auth/me", headers=key).status_code == 200
    finally:
        if role == "viewer":
            env.client.patch(
                f"/api/v1/users/{editor_id}", json={"role": "editor"}, headers=env.auth.admin
            )
