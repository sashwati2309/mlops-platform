"""Auth, users, API keys and the RBAC matrix over HTTP."""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import ADMIN_EMAIL, PASSWORD

API = "/api/v1"


def test_login_success_and_me(client: Any) -> None:
    r = client.post(f"{API}/auth/login", json={"email": ADMIN_EMAIL, "password": PASSWORD})
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 720 * 60
    assert body["user"]["role"] == "admin"
    assert body["user"]["last_login_at"] is not None
    me = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == ADMIN_EMAIL


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"email": ADMIN_EMAIL, "password": "wrong"}, 401, "invalid_credentials"),
        ({"email": "nobody@driftwise.dev", "password": "x"}, 401, "invalid_credentials"),
        ({"email": "not-an-email", "password": "x"}, 422, "validation_error"),
        ({}, 422, "validation_error"),
    ],
)
def test_login_failures_use_error_envelope(
    client: Any, payload: dict[str, str], status: int, code: str
) -> None:
    r = client.post(f"{API}/auth/login", json=payload)
    assert r.status_code == status
    error = r.json()["error"]
    assert error["code"] == code
    assert error["message"]
    assert isinstance(error["details"], dict)


def test_validation_error_lists_fields(client: Any) -> None:
    r = client.post(f"{API}/auth/login", json={"email": ADMIN_EMAIL})
    details = r.json()["error"]["details"]
    assert "password" in details["fields"]
    assert details["errors"][0]["type"] == "missing"


@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ({}, "not_authenticated"),
        ({"Authorization": "Bearer nonsense"}, "invalid_token"),
        ({"X-API-Key": "dw_" + "x" * 32}, "invalid_api_key"),
        ({"X-API-Key": "short"}, "invalid_api_key"),
    ],
)
def test_unauthenticated_requests(client: Any, headers: dict[str, str], code: str) -> None:
    r = client.get(f"{API}/auth/me", headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == code
    assert r.headers["www-authenticate"] == "Bearer"


def test_expired_token(client: Any, ctx: Any) -> None:
    from datetime import UTC, datetime, timedelta

    from driftwise.services.security import create_access_token

    token, _ = create_access_token(
        1,
        "admin",
        secret=ctx.settings.jwt_secret,
        expires_minutes=1,
        now=datetime.now(UTC) - timedelta(hours=1),
    )
    r = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.json()["error"]["code"] == "token_expired"


def test_token_for_deleted_or_disabled_user(client: Any, auth: Any) -> None:
    viewer = auth.viewer
    users = client.get(f"{API}/users", headers=auth.admin).json()
    viewer_id = next(u["id"] for u in users if u["role"] == "viewer")
    client.patch(f"{API}/users/{viewer_id}", json={"is_active": False}, headers=auth.admin)
    r = client.get(f"{API}/auth/me", headers=viewer)
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "account_disabled"
    assert client.delete(f"{API}/users/{viewer_id}", headers=auth.admin).status_code == 204
    assert client.get(f"{API}/auth/me", headers=viewer).json()["error"]["code"] == "invalid_token"


# (method, path, minimum role) for endpoints that need no model to exist.
RBAC_MATRIX = [
    ("GET", "/auth/me", "viewer"),
    ("GET", "/events", "viewer"),
    ("GET", "/api-keys", "editor"),
    ("GET", "/users", "admin"),
]
ROLES = ["viewer", "editor", "admin"]


@pytest.mark.parametrize(("method", "path", "minimum"), RBAC_MATRIX)
def test_rbac_matrix(client: Any, auth: Any, method: str, path: str, minimum: str) -> None:
    assert client.request(method, f"{API}{path}").status_code == 401
    for role in ROLES:
        r = client.request(method, f"{API}{path}", headers=auth.headers(role))
        allowed = ROLES.index(role) >= ROLES.index(minimum)
        assert r.status_code == (200 if allowed else 403), (role, path, r.text)
        if not allowed:
            assert r.json()["error"]["details"]["required_role"] == minimum


def test_user_admin_crud(client: Any, auth: Any) -> None:
    h = auth.admin
    r = client.post(
        f"{API}/users",
        json={
            "email": "dana@example.com",
            "name": "Dana",
            "password": "s3cret-pass",
            "role": "editor",
        },
        headers=h,
    )
    assert r.status_code == 201, r.text
    dana = r.json()
    assert dana["role"] == "editor"
    dup = client.post(
        f"{API}/users", json={"email": "DANA@example.com", "password": "s3cret-pass"}, headers=h
    )
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "email_taken"
    short = client.post(
        f"{API}/users", json={"email": "x@example.com", "password": "short"}, headers=h
    )
    assert short.status_code == 422
    r = client.patch(f"{API}/users/{dana['id']}", json={"role": "viewer", "name": "D."}, headers=h)
    assert r.json()["role"] == "viewer"
    assert r.json()["name"] == "D."
    assert client.patch(f"{API}/users/9999", json={"name": "x"}, headers=h).status_code == 404
    emails = [u["email"] for u in client.get(f"{API}/users", headers=h).json()]
    assert "dana@example.com" in emails
    assert client.delete(f"{API}/users/{dana['id']}", headers=h).status_code == 204


def test_admin_guards(client: Any, auth: Any) -> None:
    h = auth.admin
    me = client.get(f"{API}/auth/me", headers=h).json()
    r = client.delete(f"{API}/users/{me['id']}", headers=h)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "cannot_delete_self"
    r = client.patch(f"{API}/users/{me['id']}", json={"role": "viewer"}, headers=h)
    assert r.json()["error"]["code"] == "last_admin"


def test_api_key_flow(client: Any, auth: Any) -> None:
    editor = auth.editor
    r = client.post(f"{API}/api-keys", json={"name": "ci"}, headers=editor)
    assert r.status_code == 201
    created = r.json()
    key = created["key"]
    assert key.startswith(created["prefix"])
    assert created["user_email"] == "editor@driftwise.dev"
    listed = client.get(f"{API}/api-keys", headers=editor).json()
    assert [k["id"] for k in listed] == [created["id"]]
    assert "key" not in listed[0]
    assert listed[0]["last_used_at"] is None

    me = client.get(f"{API}/auth/me", headers={"X-API-Key": key})
    assert me.status_code == 200
    assert me.json()["role"] == "editor"
    assert client.get(f"{API}/api-keys", headers=editor).json()[0]["last_used_at"] is not None
    # an API key acts with its owner's role
    assert client.get(f"{API}/users", headers={"X-API-Key": key}).status_code == 403

    assert len(client.get(f"{API}/api-keys", headers=auth.admin).json()) == 1
    assert client.delete(f"{API}/api-keys/{created['id']}", headers=editor).status_code == 204
    assert client.get(f"{API}/auth/me", headers={"X-API-Key": key}).status_code == 401
    revoked = client.get(f"{API}/api-keys", headers=editor).json()[0]
    assert revoked["revoked_at"] is not None
    assert client.delete(f"{API}/api-keys/999", headers=editor).status_code == 404

    events = client.get(f"{API}/events?type=api_key.", headers=editor).json()
    assert {e["type"] for e in events["items"]} == {"api_key.created", "api_key.revoked"}


# ------------------------------------------------------------------------- change password
def _backdated_token(ctx: Any, user_id: int, role: str) -> dict[str, str]:
    """A token issued 30 s ago (iat has one-second resolution, see security.token_predates).

    The account is backdated too: a token older than its account is always refused.
    """
    from datetime import UTC, datetime, timedelta

    from driftwise.db.models import User
    from driftwise.services import security

    with ctx.db.session() as session:
        session.get(User, user_id).created_at = datetime.now(UTC) - timedelta(hours=1)
        session.commit()
    token, _ = security.create_access_token(
        user_id,
        role,
        secret=ctx.settings.jwt_secret,
        expires_minutes=60,
        now=datetime.now(UTC) - timedelta(seconds=30),
    )
    return {"Authorization": f"Bearer {token}"}


def test_change_own_password(client: Any, auth: Any, ctx: Any) -> None:
    """R-07: any role changes its own password; older tokens are revoked, a fresh one returned."""
    auth.viewer  # noqa: B018 - creates the viewer
    me = client.get(f"{API}/auth/me", headers=auth.viewer).json()
    old_token = _backdated_token(ctx, me["id"], "viewer")
    r = client.post(
        f"{API}/auth/password",
        json={"current_password": PASSWORD, "new_password": "brand-new-secret"},
        headers=old_token,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "viewer@driftwise.dev"
    fresh = {"Authorization": f"Bearer {body['access_token']}"}
    assert client.get(f"{API}/auth/me", headers=fresh).status_code == 200
    revoked = client.get(f"{API}/auth/me", headers=old_token)
    assert revoked.status_code == 401
    assert revoked.json()["error"]["code"] == "token_revoked"
    assert (
        client.post(
            f"{API}/auth/login", json={"email": "viewer@driftwise.dev", "password": PASSWORD}
        ).status_code
        == 401
    )
    auth.login("viewer@driftwise.dev", "brand-new-secret")
    events = client.get(f"{API}/events?type=user.password_changed", headers=auth.admin).json()
    assert events["total"] == 1
    event = events["items"][0]
    assert event["actor"] == "viewer@driftwise.dev"
    assert event["payload"] == {"user_id": me["id"], "reason": "changed by the user"}


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        (
            {"current_password": "wrong", "new_password": "brand-new-secret"},
            400,
            "invalid_password",
        ),
        ({"current_password": PASSWORD, "new_password": PASSWORD}, 422, "password_unchanged"),
        ({"current_password": PASSWORD, "new_password": "short"}, 422, "validation_error"),
        ({"new_password": "brand-new-secret"}, 422, "validation_error"),
    ],
)
def test_change_password_errors(
    client: Any, auth: Any, body: dict[str, str], status: int, code: str
) -> None:
    r = client.post(f"{API}/auth/password", json=body, headers=auth.editor)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert client.get(f"{API}/auth/me", headers=auth.editor).status_code == 200  # not revoked


def test_change_password_needs_a_session(client: Any, auth: Any) -> None:
    key = client.post(f"{API}/api-keys", json={"name": "k"}, headers=auth.editor).json()["key"]
    body = {"current_password": PASSWORD, "new_password": "brand-new-secret"}
    r = client.post(f"{API}/auth/password", json=body, headers={"X-API-Key": key})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "session_required"
    assert client.post(f"{API}/auth/password", json=body).status_code == 401


def test_wrong_current_password_is_throttled(client: Any, auth: Any, ctx: Any) -> None:
    headers = auth.editor
    body = {"current_password": "wrong", "new_password": "brand-new-secret"}
    for _ in range(ctx.settings.login_max_attempts):
        assert client.post(f"{API}/auth/password", json=body, headers=headers).status_code == 400
    limited = client.post(f"{API}/auth/password", json=body, headers=headers)
    assert limited.status_code == 429
    assert limited.headers["Retry-After"]
    # signing in is throttled separately
    assert auth.login("editor@driftwise.dev")


def test_admin_reset_revokes_and_is_recorded(client: Any, auth: Any, ctx: Any) -> None:
    auth.editor  # noqa: B018
    users = client.get(f"{API}/users", headers=auth.admin).json()
    editor = next(u for u in users if u["role"] == "editor")
    old_token = _backdated_token(ctx, editor["id"], "editor")
    r = client.patch(
        f"{API}/users/{editor['id']}", json={"password": "reset-by-admin"}, headers=auth.admin
    )
    assert r.status_code == 200
    assert client.get(f"{API}/auth/me", headers=old_token).json()["error"]["code"] == (
        "token_revoked"
    )
    event = client.get(f"{API}/events?type=user.password_changed", headers=auth.admin).json()[
        "items"
    ][0]
    assert event["actor"] == ADMIN_EMAIL
    assert event["payload"]["reason"] == "reset by an admin"
