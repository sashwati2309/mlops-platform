"""Security review (P6-01): authentication and authorisation hardening.

Covers the trust boundaries of bearer tokens and API keys: algorithm pinning, role taken from the
database (never from the token), token revocation on password change, disabled owners, timing
side channels on login, and an exhaustive check that no non-public route answers anonymously.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest

from driftwise.services import security
from tests.conftest import PASSWORD

API = "/api/v1"

#: Routes that intentionally answer without credentials (SPEC §7.1/§7.2 + API docs).
PUBLIC_ROUTES = {
    ("POST", f"{API}/auth/login"),
    ("GET", "/healthz"),
    ("GET", "/readyz"),
    ("GET", "/metrics"),
    ("GET", f"{API}/system/info"),
    ("GET", f"{API}/openapi.json"),
    ("GET", "/api/docs"),
    ("GET", "/docs/oauth2-redirect"),
    ("GET", "/api/redoc"),
}


HTTP_METHODS = {"get", "post", "put", "patch", "delete"}
DOCS_PREFIXES = ("/api/docs", "/docs/", "/api/redoc", f"{API}/openapi.json")


def _user_id(client: Any, auth: Any, role: str) -> int:
    auth.headers(role)  # make sure the user exists
    users = client.get(f"{API}/users", headers=auth.admin).json()
    return int(next(u["id"] for u in users if u["role"] == role))


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_role_comes_from_the_database_not_the_token(client: Any, auth: Any, ctx: Any) -> None:
    """A validly signed token claiming ``admin`` for a viewer still acts as a viewer."""
    viewer_id = _user_id(client, auth, "viewer")
    forged, _ = security.create_access_token(
        viewer_id, "admin", secret=ctx.settings.jwt_secret, expires_minutes=5
    )
    assert client.get(f"{API}/auth/me", headers=_bearer(forged)).json()["role"] == "viewer"
    denied = client.get(f"{API}/users", headers=_bearer(forged))
    assert denied.status_code == 403
    assert denied.json()["error"]["details"]["your_role"] == "viewer"


@pytest.mark.filterwarnings("ignore::jwt.warnings.InsecureKeyLengthWarning")
@pytest.mark.parametrize("algorithm", ["none", "HS512", "HS384"])
def test_only_hs256_tokens_are_accepted(client: Any, ctx: Any, algorithm: str) -> None:
    claims = {"sub": "1", "role": "admin", "typ": "access", "iat": 1, "exp": 9_999_999_999}
    key = None if algorithm == "none" else ctx.settings.jwt_secret
    token = jwt.encode(claims, key, algorithm=algorithm)
    r = client.get(f"{API}/auth/me", headers=_bearer(token))
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_token"


def test_tokens_without_issued_at_are_rejected(client: Any, ctx: Any) -> None:
    token = jwt.encode(
        {"sub": "1", "typ": "access", "exp": 9_999_999_999},
        ctx.settings.jwt_secret,
        algorithm="HS256",
    )
    assert client.get(f"{API}/auth/me", headers=_bearer(token)).status_code == 401


def test_password_change_revokes_existing_tokens(client: Any, auth: Any, ctx: Any) -> None:
    viewer_id = _user_id(client, auth, "viewer")
    earlier, _ = security.create_access_token(
        viewer_id,
        "viewer",
        secret=ctx.settings.jwt_secret,
        expires_minutes=60,
        now=datetime.now(UTC) - timedelta(seconds=30),
    )
    assert client.get(f"{API}/auth/me", headers=_bearer(earlier)).status_code == 200

    new_password = "a-brand-new-password"
    r = client.patch(
        f"{API}/users/{viewer_id}", json={"password": new_password}, headers=auth.admin
    )
    assert r.status_code == 200, r.text

    revoked = client.get(f"{API}/auth/me", headers=_bearer(earlier))
    assert revoked.status_code == 401
    assert revoked.json()["error"]["code"] == "token_revoked"
    fresh = auth.login("viewer@driftwise.dev", new_password)
    assert client.get(f"{API}/auth/me", headers=fresh).status_code == 200


def test_renaming_a_user_does_not_revoke_tokens(client: Any, auth: Any) -> None:
    viewer = auth.viewer
    viewer_id = _user_id(client, auth, "viewer")
    client.patch(f"{API}/users/{viewer_id}", json={"name": "Renamed"}, headers=auth.admin)
    assert client.get(f"{API}/auth/me", headers=viewer).status_code == 200


def test_api_key_follows_its_owner(client: Any, auth: Any) -> None:
    """Keys act with the owner's *current* role and stop working when the owner is disabled."""
    key = client.post(f"{API}/api-keys", json={"name": "ci"}, headers=auth.editor).json()["key"]
    headers = {"X-API-Key": key}
    editor_id = _user_id(client, auth, "editor")
    assert client.post(f"{API}/api-keys", json={"name": "k2"}, headers=headers).status_code == 201

    client.patch(f"{API}/users/{editor_id}", json={"role": "viewer"}, headers=auth.admin)
    demoted = client.post(f"{API}/api-keys", json={"name": "k3"}, headers=headers)
    assert demoted.status_code == 403

    client.patch(f"{API}/users/{editor_id}", json={"is_active": False}, headers=auth.admin)
    disabled = client.get(f"{API}/auth/me", headers=headers)
    assert disabled.status_code == 403
    assert disabled.json()["error"]["code"] == "account_disabled"


def test_api_key_digest_is_compared_in_constant_time(
    client: Any, auth: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = client.post(f"{API}/api-keys", json={"name": "ci"}, headers=auth.editor).json()["key"]
    calls: list[tuple[str, str]] = []
    original = security.digests_equal

    def spy(a: str, b: str) -> bool:
        calls.append((a, b))
        return original(a, b)

    monkeypatch.setattr(security, "digests_equal", spy)
    assert client.get(f"{API}/auth/me", headers={"X-API-Key": key}).status_code == 200
    assert calls, "API key digests must be checked with hmac.compare_digest"


def test_login_with_unknown_email_still_runs_bcrypt(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown e-mail and wrong password must cost the same, so accounts cannot be enumerated."""
    calls: list[bytes] = []
    original = security.bcrypt.checkpw

    def spy(password: bytes, hashed: bytes) -> bool:
        calls.append(hashed)
        return bool(original(password, hashed))

    monkeypatch.setattr(security.bcrypt, "checkpw", spy)
    r = client.post(f"{API}/auth/login", json={"email": "nobody@example.com", "password": "x" * 9})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_credentials"
    assert len(calls) == 1
    assert calls[0].startswith(b"$2b$04$")  # same cost factor as real hashes


def test_disabled_account_is_reported_only_with_the_right_password(client: Any, auth: Any) -> None:
    viewer_id = _user_id(client, auth, "viewer")
    client.patch(f"{API}/users/{viewer_id}", json={"is_active": False}, headers=auth.admin)
    wrong = client.post(
        f"{API}/auth/login", json={"email": "viewer@driftwise.dev", "password": "wrong-pass"}
    )
    assert wrong.json()["error"]["code"] == "invalid_credentials"
    right = client.post(
        f"{API}/auth/login", json={"email": "viewer@driftwise.dev", "password": PASSWORD}
    )
    assert right.json()["error"]["code"] == "account_disabled"


def _concrete(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "1", path)


def test_every_non_public_route_rejects_anonymous_requests(app: Any, client: Any) -> None:
    """Enumerates every operation in the OpenAPI document so a new endpoint cannot ship without
    an auth guard (all Driftwise routes are in the schema; the docs pages are listed above)."""
    seen_public: set[tuple[str, str]] = set()
    checked = 0
    for path, operations in app.openapi()["paths"].items():
        for method in sorted(m.upper() for m in operations if m in HTTP_METHODS):
            if (method, path) in PUBLIC_ROUTES:
                seen_public.add((method, path))
                continue
            for headers in ({}, {"Authorization": "Bearer nope"}, {"X-API-Key": "dw_" + "x" * 32}):
                r = client.request(method, _concrete(path), headers=headers, json={})
                assert r.status_code == 401, (method, path, headers, r.status_code, r.text)
            checked += 1
    assert checked >= 40
    documented_public = {(m, p) for m, p in PUBLIC_ROUTES if not p.startswith(DOCS_PREFIXES)}
    assert seen_public == documented_public, documented_public - seen_public


def test_public_routes_answer_anonymously(client: Any) -> None:
    for method, path in PUBLIC_ROUTES:
        if method == "GET":
            assert client.get(path).status_code == 200, path


# ------------------------------------------------------------------------- login rate limit
def _login(client: Any, email: str, password: str) -> Any:
    return client.post(f"{API}/auth/login", json={"email": email, "password": password})


def test_login_is_rate_limited_after_repeated_failures(client: Any, ctx: Any) -> None:
    limit = ctx.settings.login_max_attempts
    assert limit == 5
    for _ in range(limit):
        assert _login(client, "admin@driftwise.dev", "wrong-password").status_code == 401
    locked = _login(client, "admin@driftwise.dev", PASSWORD)  # even the right password
    assert locked.status_code == 429
    body = locked.json()["error"]
    assert body["code"] == "rate_limited"
    retry_after = int(locked.headers["retry-after"])
    assert 1 <= retry_after <= ctx.settings.login_window_seconds
    assert body["details"]["retry_after"] == retry_after
    # Other accounts are not affected, and the e-mail is matched case-insensitively.
    assert _login(client, "ADMIN@driftwise.dev ", PASSWORD).status_code == 429
    assert _login(client, "someone@driftwise.dev", "wrong-password").status_code == 401


def test_successful_login_resets_the_failure_count(client: Any, ctx: Any) -> None:
    for _ in range(ctx.settings.login_max_attempts - 1):
        _login(client, "admin@driftwise.dev", "wrong-password")
    assert _login(client, "admin@driftwise.dev", PASSWORD).status_code == 200
    for _ in range(ctx.settings.login_max_attempts - 1):
        assert _login(client, "admin@driftwise.dev", "wrong-password").status_code == 401
    assert _login(client, "admin@driftwise.dev", PASSWORD).status_code == 200


def test_lockout_expires(client: Any, ctx: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(ctx.login_limiter, "_clock", lambda: now[0])
    for _ in range(ctx.settings.login_max_attempts):
        _login(client, "admin@driftwise.dev", "nope-nope")
    assert _login(client, "admin@driftwise.dev", PASSWORD).status_code == 429
    now[0] += ctx.settings.login_window_seconds + 1
    assert _login(client, "admin@driftwise.dev", PASSWORD).status_code == 200


def test_rate_limit_can_be_disabled(tmp_path: Any, mlflow_store: Any) -> None:
    from fastapi.testclient import TestClient

    from driftwise.api.app import create_app
    from tests.conftest import make_settings

    settings = make_settings(tmp_path, mlflow_store, login_max_attempts=0)
    with TestClient(create_app(settings)) as client:
        for _ in range(12):
            assert _login(client, "admin@driftwise.dev", "wrong-password").status_code == 401
        assert _login(client, "admin@driftwise.dev", PASSWORD).status_code == 200
