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

from driftwise.api.deps import Viewer
from driftwise.db.models import User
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


def _backdate_user(ctx: Any, user_id: int) -> None:
    """Pretend the account was created an hour ago, so it can have older tokens."""
    with ctx.db.session() as s:
        s.get(User, user_id).created_at = datetime.now(UTC) - timedelta(hours=1)
        s.commit()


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
    _backdate_user(ctx, viewer_id)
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


def test_token_of_a_deleted_user_does_not_open_the_next_account(
    client: Any, auth: Any, ctx: Any
) -> None:
    """SQLite gives the id of a deleted user to the next one; the old token must stay dead."""
    viewer_id = _user_id(client, auth, "viewer")
    _backdate_user(ctx, viewer_id)
    stale, _ = security.create_access_token(
        viewer_id,
        "viewer",
        secret=ctx.settings.jwt_secret,
        expires_minutes=60,
        now=datetime.now(UTC) - timedelta(seconds=30),
    )
    assert client.get(f"{API}/auth/me", headers=_bearer(stale)).status_code == 200
    assert client.delete(f"{API}/users/{viewer_id}", headers=auth.admin).status_code == 204

    successor = client.post(
        f"{API}/users",
        json={"email": "boss@driftwise.dev", "password": PASSWORD, "role": "admin"},
        headers=auth.admin,
    ).json()
    if ctx.db.dialect == "sqlite":
        assert successor["id"] == viewer_id  # the reuse this test is about
    r = client.get(f"{API}/auth/me", headers=_bearer(stale))
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_token"
    fresh = auth.login("boss@driftwise.dev")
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
    job = {"type": "drift_check", "model_name": "no-such-model"}  # editor action: 404, not 403
    assert client.post(f"{API}/jobs", json=job, headers=headers).status_code == 404

    client.patch(f"{API}/users/{editor_id}", json={"role": "viewer"}, headers=auth.admin)
    demoted = client.post(f"{API}/jobs", json=job, headers=headers)
    assert demoted.status_code == 403
    assert demoted.json()["error"]["code"] == "forbidden"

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


#: Minimum role per operation, transcribed from SPEC §7 (viewer = read, editor = write, admin =
#: users). Every non-public operation must be listed so new routes get a conscious decision.
SPEC_ROLES: dict[tuple[str, str], str] = {
    ("GET", f"{API}/auth/me"): "viewer",
    ("GET", f"{API}/users"): "admin",
    ("POST", f"{API}/users"): "admin",
    ("PATCH", f"{API}/users/{{user_id}}"): "admin",
    ("DELETE", f"{API}/users/{{user_id}}"): "admin",
    ("GET", f"{API}/api-keys"): "editor",
    ("POST", f"{API}/api-keys"): "editor",
    ("DELETE", f"{API}/api-keys/{{key_id}}"): "editor",
    ("GET", f"{API}/alert-channels"): "admin",
    ("POST", f"{API}/alert-channels"): "admin",
    ("PATCH", f"{API}/alert-channels/{{channel_id}}"): "admin",
    ("DELETE", f"{API}/alert-channels/{{channel_id}}"): "admin",
    ("POST", f"{API}/alert-channels/{{channel_id}}/test"): "admin",
    ("GET", f"{API}/system/health"): "viewer",
    ("GET", f"{API}/system/features"): "viewer",
    ("GET", f"{API}/system/notebooks"): "viewer",
    ("PATCH", f"{API}/system/features/{{key}}"): "admin",
    ("POST", f"{API}/auth/password"): "viewer",
    ("GET", f"{API}/events"): "viewer",
    ("GET", f"{API}/overview"): "viewer",
    ("GET", f"{API}/live"): "viewer",
    ("GET", f"{API}/models"): "viewer",
    ("POST", f"{API}/models"): "editor",
    ("GET", f"{API}/models/{{name}}"): "viewer",
    ("PATCH", f"{API}/models/{{name}}"): "editor",
    ("GET", f"{API}/models/{{name}}/versions"): "viewer",
    ("GET", f"{API}/models/{{name}}/compare"): "viewer",
    ("GET", f"{API}/models/{{name}}/versions/{{version}}"): "viewer",
    ("POST", f"{API}/models/{{name}}/versions/{{version}}/promote"): "editor",
    ("GET", f"{API}/models/{{name}}/versions/{{version}}/card"): "viewer",
    ("PUT", f"{API}/models/{{name}}/card"): "editor",
    ("GET", f"{API}/models/{{name}}/lineage"): "viewer",
    ("GET", f"{API}/models/{{name}}/shadow-tests"): "viewer",
    ("POST", f"{API}/models/{{name}}/shadow-tests"): "editor",
    ("GET", f"{API}/models/{{name}}/shadow-tests/{{test_id}}"): "viewer",
    ("POST", f"{API}/models/{{name}}/shadow-tests/{{test_id}}/stop"): "editor",
    ("GET", f"{API}/models/{{name}}/shadow-tests/{{test_id}}/rows"): "viewer",
    ("POST", f"{API}/models/{{name}}/rollback"): "editor",
    ("POST", f"{API}/models/{{name}}/archive"): "editor",
    ("POST", f"{API}/models/{{name}}/restore"): "editor",
    ("GET", f"{API}/models/{{name}}/policy"): "viewer",
    ("PUT", f"{API}/models/{{name}}/policy"): "editor",
    ("POST", f"{API}/models/{{name}}/reference"): "editor",
    ("POST", f"{API}/models/{{name}}/predict"): "editor",
    ("POST", f"{API}/models/{{name}}/explain"): "editor",
    ("POST", f"{API}/batch-predictions"): "editor",
    ("GET", f"{API}/batch-predictions/{{job_id}}/download"): "editor",
    ("GET", f"{API}/models/{{name}}/predictions"): "viewer",
    ("POST", f"{API}/predictions/{{prediction_id}}/feedback"): "editor",
    ("POST", f"{API}/models/{{name}}/feedback"): "editor",
    ("GET", f"{API}/models/{{name}}/traffic"): "viewer",
    ("GET", f"{API}/models/{{name}}/performance"): "viewer",
    ("GET", f"{API}/models/{{name}}/drift/reports"): "viewer",
    ("GET", f"{API}/drift/reports/{{report_id}}"): "viewer",
    ("POST", f"{API}/models/{{name}}/drift/check"): "editor",
    ("POST", f"{API}/models/{{name}}/demo-story"): "editor",
    ("GET", f"{API}/models/{{name}}/demo-story"): "viewer",
    ("GET", f"{API}/models/{{name}}/drift/timeline"): "viewer",
    ("GET", f"{API}/models/{{name}}/accuracy"): "viewer",
    ("GET", f"{API}/monitoring/summary"): "viewer",
    ("GET", f"{API}/jobs"): "viewer",
    ("POST", f"{API}/jobs"): "editor",
    ("GET", f"{API}/jobs/{{job_id}}"): "viewer",
    ("POST", f"{API}/jobs/{{job_id}}/cancel"): "editor",
    ("GET", f"{API}/experiments"): "viewer",
    ("GET", f"{API}/runs"): "viewer",
    ("GET", f"{API}/runs/{{run_id}}"): "viewer",
    ("GET", f"{API}/datasets"): "viewer",
    ("POST", f"{API}/datasets"): "editor",
    ("GET", f"{API}/datasets/{{dataset_id}}"): "viewer",
    ("DELETE", f"{API}/datasets/{{dataset_id}}"): "admin",
    ("GET", f"{API}/ai/status"): "viewer",
    ("GET", f"{API}/ai/settings"): "admin",
    ("PUT", f"{API}/ai/settings"): "admin",
    ("DELETE", f"{API}/ai/settings"): "admin",
    ("POST", f"{API}/ai/settings/test"): "admin",
    ("GET", f"{API}/ai/usage"): "admin",
    ("GET", f"{API}/insights/overview"): "viewer",
    ("GET", f"{API}/insights/models/{{name}}"): "viewer",
    ("GET", f"{API}/insights/drift-reports/{{report_id}}"): "viewer",
    ("GET", f"{API}/assistant/conversations"): "viewer",
    ("POST", f"{API}/assistant/conversations"): "viewer",
    ("GET", f"{API}/assistant/conversations/{{conversation_id}}"): "viewer",
    ("PATCH", f"{API}/assistant/conversations/{{conversation_id}}"): "viewer",
    ("DELETE", f"{API}/assistant/conversations/{{conversation_id}}"): "viewer",
    ("POST", f"{API}/assistant/conversations/{{conversation_id}}/messages"): "viewer",
    ("POST", f"{API}/datasets/{{dataset_id}}/checks"): "editor",
}
ROLE_LEVELS = ["viewer", "editor", "admin"]

#: Operations no API key may use, whatever its level.
SESSION_ONLY = {
    op
    for op in SPEC_ROLES
    if op[1].startswith(
        (
            f"{API}/users",
            f"{API}/api-keys",
            f"{API}/alert-channels",
            f"{API}/ai/settings",
            f"{API}/ai/usage",
            f"{API}/assistant",
        )
    )
} | {("POST", f"{API}/auth/password"), ("PATCH", f"{API}/system/features/{{key}}")}
#: Parts that start switched off; the route checks below switch them on first.
OFF_BY_DEFAULT = ("ai_insights", "ai_assistant")


def _switch_on_optional_parts(client: Any, auth: Any) -> None:
    for key in OFF_BY_DEFAULT:
        r = client.patch(f"{API}/system/features/{key}", json={"enabled": True}, headers=auth.admin)
        assert r.status_code == 200, r.text


#: Write operations a `predict` key may use. Every other write needs `full`: a new entry here is a
#: conscious decision (``@predict_access`` on the route).
PREDICT_ACCESS = {
    ("POST", f"{API}/models/{{name}}/predict"),
    ("POST", f"{API}/models/{{name}}/explain"),
    ("POST", f"{API}/batch-predictions"),
    ("POST", f"{API}/predictions/{{prediction_id}}/feedback"),
    ("POST", f"{API}/models/{{name}}/feedback"),
}
ACCESS_LEVELS = ["read", "predict", "full"]


def _switch_everything_on(client: Any, auth: Any) -> None:
    """Parts that start off (notebooks) would answer 403 feature_disabled to every role."""
    for f in client.get(f"{API}/system/features", headers=auth.admin).json():
        if not f["enabled"]:
            r = client.patch(
                f"{API}/system/features/{f['key']}", json={"enabled": True}, headers=auth.admin
            )
            assert r.status_code == 200, r.text


def test_every_route_enforces_the_spec_role(app: Any, client: Any, auth: Any) -> None:
    _switch_everything_on(client, auth)
    operations = {
        (method.upper(), path)
        for path, ops in app.openapi()["paths"].items()
        for method in ops
        if method in HTTP_METHODS
    } - PUBLIC_ROUTES
    assert operations == set(SPEC_ROLES), operations ^ set(SPEC_ROLES)
    _switch_on_optional_parts(client, auth)
    for (method, path), minimum in sorted(SPEC_ROLES.items()):
        for role in ROLE_LEVELS:
            r = client.request(method, _concrete(path), headers=auth.headers(role), json={})
            denied = ROLE_LEVELS.index(role) < ROLE_LEVELS.index(minimum)
            if denied:
                assert r.status_code == 403, (role, method, path, r.status_code, r.text)
                assert r.json()["error"]["details"]["required_role"] == minimum
            else:
                assert r.status_code != 403, (role, method, path, r.text)


def _key(client: Any, headers: dict[str, str], **body: Any) -> dict[str, str]:
    r = client.post(f"{API}/api-keys", json={"name": "k", **body}, headers=headers)
    assert r.status_code == 201, r.text
    return {"X-API-Key": r.json()["key"]}


@pytest.mark.parametrize("access", ACCESS_LEVELS)
def test_every_route_enforces_the_access_level_of_a_key(
    client: Any, auth: Any, access: str
) -> None:
    _switch_everything_on(client, auth)
    key = _key(client, auth.admin, access=access)  # an admin's key: the role never interferes
    _switch_on_optional_parts(client, auth)
    for method, path in sorted(SPEC_ROLES):
        r = client.request(method, _concrete(path), headers=key, json={})
        where = (access, method, path, r.status_code, r.text)
        if (method, path) in SESSION_ONLY:
            assert (r.status_code, r.json()["error"]["code"]) == (403, "session_required"), where
            continue
        op = (method, path)
        needed = "read" if method == "GET" else "predict" if op in PREDICT_ACCESS else "full"
        if ACCESS_LEVELS.index(access) < ACCESS_LEVELS.index(needed):
            assert r.status_code == 403, where
            error = r.json()["error"]
            assert error["code"] == "insufficient_scope", where
            assert error["details"] == {"required_access": needed, "key_access": access}
        else:
            assert r.status_code not in (401, 403), where


def test_a_level_never_widens_the_owners_role(client: Any, auth: Any) -> None:
    keys = [_key(client, auth.editor, access=a) for a in ("predict", "full")]
    path = f"{API}/users/{_user_id(client, auth, 'editor')}"
    client.patch(path, json={"role": "viewer"}, headers=auth.admin)
    for key in keys:
        r = client.post(f"{API}/models/x/predict", json={"instances": [{}]}, headers=key)
        assert (r.status_code, r.json()["error"]["code"]) == (403, "forbidden")


def test_a_new_write_route_needs_a_full_key(client: Any, auth: Any) -> None:
    app = client.app

    @app.post("/new-route")
    def new_route(_: Viewer) -> str:
        return "ok"

    app.router.routes.insert(0, app.router.routes.pop())  # before a possible catch-all route
    for access, status in (("read", 403), ("predict", 403), ("full", 200)):
        key = _key(client, auth.admin, access=access)
        assert client.post("/new-route", headers=key).status_code == status, access


def test_an_expired_key_says_so(client: Any, auth: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from driftwise.services import users

    created = client.post(
        f"{API}/api-keys", json={"name": "k", "expires_in_days": 7}, headers=auth.editor
    ).json()
    assert created["access"] == "full"
    expires = datetime.fromisoformat(created["expires_at"])
    assert timedelta(days=6, hours=23) < expires - datetime.now(UTC) <= timedelta(days=7)
    key = {"X-API-Key": created["key"]}
    monkeypatch.setattr(users, "utcnow", lambda: expires - timedelta(seconds=1))
    assert client.get(f"{API}/auth/me", headers=key).status_code == 200
    monkeypatch.setattr(users, "utcnow", lambda: expires)
    r = client.get(f"{API}/auth/me", headers=key)
    assert (r.status_code, r.json()["error"]["code"]) == (401, "api_key_expired")
    # Only the holder of the key learns that it expired.
    unknown = client.get(f"{API}/auth/me", headers={"X-API-Key": "dw_" + "x" * 32})
    assert unknown.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.parametrize(
    "body", [{"access": "admin"}, {"access": ""}, {"expires_in_days": 0}, {"expires_in_days": 9999}]
)
def test_wrong_key_limits_are_refused(client: Any, auth: Any, body: dict[str, Any]) -> None:
    r = client.post(f"{API}/api-keys", json={"name": "k", **body}, headers=auth.editor)
    assert r.status_code == 422
