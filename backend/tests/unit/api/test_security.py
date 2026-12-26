"""Password hashing, JWTs and API key primitives."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest

from driftwise.services import security


def test_password_hash_roundtrip() -> None:
    hashed = security.hash_password("correct horse")
    assert hashed.startswith("$2")
    assert security.verify_password("correct horse", hashed)
    assert not security.verify_password("wrong", hashed)


def test_long_passwords_are_not_truncated() -> None:
    base = "x" * 72
    hashed = security.hash_password(base + "A")
    assert security.verify_password(base + "A", hashed)
    assert not security.verify_password(base + "B", hashed)


def test_verify_rejects_malformed_hash() -> None:
    assert not security.verify_password("x", "not-a-bcrypt-hash")


def test_role_ordering() -> None:
    assert security.role_at_least("admin", "editor")
    assert security.role_at_least("editor", "editor")
    assert not security.role_at_least("viewer", "editor")
    assert not security.role_at_least("bogus", "viewer")


def test_access_token_roundtrip() -> None:
    token, expires_in = security.create_access_token(
        7, "editor", secret="s" * 32, expires_minutes=5
    )
    assert expires_in == 300
    data = security.decode_access_token(token, secret="s" * 32)
    assert data.user_id == 7
    assert data.role == "editor"
    assert data.expires_at > datetime.now(UTC)
    assert data.issued_at <= datetime.now(UTC) < data.expires_at


def test_token_predates_uses_whole_seconds() -> None:
    changed = datetime(2026, 1, 1, 12, 0, 0, 700_000, tzinfo=UTC)
    assert security.token_predates(changed - timedelta(seconds=1), changed)
    assert not security.token_predates(changed.replace(microsecond=0), changed)
    assert not security.token_predates(changed + timedelta(seconds=1), changed)
    assert not security.token_predates(changed, None)


def test_dummy_password_check_matches_real_cost() -> None:
    security.dummy_password_check("anything")
    hashed = security._dummy_hash(security.BCRYPT_ROUNDS)
    assert hashed.startswith(b"$2b$04$")  # the test suite runs bcrypt at cost 4


def test_expired_and_tampered_tokens_fail() -> None:
    past = datetime.now(UTC) - timedelta(hours=2)
    token, _ = security.create_access_token(
        1, "admin", secret="k" * 32, expires_minutes=1, now=past
    )
    with pytest.raises(jwt.ExpiredSignatureError):
        security.decode_access_token(token, secret="k" * 32)
    good, _ = security.create_access_token(1, "admin", secret="k" * 32, expires_minutes=1)
    with pytest.raises(jwt.InvalidSignatureError):
        security.decode_access_token(good, secret="other" * 8)


def test_token_type_and_subject_are_checked() -> None:
    secret = "k" * 32
    wrong_type = jwt.encode({"sub": "1", "iat": 1, "exp": 9_999_999_999, "typ": "refresh"}, secret)
    with pytest.raises(jwt.InvalidTokenError, match="access"):
        security.decode_access_token(wrong_type, secret=secret)
    bad_sub = jwt.encode({"sub": "abc", "iat": 1, "exp": 9_999_999_999, "typ": "access"}, secret)
    with pytest.raises(jwt.InvalidTokenError, match="subject"):
        security.decode_access_token(bad_sub, secret=secret)


def test_api_key_shape_and_hash() -> None:
    key = security.generate_api_key()
    assert key.startswith("dw_")
    assert len(key) == 35
    assert security.looks_like_api_key(key)
    assert not security.looks_like_api_key("dw_short")
    assert security.api_key_display_prefix(key) == key[:8]
    digest = security.hash_api_key(key)
    assert len(digest) == 64
    assert security.digests_equal(digest, security.hash_api_key(key))
    assert security.generate_api_key() != key
