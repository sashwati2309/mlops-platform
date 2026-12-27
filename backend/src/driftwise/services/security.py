"""Credential primitives: password hashing, JWT access tokens and API keys.

* Passwords are hashed with bcrypt (cost 12). bcrypt only reads the first 72 bytes, so longer
  passwords are pre-hashed with SHA-256 (base64) first — a standard, collision-safe construction.
* Access tokens are HS256 JWTs carrying the user id (``sub``), the role (informational only: the
  API always reads the role from the database) and ``iat``/``exp``. Only HS256 is accepted, so
  ``alg: none`` and algorithm-confusion tokens are rejected.
* API keys look like ``dw_<32 url-safe chars>``. Only their SHA-256 digest is stored, together with
  an 8-character display prefix, so a database leak does not reveal usable keys.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

import bcrypt
import jwt

API_KEY_PREFIX = "dw_"
API_KEY_RANDOM_CHARS = 32
API_KEY_DISPLAY_PREFIX_LEN = 8
JWT_ALGORITHM = "HS256"
BCRYPT_ROUNDS = 12

ROLE_ORDER = {"viewer": 0, "editor": 1, "admin": 2}
#: Access levels of an API key, each including the ones before it.
ACCESS_ORDER = {"read": 0, "predict": 1, "full": 2}


def _prepare(password: str) -> bytes:
    raw = password.encode("utf-8")
    if len(raw) > 72:
        raw = base64.b64encode(hashlib.sha256(raw).digest())
    return raw


def hash_password(password: str, *, rounds: int | None = None) -> str:
    """Return a bcrypt hash for ``password`` (cost ``BCRYPT_ROUNDS`` unless given)."""
    salt = bcrypt.gensalt(rounds=rounds or BCRYPT_ROUNDS)
    return bcrypt.hashpw(_prepare(password), salt).decode("ascii")


@lru_cache(maxsize=4)
def _dummy_hash(rounds: int) -> bytes:
    """A real bcrypt hash of a random throw-away password (computed once per cost factor)."""
    return bcrypt.hashpw(secrets.token_bytes(16), bcrypt.gensalt(rounds=rounds))


def dummy_password_check(password: str) -> None:
    """Spend the same bcrypt work as a real check, for logins with an unknown e-mail.

    Without it "no such user" answers measurably faster than "wrong password", which lets an
    attacker enumerate accounts through response timing.
    """
    bcrypt.checkpw(_prepare(password), _dummy_hash(BCRYPT_ROUNDS))


def token_predates(issued_at: datetime, instant: datetime | None) -> bool:
    """True when a token issued at ``issued_at`` was issued before ``instant``.

    JWT ``iat`` has one-second resolution, so ``instant`` is truncated to whole seconds: a token
    issued in the same second as a password change is still accepted.
    """
    if instant is None:
        return False
    return int(issued_at.timestamp()) < int(instant.timestamp())


def verify_password(password: str, hashed: str) -> bool:
    """Constant-time check of ``password`` against a bcrypt hash (False on malformed hashes)."""
    try:
        return bcrypt.checkpw(_prepare(password), hashed.encode("ascii"))
    except ValueError:
        return False


def role_at_least(role: str, minimum: str) -> bool:
    """True when ``role`` grants at least the permissions of ``minimum``."""
    return ROLE_ORDER.get(role, -1) >= ROLE_ORDER[minimum]


def access_at_least(access: str, minimum: str) -> bool:
    """True when an API key with ``access`` may do what needs ``minimum`` (unknown = nothing)."""
    return ACCESS_ORDER.get(access, -1) >= ACCESS_ORDER[minimum]


@dataclass(frozen=True)
class TokenData:
    """Validated claims of an access token."""

    user_id: int
    role: str
    issued_at: datetime
    expires_at: datetime


def create_access_token(
    user_id: int, role: str, *, secret: str, expires_minutes: int, now: datetime | None = None
) -> tuple[str, int]:
    """Create a signed JWT; returns ``(token, expires_in_seconds)``."""
    issued = now or datetime.now(UTC)
    expires = issued + timedelta(minutes=expires_minutes)
    claims: dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        "iat": int(issued.timestamp()),
        "exp": int(expires.timestamp()),
        "typ": "access",
    }
    token = jwt.encode(claims, secret, algorithm=JWT_ALGORITHM)
    return token, expires_minutes * 60


def decode_access_token(token: str, *, secret: str) -> TokenData:
    """Validate signature and expiry. Raises :class:`jwt.PyJWTError` subclasses when invalid."""
    claims = jwt.decode(
        token, secret, algorithms=[JWT_ALGORITHM], options={"require": ["exp", "iat", "sub"]}
    )
    if claims.get("typ") != "access":
        raise jwt.InvalidTokenError("not an access token")
    try:
        user_id = int(claims["sub"])
    except (TypeError, ValueError) as exc:
        raise jwt.InvalidTokenError("malformed subject") from exc
    return TokenData(
        user_id=user_id,
        role=str(claims.get("role", "viewer")),
        issued_at=datetime.fromtimestamp(claims["iat"], tz=UTC),
        expires_at=datetime.fromtimestamp(claims["exp"], tz=UTC),
    )


def generate_api_key() -> str:
    """A new random API key: ``dw_`` followed by 32 URL-safe characters."""
    return API_KEY_PREFIX + secrets.token_urlsafe(48)[:API_KEY_RANDOM_CHARS]


def hash_api_key(key: str) -> str:
    """Hex SHA-256 digest used to look keys up (keys are high-entropy, so no salt is needed)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def api_key_display_prefix(key: str) -> str:
    """First 8 characters of the key (e.g. ``dw_AbCdE``), safe to show in the UI."""
    return key[:API_KEY_DISPLAY_PREFIX_LEN]


def looks_like_api_key(value: str) -> bool:
    """Cheap shape check before touching the database."""
    return value.startswith(API_KEY_PREFIX) and len(value) == len(API_KEY_PREFIX) + (
        API_KEY_RANDOM_CHARS
    )


def digests_equal(a: str, b: str) -> bool:
    """Constant-time comparison of two digests."""
    return hmac.compare_digest(a.encode(), b.encode())
