"""User accounts, authentication and API keys."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from driftwise.config import Settings
from driftwise.db.base import utcnow
from driftwise.db.models import ROLES, ApiKey, User
from driftwise.errors import (
    AuthenticationError,
    BadRequestError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    ValidationFailedError,
)
from driftwise.services import events, security

logger = logging.getLogger(__name__)

MIN_PASSWORD_LENGTH = 8


def normalize_email(email: str) -> str:
    return email.strip().lower()


def _check_role(role: str) -> None:
    if role not in ROLES:
        raise ValidationFailedError(
            f"Unknown role '{role}'", code="invalid_role", details={"allowed": list(ROLES)}
        )


def _check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValidationFailedError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters",
            code="weak_password",
        )


def get_user(session: Session, user_id: int) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise NotFoundError(f"User {user_id} not found")
    return user


def get_user_by_email(session: Session, email: str) -> User | None:
    return session.scalar(select(User).where(User.email == normalize_email(email)))


def list_users(session: Session) -> list[User]:
    return list(session.scalars(select(User).order_by(User.id)).all())


def count_active_admins(session: Session) -> int:
    return int(
        session.scalar(
            select(func.count())
            .select_from(User)
            .where(User.role == "admin", User.is_active.is_(True))
        )
        or 0
    )


def _email_taken(email: str) -> ConflictError:
    return ConflictError(f"A user with email {email} already exists", code="email_taken")


def _lock_admins(session: Session) -> None:
    """Make concurrent requests that may remove an admin take turns until this one commits.

    A no-op ``UPDATE`` locks the rows on Postgres and the database on SQLite, which has no
    ``SELECT ... FOR UPDATE``. Whoever waited then counts what the other request left.
    """
    session.execute(
        update(User)
        .where(User.role == "admin", User.is_active.is_(True))
        .values(role=User.role)
        .execution_options(synchronize_session=False)
    )


def _reload_user(session: Session, user_id: int) -> User:
    user = session.get(User, user_id, populate_existing=True)
    if user is None:
        raise NotFoundError(f"User {user_id} not found")
    return user


def create_user(
    session: Session,
    *,
    email: str,
    name: str,
    password: str,
    role: str = "viewer",
    actor: str | None = None,
    enforce_policy: bool = True,
) -> User:
    """Create a user. Raises ``ConflictError`` (``email_taken``) for duplicate emails."""
    _check_role(role)
    if enforce_policy:
        _check_password(password)
    email = normalize_email(email)
    if get_user_by_email(session, email) is not None:
        raise _email_taken(email)
    user = User(
        email=email,
        name=name or email.split("@", 1)[0],
        hashed_password=security.hash_password(password),
        role=role,
        is_active=True,
    )
    session.add(user)
    try:
        session.flush()
    except IntegrityError as exc:  # the same address was created after the check above
        session.rollback()
        raise _email_taken(email) from exc
    events.emit(
        session,
        "user.created",
        f"User {email} created",
        message=f"Role: {role}",
        severity="info",
        payload={"user_id": user.id, "role": role},
        actor=actor,
        commit=False,
    )
    session.commit()
    return user


def update_user(
    session: Session,
    user_id: int,
    *,
    actor: User,
    name: str | None = None,
    role: str | None = None,
    is_active: bool | None = None,
    password: str | None = None,
) -> User:
    """Update a user, refusing changes that would leave the system without an active admin."""
    user = get_user(session, user_id)
    may_remove_admin = (role is not None and role != "admin") or is_active is False
    if may_remove_admin:
        _lock_admins(session)
        user = _reload_user(session, user_id)
    losing_admin = may_remove_admin and user.role == "admin" and user.is_active
    if losing_admin and count_active_admins(session) <= 1:
        raise ConflictError(
            "This is the last active admin; promote someone else first", code="last_admin"
        )
    if user.id == actor.id and is_active is False:
        raise ConflictError("You cannot deactivate your own account", code="cannot_modify_self")
    if name is not None:
        user.name = name
    if role is not None:
        _check_role(role)
        user.role = role
    if is_active is not None:
        user.is_active = is_active
    if password is not None:
        _set_password(session, user, password, actor=actor.email, reason="reset by an admin")
    session.commit()
    return user


def _set_password(session: Session, user: User, password: str, *, actor: str, reason: str) -> None:
    """Store a new password hash, revoke existing sessions and record ``user.password_changed``."""
    _check_password(password)
    user.hashed_password = security.hash_password(password)
    # Tokens issued before this instant answer 401 token_revoked (see deps.get_principal).
    user.password_changed_at = utcnow()
    events.emit(
        session,
        "user.password_changed",
        f"Password changed for {user.email}",
        message=f"{reason.capitalize()}; existing sessions were signed out",
        severity="info",
        payload={"user_id": user.id, "reason": reason},
        actor=actor,
        commit=False,
    )


def change_own_password(
    session: Session, user: User, *, current_password: str, new_password: str
) -> User:
    """Self-service password change: checks the current password first.

    Raises ``BadRequestError`` (``invalid_password``) for a wrong current password and
    ``ValidationFailedError`` (``password_unchanged`` / ``weak_password``) for an unusable new one.
    """
    if not security.verify_password(current_password, user.hashed_password):
        raise BadRequestError("The current password is wrong", code="invalid_password")
    if new_password == current_password:
        raise ValidationFailedError(
            "The new password must differ from the current one", code="password_unchanged"
        )
    _set_password(session, user, new_password, actor=user.email, reason="changed by the user")
    session.commit()
    return user


def reset_password(session: Session, email: str, password: str, *, actor: str = "cli") -> User:
    """Operator reset (``driftwise reset-password``): no current password needed."""
    user = get_user_by_email(session, email)
    if user is None:
        raise NotFoundError(f"No user with email {normalize_email(email)}")
    _set_password(session, user, password, actor=actor, reason=f"reset via {actor}")
    session.commit()
    return user


def delete_user(session: Session, user_id: int, *, actor: User) -> None:
    user = get_user(session, user_id)
    if user.id == actor.id:
        raise ConflictError("You cannot delete your own account", code="cannot_delete_self")
    _lock_admins(session)
    user = _reload_user(session, user_id)
    if user.role == "admin" and user.is_active and count_active_admins(session) <= 1:
        raise ConflictError("Cannot delete the last active admin", code="last_admin")
    session.delete(user)
    session.commit()


def authenticate(session: Session, email: str, password: str) -> User:
    """Check credentials and record ``last_login_at``.

    Wrong email and wrong password produce the same error so accounts cannot be enumerated.
    """
    user = get_user_by_email(session, email)
    if user is None:
        security.dummy_password_check(password)  # same cost as a wrong password
        raise AuthenticationError("Invalid email or password", code="invalid_credentials")
    if not security.verify_password(password, user.hashed_password):
        raise AuthenticationError("Invalid email or password", code="invalid_credentials")
    if not user.is_active:
        raise PermissionDeniedError("This account is disabled", code="account_disabled")
    user.last_login_at = utcnow()
    session.commit()
    return user


def ensure_bootstrap_admin(session: Session, settings: Settings) -> User | None:
    """Create the bootstrap admin from settings when the user table is empty."""
    if session.scalar(select(func.count()).select_from(User)):
        return None
    try:
        user = create_user(
            session,
            email=settings.admin_email,
            name="Administrator",
            password=settings.bootstrap_password,
            role="admin",
            actor="system",
            enforce_policy=False,
        )
    except ConflictError:  # another API process starting at the same time was faster
        return None
    logger.info("Created bootstrap admin %s", user.email)
    return user


# ---------------------------------------------------------------------------------- API keys
@dataclass(frozen=True)
class CreatedApiKey:
    """A freshly created key; ``plaintext`` is returned to the caller exactly once."""

    api_key: ApiKey
    plaintext: str


def create_api_key(
    session: Session,
    user: User,
    name: str,
    *,
    access: str = "full",
    expires_in_days: int | None = None,
) -> CreatedApiKey:
    plaintext = security.generate_api_key()
    key = ApiKey(
        name=name.strip() or "API key",
        prefix=security.api_key_display_prefix(plaintext),
        hashed_key=security.hash_api_key(plaintext),
        user_id=user.id,
        access=access,
        expires_at=utcnow() + timedelta(days=expires_in_days) if expires_in_days else None,
    )
    session.add(key)
    session.flush()
    events.emit(
        session,
        "api_key.created",
        f"API key '{key.name}' created",
        message=f"Prefix {key.prefix}…, {access} access",
        payload={"api_key_id": key.id, "prefix": key.prefix, "access": access},
        actor=user.email,
        commit=False,
    )
    session.commit()
    return CreatedApiKey(api_key=key, plaintext=plaintext)


def list_api_keys(session: Session, user: User) -> list[ApiKey]:
    """Own keys for editors; every key for admins. Newest first."""
    query = select(ApiKey).order_by(ApiKey.created_at.desc(), ApiKey.id.desc())
    if user.role != "admin":
        query = query.where(ApiKey.user_id == user.id)
    return list(session.scalars(query).all())


def revoke_api_key(session: Session, key_id: int, *, actor: User) -> ApiKey:
    key = session.get(ApiKey, key_id)
    if key is None or (actor.role != "admin" and key.user_id != actor.id):
        raise NotFoundError(f"API key {key_id} not found")
    if key.revoked_at is None:
        key.revoked_at = utcnow()
        events.emit(
            session,
            "api_key.revoked",
            f"API key '{key.name}' revoked",
            severity="warning",
            payload={"api_key_id": key.id, "prefix": key.prefix},
            actor=actor.email,
            commit=False,
        )
        session.commit()
    return key


def authenticate_api_key(session: Session, plaintext: str) -> ApiKey:
    """Find a usable key (``key.user`` is its active owner) and stamp ``last_used_at``."""
    if not security.looks_like_api_key(plaintext):
        raise AuthenticationError("Invalid API key", code="invalid_api_key")
    digest = security.hash_api_key(plaintext)
    key = session.scalar(select(ApiKey).where(ApiKey.hashed_key == digest))
    # The indexed lookup finds the candidate; the constant-time compare is defence in depth so the
    # final decision never depends on a short-circuiting string comparison.
    if key is None or not security.digests_equal(key.hashed_key, digest):
        raise AuthenticationError("Invalid or revoked API key", code="invalid_api_key")
    if key.revoked_at is not None:
        raise AuthenticationError("Invalid or revoked API key", code="invalid_api_key")
    if key.expires_at is not None and key.expires_at <= utcnow():
        raise AuthenticationError(
            f"This API key expired on {key.expires_at:%Y-%m-%d}; create a new one",
            code="api_key_expired",
        )
    if not key.user.is_active:
        raise PermissionDeniedError("The key's owner is disabled", code="account_disabled")
    key.last_used_at = utcnow()
    session.commit()
    return key
