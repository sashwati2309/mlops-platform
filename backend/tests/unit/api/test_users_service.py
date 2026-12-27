"""User service: creation, guards, authentication and API keys."""

from __future__ import annotations

from typing import Any

import pytest

from driftwise.db.models import Event, User
from driftwise.errors import (
    AuthenticationError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    ValidationFailedError,
)
from driftwise.services import users


def admin(session: Any) -> User:
    user = users.get_user_by_email(session, "admin@driftwise.dev")
    assert user is not None
    return user


def test_bootstrap_admin_only_once(ctx: Any, session: Any) -> None:
    assert admin(session).role == "admin"
    assert users.ensure_bootstrap_admin(session, ctx.settings) is None


def test_create_user_validates(session: Any) -> None:
    with pytest.raises(ValidationFailedError, match="role"):
        users.create_user(session, email="a@x.io", name="", password="longenough", role="god")
    with pytest.raises(ValidationFailedError, match="8 characters"):
        users.create_user(session, email="a@x.io", name="", password="short")
    user = users.create_user(session, email=" Ada@X.io ", name="", password="longenough")
    assert user.email == "ada@x.io"
    assert user.name == "ada"
    with pytest.raises(ConflictError):
        users.create_user(session, email="ADA@x.io", name="", password="longenough")
    assert session.query(Event).filter_by(type="user.created").count() >= 1


def test_last_admin_and_self_guards(session: Any) -> None:
    me = admin(session)
    with pytest.raises(ConflictError, match="last active admin"):
        users.update_user(session, me.id, actor=me, role="editor")
    with pytest.raises(ConflictError, match="last active admin"):
        users.update_user(session, me.id, actor=me, is_active=False)
    with pytest.raises(ConflictError, match="own account"):
        users.delete_user(session, me.id, actor=me)
    other = users.create_user(
        session, email="b@x.io", name="B", password="longenough", role="admin"
    )
    with pytest.raises(ConflictError, match="deactivate your own"):
        users.update_user(session, me.id, actor=me, is_active=False)
    users.update_user(
        session, other.id, actor=me, role="viewer", name="Bee", password="newpassword"
    )
    with pytest.raises(ConflictError, match="last active admin"):
        users.delete_user(session, me.id, actor=other)
    users.delete_user(session, other.id, actor=me)
    with pytest.raises(NotFoundError):
        users.get_user(session, other.id)


def test_authenticate(session: Any) -> None:
    from tests.conftest import PASSWORD

    assert users.authenticate(session, "ADMIN@driftwise.dev", PASSWORD).last_login_at
    with pytest.raises(AuthenticationError):
        users.authenticate(session, "admin@driftwise.dev", "nope")
    with pytest.raises(AuthenticationError):
        users.authenticate(session, "ghost@driftwise.dev", "nope")
    u = users.create_user(session, email="c@x.io", name="C", password="longenough")
    users.update_user(session, u.id, actor=admin(session), is_active=False)
    with pytest.raises(PermissionDeniedError):
        users.authenticate(session, "c@x.io", "longenough")


def test_api_keys_lifecycle(session: Any) -> None:
    me = admin(session)
    editor = users.create_user(
        session, email="e@x.io", name="E", password="longenough", role="editor"
    )
    created = users.create_api_key(session, editor, "  ")
    assert created.api_key.name == "API key"
    assert created.plaintext.startswith(created.api_key.prefix)
    assert users.authenticate_api_key(session, created.plaintext).user.id == editor.id
    assert created.api_key.last_used_at is not None
    assert [k.id for k in users.list_api_keys(session, editor)] == [created.api_key.id]
    assert len(users.list_api_keys(session, me)) == 1
    with pytest.raises(NotFoundError):
        users.revoke_api_key(
            session,
            created.api_key.id,
            actor=users.create_user(
                session, email="v@x.io", name="V", password="longenough", role="editor"
            ),
        )
    users.revoke_api_key(session, created.api_key.id, actor=editor)
    users.revoke_api_key(session, created.api_key.id, actor=me)  # idempotent
    with pytest.raises(AuthenticationError):
        users.authenticate_api_key(session, created.plaintext)
    with pytest.raises(AuthenticationError):
        users.authenticate_api_key(session, "garbage")


def test_disabled_owner_key_is_refused(session: Any) -> None:
    editor = users.create_user(
        session, email="f@x.io", name="F", password="longenough", role="editor"
    )
    key = users.create_api_key(session, editor, "k").plaintext
    users.update_user(session, editor.id, actor=admin(session), is_active=False)
    with pytest.raises(PermissionDeniedError):
        users.authenticate_api_key(session, key)
