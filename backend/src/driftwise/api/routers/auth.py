"""Authentication, users (admin) and API keys."""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from driftwise.api.deps import Admin, CtxDep, Editor, SessionDep, Viewer
from driftwise.api.schemas.auth import (
    ApiKey,
    ApiKeyCreate,
    ApiKeyCreated,
    LoginRequest,
    TokenResponse,
    User,
    UserCreate,
    UserUpdate,
)
from driftwise.api.schemas.common import error_responses
from driftwise.db import models as orm
from driftwise.errors import AuthenticationError, RateLimitedError
from driftwise.services import security, users
from driftwise.services.ratelimit import login_key

router = APIRouter()


def _api_key(key: orm.ApiKey) -> ApiKey:
    return ApiKey(
        id=key.id,
        name=key.name,
        prefix=key.prefix,
        created_at=key.created_at,
        last_used_at=key.last_used_at,
        revoked_at=key.revoked_at,
        user_email=key.user.email,
    )


@router.post(
    "/auth/login",
    response_model=TokenResponse,
    tags=["auth"],
    summary="Log in with email and password",
    responses=error_responses(401, 403, 422, 429),
)
def login(body: LoginRequest, request: Request, ctx: CtxDep, session: SessionDep) -> TokenResponse:
    """Exchange credentials for a bearer token used by the web console.

    Repeated failures for the same e-mail from the same address are throttled: after
    `LOGIN_MAX_ATTEMPTS` failures within `LOGIN_WINDOW_SECONDS` the endpoint answers
    `429 rate_limited` with a `Retry-After` header until the window has passed.
    """
    limiter = ctx.login_limiter
    key = login_key(body.email, request.client.host if request.client else None)
    retry_after = limiter.retry_after(key)
    if retry_after is not None:
        raise RateLimitedError(
            "Too many failed sign-in attempts; try again later",
            retry_after=retry_after,
        )
    try:
        user = users.authenticate(session, body.email, body.password)
    except AuthenticationError:
        limiter.record_failure(key)
        raise
    limiter.reset(key)
    token, expires_in = security.create_access_token(
        user.id,
        user.role,
        secret=ctx.settings.jwt_secret,
        expires_minutes=ctx.settings.access_token_expire_minutes,
    )
    return TokenResponse(access_token=token, expires_in=expires_in, user=User.model_validate(user))


@router.get(
    "/auth/me",
    response_model=User,
    tags=["auth"],
    summary="Current user",
    responses=error_responses(401),
)
def current_user(principal: Viewer) -> User:
    """The user behind the bearer token or API key."""
    return User.model_validate(principal.user)


# ------------------------------------------------------------------------------- users
@router.get(
    "/users",
    response_model=list[User],
    tags=["users"],
    summary="List users",
    responses=error_responses(401, 403),
)
def list_users(_: Admin, session: SessionDep) -> list[User]:
    return [User.model_validate(u) for u in users.list_users(session)]


@router.post(
    "/users",
    response_model=User,
    status_code=status.HTTP_201_CREATED,
    tags=["users"],
    summary="Create a user",
    responses=error_responses(401, 403, 409, 422),
)
def create_user(body: UserCreate, principal: Admin, session: SessionDep) -> User:
    user = users.create_user(
        session,
        email=body.email,
        name=body.name,
        password=body.password,
        role=body.role,
        actor=principal.email,
    )
    return User.model_validate(user)


@router.patch(
    "/users/{user_id}",
    response_model=User,
    tags=["users"],
    summary="Update a user",
    responses=error_responses(401, 403, 404, 409, 422),
)
def update_user(user_id: int, body: UserUpdate, principal: Admin, session: SessionDep) -> User:
    """Change name, role, active flag or password. The last active admin cannot be demoted."""
    user = users.update_user(
        session,
        user_id,
        actor=principal.user,
        name=body.name,
        role=body.role,
        is_active=body.is_active,
        password=body.password,
    )
    return User.model_validate(user)


@router.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["users"],
    summary="Delete a user",
    responses=error_responses(401, 403, 404, 409),
)
def delete_user(user_id: int, principal: Admin, session: SessionDep) -> None:
    """Delete a user (you cannot delete yourself or the last active admin)."""
    users.delete_user(session, user_id, actor=principal.user)


# ---------------------------------------------------------------------------- API keys
@router.get(
    "/api-keys",
    response_model=list[ApiKey],
    tags=["api-keys"],
    summary="List API keys",
    responses=error_responses(401, 403),
)
def list_api_keys(principal: Editor, session: SessionDep) -> list[ApiKey]:
    """Your own keys (admins see every key)."""
    return [_api_key(k) for k in users.list_api_keys(session, principal.user)]


@router.post(
    "/api-keys",
    response_model=ApiKeyCreated,
    status_code=status.HTTP_201_CREATED,
    tags=["api-keys"],
    summary="Create an API key",
    responses=error_responses(401, 403, 422),
)
def create_api_key(body: ApiKeyCreate, principal: Editor, session: SessionDep) -> ApiKeyCreated:
    """Create a key that acts with your role. The plaintext `key` is returned only once."""
    created = users.create_api_key(session, principal.user, body.name)
    return ApiKeyCreated(**_api_key(created.api_key).model_dump(), key=created.plaintext)


@router.delete(
    "/api-keys/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["api-keys"],
    summary="Revoke an API key",
    responses=error_responses(401, 403, 404),
)
def revoke_api_key(key_id: int, principal: Editor, session: SessionDep) -> None:
    users.revoke_api_key(session, key_id, actor=principal.user)
