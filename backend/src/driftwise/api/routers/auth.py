"""Authentication, users (admin) and API keys."""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from driftwise.api.deps import (
    AdminSession,
    CtxDep,
    EditorSession,
    SessionDep,
    Viewer,
    ViewerSession,
)
from driftwise.api.schemas.auth import (
    ApiKey,
    ApiKeyCreate,
    ApiKeyCreated,
    LoginRequest,
    PasswordChange,
    TokenResponse,
    User,
    UserCreate,
    UserUpdate,
)
from driftwise.api.schemas.common import error_responses
from driftwise.db import models as orm
from driftwise.errors import AuthenticationError, BadRequestError, RateLimitedError
from driftwise.services import security, users
from driftwise.services.ratelimit import LockedOutError, login_key, password_key

router = APIRouter()


def _api_key(key: orm.ApiKey) -> ApiKey:
    return ApiKey(
        id=key.id,
        name=key.name,
        prefix=key.prefix,
        created_at=key.created_at,
        last_used_at=key.last_used_at,
        revoked_at=key.revoked_at,
        access=key.access,  # type: ignore[arg-type]
        expires_at=key.expires_at,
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
    try:
        with limiter.attempt(key, failure=AuthenticationError):
            user = users.authenticate(session, body.email, body.password)
    except LockedOutError as exc:
        raise RateLimitedError(
            "Too many failed sign-in attempts; try again later", retry_after=exc.retry_after
        ) from None
    return _token_response(ctx, user)


def _token_response(ctx: CtxDep, user: orm.User) -> TokenResponse:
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


@router.post(
    "/auth/password",
    response_model=TokenResponse,
    tags=["auth"],
    summary="Change your own password",
    responses=error_responses(400, 401, 403, 422, 429),
)
def change_password(
    body: PasswordChange,
    principal: ViewerSession,
    request: Request,
    ctx: CtxDep,
    session: SessionDep,
) -> TokenResponse:
    """Change the signed-in user's password and return a fresh token.

    Every token issued before the change stops working (`401 token_revoked`), so other browsers
    are signed out; keep using the token in this response. API keys are not affected. A wrong
    `current_password` answers `400 invalid_password` and counts towards the same throttle as
    failed sign-ins (`429 rate_limited`). Requires a console session: API keys get
    `403 session_required`.
    """
    limiter = ctx.login_limiter
    key = password_key(principal.email, request.client.host if request.client else None)
    try:
        with limiter.attempt(key, failure=BadRequestError):
            user = users.change_own_password(
                session,
                principal.user,
                current_password=body.current_password,
                new_password=body.new_password,
            )
    except LockedOutError as exc:
        raise RateLimitedError(
            "Too many wrong passwords; try again later", retry_after=exc.retry_after
        ) from None
    return _token_response(ctx, user)


# ------------------------------------------------------------------------------- users
@router.get(
    "/users",
    response_model=list[User],
    tags=["users"],
    summary="List users",
    responses=error_responses(401, 403),
)
def list_users(_: AdminSession, session: SessionDep) -> list[User]:
    return [User.model_validate(u) for u in users.list_users(session)]


@router.post(
    "/users",
    response_model=User,
    status_code=status.HTTP_201_CREATED,
    tags=["users"],
    summary="Create a user",
    responses=error_responses(401, 403, 409, 422),
)
def create_user(body: UserCreate, principal: AdminSession, session: SessionDep) -> User:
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
def update_user(
    user_id: int, body: UserUpdate, principal: AdminSession, session: SessionDep
) -> User:
    """Change name, role, active flag or password. The last active admin cannot be demoted.

    Setting `password` (an admin reset) signs that user out everywhere: their existing tokens
    answer `401 token_revoked`.
    """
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
def delete_user(user_id: int, principal: AdminSession, session: SessionDep) -> None:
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
def list_api_keys(principal: EditorSession, session: SessionDep) -> list[ApiKey]:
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
def create_api_key(
    body: ApiKeyCreate, principal: EditorSession, session: SessionDep
) -> ApiKeyCreated:
    """Create a key that acts with your role, narrowed by `access`.

    The plaintext `key` is returned only once. After its expiry a key answers
    `401 api_key_expired`; a call above its level answers `403 insufficient_scope`.
    """
    created = users.create_api_key(
        session,
        principal.user,
        body.name,
        access=body.access,
        expires_in_days=body.expires_in_days,
    )
    return ApiKeyCreated(**_api_key(created.api_key).model_dump(), key=created.plaintext)


@router.delete(
    "/api-keys/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["api-keys"],
    summary="Revoke an API key",
    responses=error_responses(401, 403, 404),
)
def revoke_api_key(key_id: int, principal: EditorSession, session: SessionDep) -> None:
    users.revoke_api_key(session, key_id, actor=principal.user)
