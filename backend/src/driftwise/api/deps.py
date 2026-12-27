"""FastAPI dependencies: application context, DB session and authentication/RBAC."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypeVar

import jwt
from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from driftwise.db.models import User
from driftwise.errors import AuthenticationError, PermissionDeniedError
from driftwise.services import features, security, users
from driftwise.services.context import AppContext

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="JWT from `POST /api/v1/auth/login` (used by the web console).",
)
api_key_scheme = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    scheme_name="ApiKeyAuth",
    description="Machine credential created under Settings → API keys (`dw_...`).",
)

Role = Literal["viewer", "editor", "admin"]
F = TypeVar("F", bound=Callable[..., Any])


def predict_access(endpoint: F) -> F:
    """Open a write route to API keys with ``predict`` access. Put it directly above ``def``.

    Without it a write route needs a ``full`` key, so a new route is closed until somebody decides.
    """
    endpoint.__dict__["api_key_access"] = "predict"
    return endpoint


def get_ctx(request: Request) -> AppContext:
    ctx: AppContext = request.app.state.ctx
    return ctx


def get_session(ctx: Annotated[AppContext, Depends(get_ctx)]) -> Iterator[Session]:
    with ctx.db.session() as session:
        yield session


CtxDep = Annotated[AppContext, Depends(get_ctx)]
SessionDep = Annotated[Session, Depends(get_session)]


@dataclass(frozen=True)
class Principal:
    """The authenticated caller."""

    user: User
    via: Literal["jwt", "api_key"]
    #: Access level of the API key; a console session is never narrowed.
    access: str = "full"

    @property
    def email(self) -> str:
        return self.user.email

    @property
    def role(self) -> str:
        return self.user.role


def authenticate(
    ctx: CtxDep,
    session: SessionDep,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Security(bearer_scheme)],
    api_key: Annotated[str | None, Security(api_key_scheme)],
) -> Principal:
    """Resolve a bearer token or an ``X-API-Key`` header to an active user."""
    if api_key:
        key = users.authenticate_api_key(session, api_key)
        return Principal(key.user, "api_key", key.access)
    if bearer is None or not bearer.credentials:
        raise AuthenticationError("Authentication required", code="not_authenticated")
    try:
        token = security.decode_access_token(bearer.credentials, secret=ctx.settings.jwt_secret)
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Your session has expired", code="token_expired") from exc
    except jwt.PyJWTError as exc:
        raise AuthenticationError("Invalid access token", code="invalid_token") from exc
    user = session.get(User, token.user_id)
    # SQLite gives the id of a deleted user to the next new one: a token older than the account
    # belonged to somebody else.
    if user is None or security.token_predates(token.issued_at, user.created_at):
        raise AuthenticationError("Invalid access token", code="invalid_token")
    if not user.is_active:
        raise PermissionDeniedError("This account is disabled", code="account_disabled")
    if security.token_predates(token.issued_at, user.password_changed_at):
        raise AuthenticationError(
            "Your password was changed; please sign in again", code="token_revoked"
        )
    # The role always comes from the database (``Principal.role``), never from the token.
    return Principal(user, "jwt")


def get_principal(
    request: Request, principal: Annotated[Principal, Depends(authenticate)]
) -> Principal:
    """The caller, after checking that its API key may use this route.

    Reading (GET) needs ``read``, a route marked with :func:`predict_access` needs ``predict``,
    everything else ``full``. Every role check depends on this, so no route can forget it.
    """
    if request.method in ("GET", "HEAD"):
        needed = "read"
    else:
        needed = getattr(request.scope.get("endpoint"), "api_key_access", "full")
    if not security.access_at_least(principal.access, needed):
        raise PermissionDeniedError(
            f"This action needs an API key with {needed} access; this key has {principal.access}",
            code="insufficient_scope",
            details={"required_access": needed, "key_access": principal.access},
        )
    return principal


def require_role(minimum: Role) -> Callable[..., Principal]:
    """Dependency factory: the caller must have at least ``minimum`` (viewer < editor < admin)."""

    def dependency(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
        if not security.role_at_least(principal.role, minimum):
            raise PermissionDeniedError(
                f"This action requires the {minimum} role",
                code="forbidden",
                details={"required_role": minimum, "your_role": principal.role},
            )
        return principal

    dependency.__name__ = f"require_{minimum}"
    return dependency


def require_session(minimum: Role) -> Callable[..., Principal]:
    """Like :func:`require_role`, but only for a signed-in console session (a bearer token).

    API keys are machine credentials: they may predict, send feedback and automate the model
    lifecycle, but never mint more keys, manage users or change a password — otherwise a leaked
    key could create its own successor before it is revoked. The session check comes first, so
    an API key always gets ``403 session_required`` here, whatever its owner's role or access.
    """
    check_role = require_role(minimum)

    def dependency(principal: Annotated[Principal, Depends(authenticate)]) -> Principal:
        if principal.via != "jwt":
            raise PermissionDeniedError(
                "This action needs a signed-in console session; API keys cannot manage API "
                "keys, users, alert channels or passwords",
                code="session_required",
                details={"auth": principal.via},
            )
        return check_role(principal)

    dependency.__name__ = f"require_{minimum}_session"
    return dependency


Viewer = Annotated[Principal, Depends(require_role("viewer"))]
Editor = Annotated[Principal, Depends(require_role("editor"))]
Admin = Annotated[Principal, Depends(require_role("admin"))]
#: Session-only variants (W4 contract item 2): API keys, users, alert channels, own password.
ViewerSession = Annotated[Principal, Depends(require_session("viewer"))]
EditorSession = Annotated[Principal, Depends(require_session("editor"))]
AdminSession = Annotated[Principal, Depends(require_session("admin"))]


def require_feature(key: str, *others: str) -> Any:
    """Route dependency: ``403 feature_disabled`` while an optional part is switched off.

    A route that serves several parts names them all and works while any of them is on.

    Put it on the router or in ``dependencies=[...]`` of a route. The caller is authenticated
    first, so an anonymous request still gets a 401. Role, key access and the session-only rule
    stay the route's own checks, so their answers do not depend on the switch.
    """

    def dependency(
        _: Annotated[Principal, Depends(authenticate)], ctx: CtxDep, session: SessionDep
    ) -> None:
        if not any(features.is_enabled(session, ctx.settings, k) for k in others):
            features.ensure_enabled(session, ctx.settings, key)

    dependency.__name__ = f"require_feature_{key}"
    return Depends(dependency)
