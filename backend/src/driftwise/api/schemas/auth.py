"""Authentication, users and API keys."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import EmailStr, Field

from driftwise.api.schemas.common import Schema

Role = Literal["viewer", "editor", "admin"]
Access = Literal["read", "predict", "full"]


class LoginRequest(Schema):
    email: EmailStr = Field(examples=["admin@driftwise.dev"])
    password: str = Field(min_length=1, examples=["driftwise"])


class User(Schema):
    """A console user."""

    id: int
    email: str = Field(examples=["admin@driftwise.dev"])
    name: str = Field(examples=["Administrator"])
    role: Role
    is_active: bool
    created_at: datetime
    last_login_at: datetime | None = None


class TokenResponse(Schema):
    """A bearer token for the console. Send it as ``Authorization: Bearer <access_token>``."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - OAuth2 token type, not a secret
    expires_in: int = Field(description="Seconds until the token expires.", examples=[43200])
    user: User


class UserCreate(Schema):
    email: EmailStr = Field(examples=["dana@example.com"])
    name: str = Field(default="", max_length=200, examples=["Dana Scientist"])
    password: str = Field(min_length=8, max_length=256)
    role: Role = "viewer"


class UserUpdate(Schema):
    name: str | None = Field(default=None, max_length=200)
    role: Role | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=256)


class PasswordChange(Schema):
    """Change your own password (``POST /auth/password``)."""

    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(
        min_length=8, max_length=256, description="At least 8 characters; must differ."
    )


class ApiKey(Schema):
    """An API key (the secret itself is never returned again after creation)."""

    id: int
    name: str = Field(examples=["ci-pipeline"])
    prefix: str = Field(description="First 8 characters, for recognition.", examples=["dw_AbC12"])
    created_at: datetime
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    access: Access = Field(
        description="`read`: look only. `predict`: also predict and send feedback. `full`: "
        "everything the owner's role allows. Never more than the owner's role."
    )
    expires_at: datetime | None = Field(default=None, description="Null: the key never expires.")
    user_email: str


class ApiKeyCreate(Schema):
    name: str = Field(min_length=1, max_length=200, examples=["ci-pipeline"])
    access: Access = "full"
    expires_in_days: int | None = Field(
        default=None, ge=1, le=3650, description="Omit for a key that never expires."
    )


class ApiKeyCreated(ApiKey):
    key: str = Field(
        description="The plaintext key. Shown exactly once — store it securely.",
        examples=["dw_EXAMPLEexampleEXAMPLEexample00"],
    )
