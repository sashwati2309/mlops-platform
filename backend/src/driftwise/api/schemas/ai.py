"""AI connection, usage, insights and assistant chats."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, SecretStr

from driftwise.api.schemas.common import Schema

ProviderKind = Literal["anthropic", "openai", "gemini", "vertex", "openai_compatible"]


class AIProvider(Schema):
    kind: ProviderKind
    label: str = Field(examples=["Claude (Anthropic)"])
    credential: Literal["api_key", "optional_key", "service_account"]
    default_model: str = Field(description="Used when no model is given; empty means required.")
    model_hint: str
    base_url_hint: str


class AISettings(Schema):
    """The AI connection as an admin sees it. Keys are never returned, only a masked hint."""

    configured: bool = Field(description="Enough is stored to call the provider.")
    provider: ProviderKind | None = None
    base_url: str = Field(description="Empty: the provider's public address.")
    model: str
    has_key: bool
    key_hint: str = Field(
        description="The key's last characters, e.g. `…a1b2`.", examples=["…a1b2"]
    )
    has_service_account: bool
    service_account_email: str = Field(description="`client_email` of the stored service.json.")
    vertex_project: str
    vertex_region: str
    monthly_token_limit: int = Field(description="Tokens per calendar month (UTC); 0 = no limit.")
    allow_raw_rows: bool = Field(
        description="The assistant may read single prediction rows (inputs and outputs)."
    )
    secrets_readable: bool = Field(
        description="False when the encryption key changed since the key was stored."
    )
    updated_at: datetime | None = None
    updated_by: str | None = None
    providers: list[AIProvider] = Field(default_factory=list)


class AISettingsUpdate(Schema):
    """Fields left out keep their value. For `api_key` and `service_account_json`, `""` removes
    the stored value. Choosing another provider removes the old provider's credentials."""

    provider: ProviderKind | None = None
    base_url: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=200)
    api_key: SecretStr | None = Field(default=None, description="Write only.")
    service_account_json: SecretStr | None = Field(
        default=None, description="Contents of a Google Cloud service account key file. Write only."
    )
    vertex_project: str | None = Field(default=None, max_length=200)
    vertex_region: str | None = Field(default=None, max_length=64)
    monthly_token_limit: int | None = Field(default=None, ge=0, le=2_000_000_000)
    allow_raw_rows: bool | None = None

    def changes(self) -> dict[str, object]:
        data: dict[str, object] = self.model_dump(exclude_unset=True, exclude_none=True)
        for name in ("api_key", "service_account_json"):
            secret = getattr(self, name)
            if secret is not None:
                data[name] = secret.get_secret_value()
        return data


class AITestResult(Schema):
    ok: bool
    code: str | None = Field(default=None, examples=["ai_auth_failed"])
    message: str
    latency_ms: float
    tokens: int = 0


class AIUsageFeature(Schema):
    feature: Literal["insights", "assistant", "test"]
    input_tokens: int
    output_tokens: int
    requests: int


class AIUsageMonth(Schema):
    month: str = Field(examples=["2026-12"])
    tokens: int


class AIUsage(Schema):
    month: str = Field(examples=["2026-12"])
    used_tokens: int
    limit: int = Field(description="0 = no limit.")
    remaining: int | None = None
    limit_reached: bool
    by_feature: list[AIUsageFeature]
    history: list[AIUsageMonth] = Field(description="Up to six months, oldest first.")


class AIStatus(Schema):
    """What every signed-in user may know about the AI connection (no secrets, no limits)."""

    configured: bool
    provider: ProviderKind | None = None
    provider_label: str | None = None
    model: str | None = None
    limit_reached: bool
    allow_raw_rows: bool


class InsightNote(Schema):
    text: str
    tone: Literal["info", "good", "warning"]


class Insights(Schema):
    scope: str = Field(examples=["overview", "model:churn", "drift_report:12"])
    source: Literal["rule", "ai"]
    label: Literal["Rule-based", "AI"]
    notes: list[InsightNote]
    generated_at: datetime
    cached: bool
    model: str | None = Field(default=None, description="The AI model that wrote the notes.")
    fallback_reason: str | None = Field(
        default=None,
        description="Why rule-based notes are shown although an AI service is connected, "
        "e.g. `ai_limit_reached`, `ai_unavailable`, `ai_notes_rejected`.",
    )


class Source(Schema):
    label: str
    href: str = Field(description="A path in the console, e.g. `/models/churn`.")


class ChatMessage(Schema):
    id: int
    role: Literal["user", "assistant"]
    content: str
    sources: list[Source]
    tools: list[str] = Field(description="Names of the tools the answer used.")
    input_tokens: int
    output_tokens: int
    error: str | None = None
    created_at: datetime


class Conversation(Schema):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    n_messages: int


class ConversationDetail(Conversation):
    messages: list[ChatMessage]


class ConversationCreate(Schema):
    title: str | None = Field(default=None, max_length=200)


class ConversationUpdate(Schema):
    title: str = Field(min_length=1, max_length=200)


class Question(Schema):
    content: str = Field(min_length=1, max_length=4000)
    page: str | None = Field(
        default=None, max_length=200, description="Console path the person is looking at."
    )
