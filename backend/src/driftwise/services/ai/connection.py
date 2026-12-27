"""The workspace's AI connection: stored settings, what the API may show of them, the provider.

There is at most one row in ``ai_settings``. Keys and the service account are encrypted
(:mod:`driftwise.services.ai.crypto`) and never leave this module in clear text except inside the
:class:`~driftwise.services.ai.providers.Provider` that uses them.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

from sqlalchemy import delete
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import AIInsight, AISettings
from driftwise.errors import ConflictError, ValidationFailedError
from driftwise.services import events
from driftwise.services.ai import crypto
from driftwise.services.ai.providers import (
    AnthropicProvider,
    GeminiProvider,
    Message,
    OpenAICompatibleProvider,
    OpenAIProvider,
    Provider,
    ProviderError,
    VertexProvider,
    check_base_url,
    parse_service_account,
)

if TYPE_CHECKING:
    import httpx

    from driftwise.config import Settings

logger = logging.getLogger(__name__)

ROW_ID = 1
MAX_KEY_LENGTH = 4096
MAX_TOKEN_LIMIT = 2_000_000_000


@dataclass(frozen=True)
class ProviderInfo:
    kind: str
    label: str
    #: ``api_key`` (required), ``optional_key`` or ``service_account``.
    credential: str
    default_model: str
    model_hint: str
    base_url_hint: str


PROVIDER_INFO: dict[str, ProviderInfo] = {
    p.kind: p
    for p in (
        ProviderInfo(
            "anthropic",
            "Claude (Anthropic)",
            "api_key",
            "claude-opus-5-6",
            "claude-opus-5-6",
            AnthropicProvider.default_base_url(),
        ),
        ProviderInfo(
            "openai",
            "OpenAI (ChatGPT)",
            "api_key",
            "",
            "A chat model of your OpenAI account",
            OpenAIProvider.default_base_url(),
        ),
        ProviderInfo(
            "gemini",
            "Gemini (Google AI)",
            "api_key",
            "",
            "A Gemini model, e.g. gemini-2.5-flash",
            GeminiProvider.default_base_url(),
        ),
        ProviderInfo(
            "vertex",
            "Vertex AI (Google Cloud)",
            "service_account",
            "",
            "A Gemini model on Vertex AI, e.g. gemini-2.5-flash",
            "https://<region>-aiplatform.googleapis.com",
        ),
        ProviderInfo(
            "openai_compatible",
            "OpenAI-compatible (vLLM, Ollama, LM Studio, gateways)",
            "optional_key",
            "",
            "The model name the server knows",
            "http://localhost:11434/v1",
        ),
    )
}


def get_row(session: Session) -> AISettings | None:
    return session.get(AISettings, ROW_ID)


def is_configured(row: AISettings | None) -> bool:
    if row is None or row.provider not in PROVIDER_INFO or not row.model:
        return False
    credential = PROVIDER_INFO[row.provider].credential
    if credential == "api_key":
        return bool(row.api_key_encrypted)
    if credential == "service_account":
        return bool(row.service_account_encrypted and row.vertex_project)
    return bool(row.base_url)


def _readable(settings: Settings, token: str | None) -> bool:
    if not token:
        return True
    try:
        crypto.decrypt(settings, token)
    except crypto.SecretUnreadableError:
        return False
    return True


def public_view(row: AISettings | None, settings: Settings) -> dict[str, Any]:
    """What an admin sees: never a key, only whether one is stored and its last characters."""
    if row is None:
        return {
            "configured": False,
            "provider": None,
            "base_url": "",
            "model": "",
            "has_key": False,
            "key_hint": "",
            "has_service_account": False,
            "service_account_email": "",
            "vertex_project": "",
            "vertex_region": "",
            "monthly_token_limit": 0,  # nosec B105
            "allow_raw_rows": False,
            "secrets_readable": True,
            "updated_at": None,
            "updated_by": None,
        }
    return {
        "configured": is_configured(row),
        "provider": row.provider or None,
        "base_url": row.base_url,
        "model": row.model,
        "has_key": bool(row.api_key_encrypted),
        "key_hint": f"…{row.key_hint}"
        if row.key_hint
        else ("••••" if row.api_key_encrypted else ""),
        "has_service_account": bool(row.service_account_encrypted),
        "service_account_email": row.service_account_email,
        "vertex_project": row.vertex_project,
        "vertex_region": row.vertex_region,
        "monthly_token_limit": row.monthly_token_limit,
        "allow_raw_rows": row.allow_raw_rows,
        "secrets_readable": _readable(settings, row.api_key_encrypted)
        and _readable(settings, row.service_account_encrypted),
        "updated_at": row.updated_at,
        "updated_by": row.updated_by,
    }


def providers() -> list[dict[str, Any]]:
    return [
        {
            "kind": p.kind,
            "label": p.label,
            "credential": p.credential,
            "default_model": p.default_model,
            "model_hint": p.model_hint,
            "base_url_hint": p.base_url_hint,
        }
        for p in PROVIDER_INFO.values()
    ]


# ------------------------------------------------------------------------------- update
def _invalid(message: str, code: str = "invalid_ai_settings", field: str | None = None) -> NoReturn:
    raise ValidationFailedError(message, code=code, details={"field": field} if field else {})


def apply_changes(row: AISettings, settings: Settings, changes: dict[str, Any]) -> list[str]:
    """Validate ``changes`` and write them onto ``row`` (not saved). Returns the changed fields.

    ``api_key`` and ``service_account_json``: absent or ``None`` keeps the stored value, ``""``
    removes it. A new provider drops the credentials of the old one unless new ones are given.
    """
    changed: list[str] = []
    provider = changes.get("provider", row.provider or None)
    if provider not in PROVIDER_INFO:
        _invalid("Choose a provider", field="provider")
    info = PROVIDER_INFO[provider]
    if provider != row.provider:
        if row.provider:
            row.api_key_encrypted, row.key_hint = None, ""
            row.service_account_encrypted, row.service_account_email = None, ""
            row.base_url = ""
        row.provider = provider
        changed.append("provider")

    if "base_url" in changes and changes["base_url"] is not None:
        raw = str(changes["base_url"]).strip()
        try:
            base = check_base_url(raw) if raw else ""
        except ValueError as exc:
            _invalid(str(exc), field="base_url")
        if base != row.base_url:
            row.base_url, changed = base, [*changed, "base_url"]
    if info.credential == "optional_key" and not row.base_url:
        _invalid("An OpenAI-compatible server needs its address", field="base_url")

    if "model" in changes and changes["model"] is not None:
        model = str(changes["model"]).strip()
        if len(model) > 200:
            _invalid("The model name is too long", field="model")
        if model != row.model:
            row.model, changed = model, [*changed, "model"]
    if not row.model:
        if not info.default_model:
            _invalid("Enter the model to use", field="model")
        row.model = info.default_model
        changed.append("model")

    key = changes.get("api_key")
    if key is not None:
        key = str(key).strip()
        if len(key) > MAX_KEY_LENGTH:
            _invalid("The key is too long", field="api_key")
        if any(c.isspace() for c in key):
            _invalid("The key must not contain spaces or line breaks", field="api_key")
        if info.credential == "service_account" and key:
            _invalid("Vertex AI uses a service account file, not a key", field="api_key")
        row.api_key_encrypted = crypto.encrypt(settings, key) if key else None
        row.key_hint = crypto.hint(key) if key else ""
        changed.append("api_key")
    if info.credential == "api_key" and not row.api_key_encrypted:
        _invalid(f"{info.label} needs an API key", code="ai_key_required", field="api_key")

    account = changes.get("service_account_json")
    if account is not None:
        if info.credential != "service_account" and account:
            _invalid("Only Vertex AI uses a service account file", field="service_account_json")
        if account:
            try:
                parsed = parse_service_account(str(account))
            except ValueError as exc:
                _invalid(str(exc), field="service_account_json")
            row.service_account_encrypted = crypto.encrypt(settings, str(account))
            row.service_account_email = parsed["client_email"][:320]
            if not changes.get("vertex_project") and not row.vertex_project:
                row.vertex_project = parsed["project_id"][:200]
        else:
            row.service_account_encrypted, row.service_account_email = None, ""
        changed.append("service_account")

    for name, limit in (("vertex_project", 200), ("vertex_region", 64)):
        if changes.get(name) is not None:
            value = str(changes[name]).strip()
            if len(value) > limit or any(c in value for c in "/?#@ "):
                _invalid(f"{name.replace('_', ' ').capitalize()} is not valid", field=name)
            if value != getattr(row, name):
                setattr(row, name, value)
                changed.append(name)
    if info.credential == "service_account":
        if not row.service_account_encrypted:
            _invalid(
                "Vertex AI needs a service account file (service.json)",
                code="ai_key_required",
                field="service_account_json",
            )
        if not row.vertex_project:
            _invalid("Enter the Google Cloud project", field="vertex_project")
        if not row.vertex_region:
            row.vertex_region = "global"

    if changes.get("monthly_token_limit") is not None:
        limit_value = int(changes["monthly_token_limit"])
        if not 0 <= limit_value <= MAX_TOKEN_LIMIT:
            _invalid("The token limit must be between 0 and 2,000,000,000", field="limit")
        if limit_value != row.monthly_token_limit:
            row.monthly_token_limit, changed = limit_value, [*changed, "monthly_token_limit"]
    if changes.get("allow_raw_rows") is not None and bool(changes["allow_raw_rows"]) != bool(
        row.allow_raw_rows
    ):
        row.allow_raw_rows = bool(changes["allow_raw_rows"])
        changed.append("allow_raw_rows")
    return changed


def new_row() -> AISettings:
    return AISettings(
        id=ROW_ID,
        provider="",
        base_url="",
        model="",
        key_hint="",
        service_account_email="",
        vertex_project="",
        vertex_region="",
        monthly_token_limit=0,
        allow_raw_rows=False,
    )


def draft(row: AISettings | None, settings: Settings, changes: dict[str, Any]) -> AISettings:
    """A detached copy of the stored settings with ``changes`` applied, to test before saving."""
    copy = new_row()
    if row is not None:
        for column in AISettings.__table__.columns:
            setattr(copy, column.name, getattr(row, column.name))
    apply_changes(copy, settings, changes)
    return copy


def save(
    session: Session, settings: Settings, changes: dict[str, Any], *, actor: str
) -> AISettings:
    row = get_row(session) or new_row()
    changed = apply_changes(row, settings, changes)
    if changed:
        row.updated_at, row.updated_by = utcnow(), actor
        session.add(row)
        if {"provider", "model", "base_url"} & set(changed):
            session.execute(delete(AIInsight))
        events.emit(
            session,
            "ai.settings_changed",
            f"AI connection changed: {PROVIDER_INFO[row.provider].label}, {row.model}",
            # Names of what changed, never values: the payload is shown in the activity log.
            payload={"provider": row.provider, "model": row.model, "changed": sorted(changed)},
            actor=actor,
        )
    session.commit()
    return row


def disconnect(session: Session, *, actor: str) -> None:
    row = get_row(session)
    if row is None:
        return
    session.delete(row)
    session.execute(delete(AIInsight))
    events.emit(session, "ai.disconnected", "AI connection removed", actor=actor)
    session.commit()


# ----------------------------------------------------------------------------- provider
def not_configured() -> ConflictError:
    return ConflictError(
        "No AI service is connected. An admin can connect one under Settings, AI.",
        code="ai_not_configured",
    )


def build_provider(
    row: AISettings | None,
    settings: Settings,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Provider:
    """The provider for the stored settings. Raises ``409 ai_not_configured`` or
    ``409 ai_secret_unreadable``."""
    if row is None or not is_configured(row):
        raise not_configured()
    try:
        key = crypto.decrypt(settings, row.api_key_encrypted) if row.api_key_encrypted else ""
        account = (
            crypto.decrypt(settings, row.service_account_encrypted)
            if row.service_account_encrypted
            else ""
        )
    except crypto.SecretUnreadableError as exc:
        raise ConflictError(str(exc), code="ai_secret_unreadable") from exc
    timeout = settings.ai_timeout_seconds
    common: dict[str, Any] = {"model": row.model, "timeout": timeout, "transport": transport}
    if row.provider == "vertex":
        return VertexProvider(
            service_account=parse_service_account(account),
            project=row.vertex_project,
            region=row.vertex_region,
            base_url=row.base_url,
            **common,
        )
    classes: dict[str, Any] = {
        "anthropic": AnthropicProvider,
        "openai": OpenAIProvider,
        "gemini": GeminiProvider,
        "openai_compatible": OpenAICompatibleProvider,
    }
    provider: Provider = classes[row.provider](base_url=row.base_url, api_key=key, **common)
    return provider


def test_connection(provider: Provider) -> dict[str, Any]:
    """One tiny request. Returns what the page shows; never raises for the provider's errors."""
    started = time.perf_counter()
    try:
        completion = provider.complete(
            "You check a connection. Answer with the single word OK.",
            [Message("user", "Are you there?")],
            max_tokens=1024,
        )
    except ProviderError as exc:
        logger.info("AI connection test failed: %s (%s)", exc.code, provider.label)
        return {
            "ok": False,
            "code": exc.code,
            "message": exc.message,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "completion": None,
        }
    return {
        "ok": True,
        "code": None,
        "message": f"{provider.label} answered with {provider.model}.",
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "completion": completion,
    }
