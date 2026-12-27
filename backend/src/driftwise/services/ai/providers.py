"""One way to talk to every supported AI service, over plain HTTP (httpx, no vendor SDKs).

A :class:`Provider` takes a system prompt, a list of :class:`Message` and optional
:class:`ToolSpec` and returns a :class:`Completion`, either at once (:meth:`Provider.complete`) or
as a stream of :class:`TextDelta` ending in :class:`Done` (:meth:`Provider.stream`).

Adapters:

* :class:`AnthropicProvider`: Claude, Messages API with an API key.
* :class:`OpenAIProvider`: OpenAI Chat Completions with an API key.
* :class:`OpenAICompatibleProvider`: the same protocol at any address (vLLM, Ollama, LM Studio,
  gateways), key optional.
* :class:`GeminiProvider`: Google AI ``generateContent`` with an API key.
* :class:`VertexProvider`: the same on Vertex AI, authorised with a service account's signed JWT.

Secrets never appear in an error message: every text from a provider is passed through
:meth:`Provider.redact` first. Redirects are not followed, so a key is only ever sent to the
configured host.
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives import serialization

MAX_ERROR_TEXT = 300


# --------------------------------------------------------------------------- data types
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """One turn. ``raw`` keeps a provider's own assistant payload so it can be sent back as is
    within the same answer (Claude's thinking blocks and Gemini's thought signatures need that)."""

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    #: For ``role="tool"``: the call this result answers and the tool's name.
    tool_call_id: str = ""
    name: str = ""
    raw: Any = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    #: JSON Schema of the arguments (an object).
    parameters: dict[str, Any]


@dataclass
class Completion:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    #: ``end``, ``tool_use``, ``max_tokens``, ``refusal`` or the provider's own word.
    stop_reason: str = "end"
    raw: Any = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def as_message(self) -> Message:
        return Message("assistant", self.text, list(self.tool_calls), raw=self.raw)


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Done:
    completion: Completion


StreamEvent = TextDelta | Done


class ProviderError(Exception):
    """The AI service could not answer. ``code`` is one of ``ai_auth_failed``,
    ``ai_rate_limited``, ``ai_bad_request``, ``ai_unavailable`` and ``ai_bad_response``."""

    def __init__(self, code: str, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# ------------------------------------------------------------------------------ helpers
def _sse(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """``(event, data)`` pairs of a Server-Sent Events stream."""
    event, data = "", list[str]()
    for line in lines:
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield event, "\n".join(data)


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderError("ai_bad_response", "The AI service sent something unreadable") from exc


def _arguments(text: str | None) -> dict[str, Any]:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def check_base_url(url: str) -> str:
    """An ``http(s)`` address without credentials, query or fragment, trailing slash removed."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("The address must start with http:// or https:// and name a host")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("The address must not contain a user name, password, query or fragment")
    return url.strip().rstrip("/")


# ------------------------------------------------------------------------------ the base
class Provider(ABC):
    """Common HTTP handling: timeouts, no redirects, error mapping and redaction."""

    kind: str = ""
    label: str = ""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = check_base_url(base_url or self.default_base_url())
        self.api_key = api_key
        self.timeout = timeout
        self.transport = transport

    # -- to implement -------------------------------------------------------------
    @classmethod
    def default_base_url(cls) -> str:
        return ""

    @abstractmethod
    def _request(
        self,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_tokens: int,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        """``(url, body, headers)`` of one call."""

    @abstractmethod
    def _parse(self, data: dict[str, Any]) -> Completion: ...

    @abstractmethod
    def _parse_stream(self, events: Iterator[tuple[str, str]]) -> Iterator[StreamEvent]: ...

    # -- public ---------------------------------------------------------------------
    def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        max_tokens: int = 4096,
    ) -> Completion:
        url, body, headers = self._request(system, messages, tools, max_tokens, stream=False)
        with self._client() as client:
            response = self._send(client, url, body, headers)
            data = _json(response.text)
        if not isinstance(data, dict):
            raise ProviderError("ai_bad_response", "The AI service sent an unexpected answer")
        return self._parse(data)

    def stream(
        self,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        max_tokens: int = 4096,
    ) -> Iterator[StreamEvent]:
        url, body, headers = self._request(system, messages, tools, max_tokens, stream=True)
        with self._client() as client:
            try:
                with client.stream(
                    "POST", url, json=body, headers=self._headers(headers)
                ) as response:
                    if not response.is_success:
                        response.read()
                        raise self._http_error(response)
                    yield from self._parse_stream(_sse(response.iter_lines()))
            except httpx.HTTPError as exc:
                raise self._network_error(exc) from exc

    def redact(self, text: str) -> str:
        for secret in self._secrets():
            if secret:
                text = text.replace(secret, "***")
        return text

    # -- internals ------------------------------------------------------------------
    def _secrets(self) -> list[str]:
        return [self.api_key] if len(self.api_key) >= 4 else []

    def _client(self) -> httpx.Client:
        return httpx.Client(
            timeout=httpx.Timeout(self.timeout, connect=min(self.timeout, 10.0)),
            transport=self.transport,
            follow_redirects=False,
            trust_env=True,
        )

    def _headers(self, extra: dict[str, str]) -> dict[str, str]:
        return {"Content-Type": "application/json", "Accept": "application/json", **extra}

    def _send(
        self, client: httpx.Client, url: str, body: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        try:
            response = client.post(url, json=body, headers=self._headers(headers))
        except httpx.HTTPError as exc:
            raise self._network_error(exc) from exc
        if not response.is_success:
            raise self._http_error(response)
        return response

    def _network_error(self, exc: httpx.HTTPError) -> ProviderError:
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError("ai_unavailable", f"{self.label} did not answer in time")
        return ProviderError(
            "ai_unavailable", self.redact(f"Could not reach {self.label}: {type(exc).__name__}")
        )

    def _http_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        detail = ""
        try:
            data = response.json()
            error = data.get("error") if isinstance(data, dict) else None
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif isinstance(error, str):
                detail = error
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                detail = str((data[0].get("error") or {}).get("message") or "")
        except (ValueError, AttributeError):
            detail = ""
        detail = self.redact(detail)[:MAX_ERROR_TEXT]
        if status in (401, 403):
            code, text = "ai_auth_failed", f"{self.label} refused the credentials"
        elif status == 429:
            code, text = "ai_rate_limited", f"{self.label} is rate limiting or out of quota"
        elif 300 <= status < 400:
            code, text = (
                "ai_bad_request",
                f"{self.label} answered with a redirect; check the address",
            )
        elif status < 500:
            code, text = "ai_bad_request", f"{self.label} refused the request (HTTP {status})"
        else:
            code, text = "ai_unavailable", f"{self.label} had an error (HTTP {status})"
        return ProviderError(code, f"{text}: {detail}" if detail else text, status=status)


# ---------------------------------------------------------------------------- Anthropic
class AnthropicProvider(Provider):
    """Claude through the Messages API (``POST /v1/messages``)."""

    kind = "anthropic"
    label = "Claude"
    VERSION = "2026-10-21"

    @classmethod
    def default_base_url(cls) -> str:
        return "https://api.anthropic.com"

    def _request(
        self,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_tokens: int,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": self._messages(messages),
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        if stream:
            body["stream"] = True
        headers = {"x-api-key": self.api_key, "anthropic-version": self.VERSION}
        return f"{self.base_url}/v1/messages", body, headers

    @staticmethod
    def _messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if isinstance(m.raw, list):
                    blocks = m.raw  # unchanged, thinking blocks and their signatures included
                else:
                    blocks = [{"type": "text", "text": m.content}] if m.content else []
                    blocks += [
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                        for c in m.tool_calls
                    ]
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            else:
                result = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                }
                last = out[-1] if out else None
                if (
                    last
                    and last["role"] == "user"
                    and isinstance(last["content"], list)
                    and all(b.get("type") == "tool_result" for b in last["content"])
                ):
                    last["content"].append(result)  # all results of one turn in one message
                else:
                    out.append({"role": "user", "content": [result]})
        return out

    @staticmethod
    def _usage_in(usage: dict[str, Any]) -> int:
        return sum(
            int(usage.get(k) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )

    def _finish(
        self, blocks: list[dict[str, Any]], stop: str | None, tokens_in: int, tokens_out: int
    ) -> Completion:
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        calls = [
            ToolCall(str(b.get("id")), str(b.get("name")), dict(b.get("input") or {}))
            for b in blocks
            if b.get("type") == "tool_use"
        ]
        reason = {"end_turn": "end", "tool_use": "tool_use", "stop_sequence": "end"}.get(
            stop or "", stop or "end"
        )
        if reason in ("refusal", "max_tokens"):
            calls = []  # a cut-off or declined turn's tool calls must not run
        return Completion(text, calls, tokens_in, tokens_out, reason, raw=blocks)

    def _parse(self, data: dict[str, Any]) -> Completion:
        usage = data.get("usage") or {}
        blocks = [b for b in data.get("content") or [] if isinstance(b, dict)]
        return self._finish(
            blocks,
            data.get("stop_reason"),
            self._usage_in(usage),
            int(usage.get("output_tokens") or 0),
        )

    def _parse_stream(self, events: Iterator[tuple[str, str]]) -> Iterator[StreamEvent]:
        blocks: dict[int, dict[str, Any]] = {}
        partial: dict[int, list[str]] = {}
        stop: str | None = None
        tokens_in = tokens_out = 0
        for event, data in events:
            payload = _json(data)
            kind = payload.get("type") or event
            if kind == "message_start":
                usage = (payload.get("message") or {}).get("usage") or {}
                tokens_in = self._usage_in(usage)
                tokens_out = int(usage.get("output_tokens") or 0)
            elif kind == "content_block_start":
                index = int(payload.get("index", len(blocks)))
                block = dict(payload.get("content_block") or {})
                if block.get("type") == "tool_use":
                    partial[index] = []
                blocks[index] = block
            elif kind == "content_block_delta":
                index = int(payload.get("index", 0))
                delta = payload.get("delta") or {}
                block = blocks.setdefault(index, {"type": "text", "text": ""})
                if delta.get("type") == "text_delta":
                    text = str(delta.get("text") or "")
                    block["text"] = block.get("text", "") + text
                    if text:
                        yield TextDelta(text)
                elif delta.get("type") == "input_json_delta":
                    partial.setdefault(index, []).append(str(delta.get("partial_json") or ""))
                elif delta.get("type") == "thinking_delta":
                    block["thinking"] = block.get("thinking", "") + str(delta.get("thinking") or "")
                elif delta.get("type") == "signature_delta":
                    block["signature"] = str(delta.get("signature") or "")
            elif kind == "content_block_stop":
                index = int(payload.get("index", 0))
                if index in partial:
                    blocks[index]["input"] = _arguments("".join(partial.pop(index)))
            elif kind == "message_delta":
                stop = (payload.get("delta") or {}).get("stop_reason") or stop
                usage = payload.get("usage") or {}
                if "output_tokens" in usage:
                    tokens_out = int(usage["output_tokens"] or 0)
                if self._usage_in(usage):
                    tokens_in = self._usage_in(usage)
            elif kind == "error":
                error = payload.get("error") or {}
                code = "ai_rate_limited" if error.get("type") == "overloaded_error" else ""
                raise ProviderError(
                    code or "ai_unavailable",
                    self.redact(f"Claude stopped: {error.get('message') or 'unknown error'}")[
                        :MAX_ERROR_TEXT
                    ],
                )
            elif kind == "message_stop":
                break
        for index, parts in partial.items():
            blocks[index]["input"] = _arguments("".join(parts))
        ordered = [blocks[i] for i in sorted(blocks)]
        yield Done(self._finish(ordered, stop, tokens_in, tokens_out))


# ------------------------------------------------------------------------------- OpenAI
class OpenAIProvider(Provider):
    """OpenAI Chat Completions (``POST {base}/chat/completions``)."""

    kind = "openai"
    label = "OpenAI"
    #: OpenAI's newer models take ``max_completion_tokens``; compatible servers ``max_tokens``.
    token_field = "max_completion_tokens"  # noqa: S105 - a field name

    @classmethod
    def default_base_url(cls) -> str:
        return "https://api.openai.com/v1"

    def _request(
        self,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_tokens: int,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        chat: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        for m in messages:
            if m.role == "user":
                chat.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                turn: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    turn["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ]
                chat.append(turn)
            else:
                chat.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        body: dict[str, Any] = {"model": self.model, "messages": chat, self.token_field: max_tokens}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return f"{self.base_url}/chat/completions", body, headers

    @staticmethod
    def _reason(value: str | None) -> str:
        return {"stop": "end", "tool_calls": "tool_use", "length": "max_tokens"}.get(
            value or "", value or "end"
        )

    def _parse(self, data: dict[str, Any]) -> Completion:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("ai_bad_response", f"{self.label} sent no answer")
        message = choices[0].get("message") or {}
        calls = [
            ToolCall(
                str(c.get("id") or f"call_{i}"),
                str((c.get("function") or {}).get("name")),
                _arguments((c.get("function") or {}).get("arguments")),
            )
            for i, c in enumerate(message.get("tool_calls") or [])
        ]
        usage = data.get("usage") or {}
        reason = self._reason(choices[0].get("finish_reason"))
        if message.get("refusal"):
            reason = "refusal"
        return Completion(
            str(message.get("content") or message.get("refusal") or ""),
            calls if reason != "max_tokens" else [],
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            reason,
        )

    def _parse_stream(self, events: Iterator[tuple[str, str]]) -> Iterator[StreamEvent]:
        text: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        reason: str | None = None
        tokens_in = tokens_out = 0
        for _, data in events:
            if data.strip() == "[DONE]":
                break
            chunk = _json(data)
            if isinstance(chunk.get("error"), dict):
                raise ProviderError(
                    "ai_unavailable",
                    self.redact(f"{self.label} stopped: {chunk['error'].get('message')}")[
                        :MAX_ERROR_TEXT
                    ],
                )
            usage = chunk.get("usage") or {}
            if usage:
                tokens_in = int(usage.get("prompt_tokens") or tokens_in)
                tokens_out = int(usage.get("completion_tokens") or tokens_out)
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    text.append(str(delta["content"]))
                    yield TextDelta(str(delta["content"]))
                for part in delta.get("tool_calls") or []:
                    slot = calls.setdefault(
                        int(part.get("index", len(calls))), {"id": "", "name": "", "args": []}
                    )
                    slot["id"] = part.get("id") or slot["id"]
                    function = part.get("function") or {}
                    slot["name"] = function.get("name") or slot["name"]
                    slot["args"].append(function.get("arguments") or "")
                if choice.get("finish_reason"):
                    reason = choice["finish_reason"]
        tool_calls = [
            ToolCall(s["id"] or f"call_{i}", s["name"], _arguments("".join(s["args"])))
            for i, s in sorted(calls.items())
        ]
        stop = self._reason(reason)
        yield Done(
            Completion(
                "".join(text),
                tool_calls if stop != "max_tokens" else [],
                tokens_in,
                tokens_out,
                stop,
            )
        )


class OpenAICompatibleProvider(OpenAIProvider):
    """Any server that speaks OpenAI's Chat Completions: vLLM, Ollama, LM Studio, gateways."""

    kind = "openai_compatible"
    label = "The AI server"
    token_field = "max_tokens"  # noqa: S105 - a field name

    @classmethod
    def default_base_url(cls) -> str:
        raise ValueError("An OpenAI-compatible server needs its address")


# ------------------------------------------------------------------------------- Gemini
_GEMINI_SCHEMA_KEYS = {
    "type",
    "description",
    "properties",
    "required",
    "enum",
    "items",
    "minimum",
    "maximum",
}


def gemini_schema(schema: Any) -> Any:
    """Keep the part of JSON Schema that Gemini's function declarations understand."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _GEMINI_SCHEMA_KEYS:
            continue
        if key == "properties":
            out[key] = {name: gemini_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = gemini_schema(value)
        else:
            out[key] = value
    return out


class GeminiProvider(Provider):
    """Google AI (``models/{model}:generateContent``) with an API key."""

    kind = "gemini"
    label = "Gemini"

    @classmethod
    def default_base_url(cls) -> str:
        return "https://generativelanguage.googleapis.com"

    def _endpoint(self, stream: bool) -> str:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{self.base_url}/v1beta/models/{quote(self.model, safe='')}:{action}"

    def _auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key}

    def _request(
        self,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_tokens: int,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.content}]})
            elif m.role == "assistant":
                if isinstance(m.raw, list):
                    parts = m.raw  # unchanged, thought signatures included
                else:
                    parts = [{"text": m.content}] if m.content else []
                    parts += [
                        {"functionCall": {"name": c.name, "args": c.arguments}}
                        for c in m.tool_calls
                    ]
                if parts:
                    contents.append({"role": "model", "parts": parts})
            else:
                part = {"functionResponse": {"name": m.name, "response": {"content": m.content}}}
                last = contents[-1] if contents else None
                if (
                    last
                    and last["role"] == "user"
                    and all("functionResponse" in p for p in last["parts"])
                ):
                    last["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": gemini_schema(t.parameters),
                        }
                        for t in tools
                    ]
                }
            ]
        return self._endpoint(stream), body, self._auth_headers()

    @staticmethod
    def _reason(value: str | None, blocked: bool) -> str:
        if blocked:
            return "refusal"
        return {
            "STOP": "end",
            "MAX_TOKENS": "max_tokens",
            "SAFETY": "refusal",
            "PROHIBITED_CONTENT": "refusal",
            "BLOCKLIST": "refusal",
        }.get(value or "", (value or "end").lower())

    @staticmethod
    def _usage(data: dict[str, Any]) -> tuple[int, int]:
        usage = data.get("usageMetadata") or {}
        out = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        return int(usage.get("promptTokenCount") or 0), out

    @staticmethod
    def _calls(parts: list[dict[str, Any]], start: int = 0) -> list[ToolCall]:
        return [
            ToolCall(
                str(p["functionCall"].get("id") or f"call_{start + i}"),
                str(p["functionCall"].get("name")),
                dict(p["functionCall"].get("args") or {}),
            )
            for i, p in enumerate(q for q in parts if "functionCall" in q)
        ]

    def _parse(self, data: dict[str, Any]) -> Completion:
        candidates = data.get("candidates") or []
        blocked = bool((data.get("promptFeedback") or {}).get("blockReason"))
        tokens_in, tokens_out = self._usage(data)
        if not candidates:
            if blocked:
                return Completion("", [], tokens_in, tokens_out, "refusal", raw=[])
            raise ProviderError("ai_bad_response", f"{self.label} sent no answer")
        parts = [p for p in (candidates[0].get("content") or {}).get("parts") or [] if p]
        text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
        calls = self._calls(parts)
        reason = self._reason(candidates[0].get("finishReason"), blocked)
        if calls and reason == "end":
            reason = "tool_use"
        return Completion(
            text, calls if reason == "tool_use" else [], tokens_in, tokens_out, reason, raw=parts
        )

    def _parse_stream(self, events: Iterator[tuple[str, str]]) -> Iterator[StreamEvent]:
        parts: list[dict[str, Any]] = []
        finish: str | None = None
        blocked = False
        tokens_in = tokens_out = 0
        for _, data in events:
            chunk = _json(data)
            if isinstance(chunk, dict) and isinstance(chunk.get("error"), dict):
                raise ProviderError(
                    "ai_unavailable",
                    self.redact(f"{self.label} stopped: {chunk['error'].get('message')}")[
                        :MAX_ERROR_TEXT
                    ],
                )
            blocked = blocked or bool((chunk.get("promptFeedback") or {}).get("blockReason"))
            if chunk.get("usageMetadata"):
                tokens_in, tokens_out = self._usage(chunk)
            for candidate in chunk.get("candidates") or []:
                for part in (candidate.get("content") or {}).get("parts") or []:
                    if not part:
                        continue
                    parts.append(part)
                    if part.get("text") and not part.get("thought"):
                        yield TextDelta(str(part["text"]))
                finish = candidate.get("finishReason") or finish
        text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
        calls = self._calls(parts)
        reason = self._reason(finish, blocked)
        if calls and reason == "end":
            reason = "tool_use"
        yield Done(
            Completion(
                text,
                calls if reason == "tool_use" else [],
                tokens_in,
                tokens_out,
                reason,
                raw=parts,
            )
        )


# ---------------------------------------------------------------------------- Vertex AI
GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"  # noqa: S105 - an address, not a secret
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
MAX_SERVICE_ACCOUNT_BYTES = 20_000


def parse_service_account(text: str) -> dict[str, str]:
    """Check a ``service.json`` and keep what signing needs. Raises ``ValueError``."""
    if len(text.encode("utf-8")) > MAX_SERVICE_ACCOUNT_BYTES:
        raise ValueError("This file is too large for a service account key")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("This is not a JSON file") from exc
    if not isinstance(data, dict) or data.get("type") != "service_account":
        raise ValueError('This is not a service account key (its "type" must be service_account)')
    for key in ("client_email", "private_key"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise ValueError(f'The key file has no "{key}"')
    try:
        serialization.load_pem_private_key(data["private_key"].encode("utf-8"), password=None)
    except (ValueError, TypeError) as exc:
        raise ValueError("The private key in the file cannot be read") from exc
    token_uri = str(data.get("token_uri") or GOOGLE_TOKEN_URI)
    if urlsplit(token_uri).scheme != "https":
        raise ValueError("The token address in the file must use https")
    return {
        "client_email": data["client_email"],
        "private_key": data["private_key"],
        "private_key_id": str(data.get("private_key_id") or ""),
        "token_uri": token_uri,
        "project_id": str(data.get("project_id") or ""),
    }


class _TokenCache:
    """Access tokens per service account, reused until a minute before they expire."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: dict[tuple[str, str], tuple[str, float]] = {}

    def get(self, key: tuple[str, str]) -> str | None:
        with self._lock:
            found = self._tokens.get(key)
        return found[0] if found and found[1] - 60 > time.time() else None

    def put(self, key: tuple[str, str], token: str, expires_in: float) -> None:
        with self._lock:
            self._tokens[key] = (token, time.time() + expires_in)

    def clear(self) -> None:
        with self._lock:
            self._tokens.clear()


TOKENS = _TokenCache()


class VertexProvider(GeminiProvider):
    """Gemini on Vertex AI. A JWT signed with the service account's key buys an access token."""

    kind = "vertex"
    label = "Vertex AI"

    def __init__(
        self,
        *,
        model: str,
        service_account: dict[str, str],
        project: str,
        region: str,
        base_url: str = "",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.service_account = service_account
        self.project = project
        self.region = region or "global"
        host = (
            "https://aiplatform.googleapis.com"
            if self.region == "global"
            else f"https://{self.region}-aiplatform.googleapis.com"
        )
        super().__init__(
            model=model, base_url=base_url or host, timeout=timeout, transport=transport
        )

    def _secrets(self) -> list[str]:
        token = TOKENS.get(self._cache_key())
        return [self.service_account.get("private_key", ""), *([token] if token else [])]

    def _endpoint(self, stream: bool) -> str:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        path = (
            f"/v1/projects/{quote(self.project, safe='')}/locations/{quote(self.region, safe='')}"
            f"/publishers/google/models/{quote(self.model, safe='')}:{action}"
        )
        return self.base_url + path

    def _cache_key(self) -> tuple[str, str]:
        sa = self.service_account
        return sa["client_email"], sa.get("private_key_id", "")

    def assertion(self, now: float | None = None) -> str:
        """The signed JWT that is exchanged for an access token (RFC 7523)."""
        issued = int(now if now is not None else time.time())
        sa = self.service_account
        headers = {"kid": sa["private_key_id"]} if sa.get("private_key_id") else None
        return jwt.encode(
            {
                "iss": sa["client_email"],
                "sub": sa["client_email"],
                "aud": sa["token_uri"],
                "scope": CLOUD_PLATFORM_SCOPE,
                "iat": issued,
                "exp": issued + 3600,
            },
            sa["private_key"],
            algorithm="RS256",
            headers=headers,
        )

    def access_token(self) -> str:
        cached = TOKENS.get(self._cache_key())
        if cached:
            return cached
        with self._client() as client:
            try:
                response = client.post(
                    self.service_account["token_uri"],
                    data={
                        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                        "assertion": self.assertion(),
                    },
                    headers={"Accept": "application/json"},
                )
            except httpx.HTTPError as exc:
                raise self._network_error(exc) from exc
        if not response.is_success:
            detail = ""
            try:
                detail = str(response.json().get("error_description") or "")
            except (ValueError, AttributeError):
                detail = ""
            text = "Google refused the service account"
            raise ProviderError(
                "ai_auth_failed",
                f"{text}: {self.redact(detail)[:MAX_ERROR_TEXT]}" if detail else text,
                status=response.status_code,
            )
        data = _json(response.text)
        token = str(data.get("access_token") or "") if isinstance(data, dict) else ""
        if not token:
            raise ProviderError("ai_bad_response", "Google sent no access token")
        TOKENS.put(self._cache_key(), token, float(data.get("expires_in") or 3600))
        return token

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.access_token()}"}


PROVIDERS: dict[str, type[Provider]] = {
    p.kind: p
    for p in (
        AnthropicProvider,
        OpenAIProvider,
        GeminiProvider,
        VertexProvider,
        OpenAICompatibleProvider,
    )
}
