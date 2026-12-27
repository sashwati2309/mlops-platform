"""Each AI adapter maps requests and answers correctly. httpx.MockTransport, no network."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from driftwise.services.ai.providers import (
    TOKENS,
    AnthropicProvider,
    Completion,
    Done,
    GeminiProvider,
    Message,
    OpenAICompatibleProvider,
    OpenAIProvider,
    ProviderError,
    TextDelta,
    ToolCall,
    ToolSpec,
    VertexProvider,
    check_base_url,
    gemini_schema,
    parse_service_account,
)

KEY = "sk-test-secret-key-1234567890"
TOOL = ToolSpec(
    "get_model",
    "One model.",
    {
        "type": "object",
        "properties": {"model": {"type": "string", "description": "Name"}},
        "required": ["model"],
        "additionalProperties": False,
    },
)


class Recorder:
    """A MockTransport handler that records requests and replies with a fixed answer."""

    def __init__(self, reply: Callable[[httpx.Request], httpx.Response]) -> None:
        self.reply = reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def sse(*events: tuple[str | None, Any]) -> bytes:
    out = []
    for name, data in events:
        text = data if isinstance(data, str) else json.dumps(data)
        out.append((f"event: {name}\n" if name else "") + f"data: {text}\n\n")
    return "".join(out).encode()


def json_reply(data: Any, status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: httpx.Response(status, json=data)


def stream_reply(body: bytes) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: httpx.Response(
        200, content=body, headers={"content-type": "text/event-stream"}
    )


def collect(events: Any) -> tuple[str, Completion]:
    text, done = [], None
    for e in events:
        if isinstance(e, TextDelta):
            text.append(e.text)
        else:
            assert isinstance(e, Done)
            done = e.completion
    assert done is not None
    return "".join(text), done


HISTORY = [
    Message("user", "How is churn?"),
    Message("assistant", "", [ToolCall("call_1", "get_model", {"model": "churn"})]),
    Message("tool", '<data source="get_model">{}</data>', tool_call_id="call_1", name="get_model"),
]


# ------------------------------------------------------------------------- Anthropic
def test_anthropic_request_and_answer() -> None:
    rec = Recorder(
        json_reply(
            {
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig"},
                    {"type": "text", "text": "Churn is fine."},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7},
            }
        )
    )
    provider = AnthropicProvider(model="claude-opus-5-6", api_key=KEY, transport=rec.transport())
    result = provider.complete("Be brief.", HISTORY, [TOOL], max_tokens=100)

    request = rec.requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"] == AnthropicProvider.VERSION
    body = rec.body
    assert body["system"] == "Be brief."
    assert body["max_tokens"] == 100
    assert "temperature" not in body
    assert body["tools"] == [
        {"name": "get_model", "description": "One model.", "input_schema": TOOL.parameters}
    ]
    assert body["messages"] == [
        {"role": "user", "content": "How is churn?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "get_model",
                    "input": {"model": "churn"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": '<data source="get_model">{}</data>',
                }
            ],
        },
    ]
    assert (result.text, result.stop_reason) == ("Churn is fine.", "end")
    assert (result.input_tokens, result.output_tokens) == (15, 7)
    # Thinking blocks are kept to be sent back unchanged within the same answer.
    assert result.raw[0] == {"type": "thinking", "thinking": "", "signature": "sig"}


def test_anthropic_sends_its_own_blocks_back_unchanged() -> None:
    rec = Recorder(json_reply({"content": [], "stop_reason": "end_turn", "usage": {}}))
    raw = [
        {"type": "thinking", "thinking": "", "signature": "abc"},
        {"type": "tool_use", "id": "t1", "name": "get_model", "input": {"model": "a"}},
    ]
    turn = Message("assistant", "", [ToolCall("t1", "get_model", {"model": "a"})], raw=raw)
    tool_results = [
        Message("tool", "r1", tool_call_id="t1", name="get_model"),
        Message("tool", "r2", tool_call_id="t2", name="get_model"),
    ]
    AnthropicProvider(model="m", api_key=KEY, transport=rec.transport()).complete(
        "", [Message("user", "q"), turn, *tool_results]
    )
    messages = rec.body["messages"]
    assert messages[1]["content"] == raw
    # All results of one turn go back in one user message.
    assert [b["tool_use_id"] for b in messages[2]["content"]] == ["t1", "t2"]
    assert "system" not in rec.body


def test_anthropic_tool_call_answer() -> None:
    rec = Recorder(
        json_reply(
            {
                "content": [
                    {"type": "text", "text": "Let me look."},
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "get_model",
                        "input": {"model": "x"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 3, "output_tokens": 4},
            }
        )
    )
    result = AnthropicProvider(model="m", api_key=KEY, transport=rec.transport()).complete(
        "", [Message("user", "q")], [TOOL]
    )
    assert result.stop_reason == "tool_use"
    assert result.tool_calls == [ToolCall("tu_1", "get_model", {"model": "x"})]
    assert result.as_message().raw == result.raw


def test_anthropic_refusal_runs_no_tools() -> None:
    rec = Recorder(
        json_reply(
            {
                "content": [{"type": "tool_use", "id": "a", "name": "get_model", "input": {}}],
                "stop_reason": "refusal",
                "usage": {},
            }
        )
    )
    result = AnthropicProvider(model="m", api_key=KEY, transport=rec.transport()).complete(
        "", [Message("user", "q")]
    )
    assert (result.stop_reason, result.tool_calls) == ("refusal", [])


def test_anthropic_stream() -> None:
    body = sse(
        ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 12}}}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "S"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        ("ping", {"type": "ping"}),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Hel"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "lo"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "tool_use", "id": "tu", "name": "get_model", "input": {}},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": '{"mod'},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": 'el": "a"}'},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 2}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 30},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    rec = Recorder(stream_reply(body))
    provider = AnthropicProvider(model="m", api_key=KEY, transport=rec.transport())
    text, done = collect(provider.stream("sys", [Message("user", "q")], [TOOL]))
    assert rec.body["stream"] is True
    assert text == "Hello"
    assert done.tool_calls == [ToolCall("tu", "get_model", {"model": "a"})]
    assert (done.input_tokens, done.output_tokens, done.stop_reason) == (12, 30, "tool_use")
    assert done.raw[0] == {"type": "thinking", "thinking": "", "signature": "S"}
    assert done.raw[2]["input"] == {"model": "a"}


def test_anthropic_stream_error_event() -> None:
    body = sse(
        ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    )
    provider = AnthropicProvider(
        model="m", api_key=KEY, transport=Recorder(stream_reply(body)).transport()
    )
    with pytest.raises(ProviderError) as caught:
        collect(provider.stream("", [Message("user", "q")]))
    assert caught.value.code == "ai_rate_limited"


# --------------------------------------------------------------------------- OpenAI
def test_openai_request_and_answer() -> None:
    rec = Recorder(
        json_reply(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c9",
                                    "type": "function",
                                    "function": {"name": "get_model", "arguments": '{"model":"b"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            }
        )
    )
    provider = OpenAIProvider(model="gpt-x", api_key=KEY, transport=rec.transport())
    result = provider.complete("sys", HISTORY, [TOOL], max_tokens=50)
    request = rec.requests[0]
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = rec.body
    assert body["max_completion_tokens"] == 50
    assert "max_tokens" not in body
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_model", "arguments": '{"model": "churn"}'},
            }
        ],
    }
    assert body["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '<data source="get_model">{}</data>',
    }
    assert body["tools"][0] == {
        "type": "function",
        "function": {
            "name": "get_model",
            "description": "One model.",
            "parameters": TOOL.parameters,
        },
    }
    assert result.tool_calls == [ToolCall("c9", "get_model", {"model": "b"})]
    assert (result.stop_reason, result.input_tokens, result.output_tokens) == ("tool_use", 20, 5)


def test_openai_stream_with_tool_call_pieces() -> None:
    body = sse(
        (None, {"choices": [{"delta": {"role": "assistant", "content": "Hi "}}]}),
        (None, {"choices": [{"delta": {"content": "there"}}]}),
        (
            None,
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "function": {"name": "get_model", "arguments": '{"mo'},
                                }
                            ]
                        }
                    }
                ]
            },
        ),
        (
            None,
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": 'del":"z"}'}}]
                        }
                    }
                ]
            },
        ),
        (None, {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        (None, {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}),
        (None, "[DONE]"),
    )
    rec = Recorder(stream_reply(body))
    text, done = collect(
        OpenAIProvider(model="m", api_key=KEY, transport=rec.transport()).stream(
            "", [Message("user", "q")], [TOOL]
        )
    )
    assert rec.body["stream"] is True
    assert rec.body["stream_options"] == {"include_usage": True}
    assert text == "Hi there"
    assert done.tool_calls == [ToolCall("c1", "get_model", {"model": "z"})]
    assert (done.stop_reason, done.input_tokens, done.output_tokens) == ("tool_use", 9, 4)


def test_openai_compatible_needs_an_address_and_no_key() -> None:
    with pytest.raises(ValueError, match="address"):
        OpenAICompatibleProvider(model="llama")
    rec = Recorder(
        json_reply({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
    )
    provider = OpenAICompatibleProvider(
        model="llama3", base_url="http://ollama:11434/v1/", transport=rec.transport()
    )
    assert provider.complete("", [Message("user", "q")], max_tokens=10).text == "ok"
    request = rec.requests[0]
    assert str(request.url) == "http://ollama:11434/v1/chat/completions"
    assert "authorization" not in request.headers
    assert rec.body["max_tokens"] == 10
    assert "max_completion_tokens" not in rec.body


# --------------------------------------------------------------------------- Gemini
def test_gemini_request_and_answer() -> None:
    rec = Recorder(
        json_reply(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "thinking", "thought": True},
                                {"text": "All good."},
                                {
                                    "functionCall": {"name": "get_model", "args": {"model": "c"}},
                                    "thoughtSignature": "T",
                                },
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 8,
                    "candidatesTokenCount": 3,
                    "thoughtsTokenCount": 2,
                },
            }
        )
    )
    provider = GeminiProvider(model="gemini-2.5-flash", api_key=KEY, transport=rec.transport())
    result = provider.complete("sys", HISTORY, [TOOL], max_tokens=64)
    request = rec.requests[0]
    assert str(request.url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert request.headers["x-goog-api-key"] == KEY
    assert "key=" not in str(request.url)
    body = rec.body
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["generationConfig"] == {"maxOutputTokens": 64}
    assert body["contents"][1] == {
        "role": "model",
        "parts": [{"functionCall": {"name": "get_model", "args": {"model": "churn"}}}],
    }
    assert body["contents"][2] == {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "name": "get_model",
                    "response": {"content": '<data source="get_model">{}</data>'},
                }
            }
        ],
    }
    declaration = body["tools"][0]["functionDeclarations"][0]
    assert "additionalProperties" not in declaration["parameters"]
    assert result.text == "All good."
    assert result.tool_calls == [ToolCall("call_0", "get_model", {"model": "c"})]
    assert (result.stop_reason, result.input_tokens, result.output_tokens) == ("tool_use", 8, 5)
    assert result.raw[2]["thoughtSignature"] == "T"


def test_gemini_stream() -> None:
    body = sse(
        (None, {"candidates": [{"content": {"parts": [{"text": "Two "}]}}]}),
        (
            None,
            {
                "candidates": [
                    {"content": {"parts": [{"text": "models."}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
            },
        ),
    )
    rec = Recorder(stream_reply(body))
    text, done = collect(
        GeminiProvider(model="g", api_key=KEY, transport=rec.transport()).stream(
            "", [Message("user", "q")]
        )
    )
    assert str(rec.requests[0].url).endswith(":streamGenerateContent?alt=sse")
    assert text == "Two models."
    assert done.text == "Two models."
    assert (done.stop_reason, done.input_tokens, done.output_tokens) == ("end", 4, 2)


def test_gemini_blocked_prompt_is_a_refusal() -> None:
    rec = Recorder(json_reply({"promptFeedback": {"blockReason": "SAFETY"}}))
    result = GeminiProvider(model="g", api_key=KEY, transport=rec.transport()).complete(
        "", [Message("user", "q")]
    )
    assert result.stop_reason == "refusal"


def test_gemini_schema_keeps_the_supported_part() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"v": {"type": "array", "items": {"type": "integer", "$id": "x"}}},
    }
    assert gemini_schema(schema) == {
        "type": "object",
        "properties": {"v": {"type": "array", "items": {"type": "integer"}}},
    }


# ---------------------------------------------------------------------------- Vertex
@pytest.fixture
def service_account() -> dict[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    text = json.dumps(
        {
            "type": "service_account",
            "project_id": "proj-1",
            "private_key_id": "kid-1",
            "private_key": pem,
            "client_email": "bot@proj-1.iam.gserviceaccount.com",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    )
    TOKENS.clear()
    return parse_service_account(text) | {
        "public": key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    }


def test_vertex_signs_a_jwt_and_calls_its_region(service_account: dict[str, str]) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "ya29.token", "expires_in": 3600})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
            },
        )

    rec = Recorder(reply)
    public = service_account.pop("public")
    provider = VertexProvider(
        model="gemini-2.5-flash",
        service_account=service_account,
        project="proj-1",
        region="europe-west4",
        transport=rec.transport(),
    )
    assert provider.complete("", [Message("user", "q")]).text == "ok"
    provider.complete("", [Message("user", "again")])

    token_requests = [r for r in rec.requests if r.url.host == "oauth2.googleapis.com"]
    assert len(token_requests) == 1, "the access token is reused"
    form = dict(httpx.QueryParams(token_requests[0].content.decode()))
    assert form["grant_type"] == "urn:ietf:params:oauth:grant-type:jwt-bearer"
    claims = jwt.decode(
        form["assertion"],
        public,
        algorithms=["RS256"],
        audience="https://oauth2.googleapis.com/token",
    )
    assert claims["iss"] == "bot@proj-1.iam.gserviceaccount.com"
    assert claims["scope"] == "https://www.googleapis.com/auth/cloud-platform"
    assert claims["exp"] - claims["iat"] == 3600
    assert jwt.get_unverified_header(form["assertion"])["kid"] == "kid-1"

    call = [r for r in rec.requests if r.url.host != "oauth2.googleapis.com"][-1]
    assert str(call.url) == (
        "https://europe-west4-aiplatform.googleapis.com/v1/projects/proj-1/locations/"
        "europe-west4/publishers/google/models/gemini-2.5-flash:generateContent"
    )
    assert call.headers["authorization"] == "Bearer ya29.token"


def test_vertex_global_region_and_refused_account(service_account: dict[str, str]) -> None:
    service_account.pop("public")
    rec = Recorder(json_reply({"error": "invalid_grant", "error_description": "Invalid JWT"}, 400))
    provider = VertexProvider(
        model="g",
        service_account=service_account,
        project="p",
        region="global",
        transport=rec.transport(),
    )
    assert provider.base_url == "https://aiplatform.googleapis.com"
    with pytest.raises(ProviderError) as caught:
        provider.complete("", [Message("user", "q")])
    assert caught.value.code == "ai_auth_failed"
    assert "Invalid JWT" in caught.value.message
    assert service_account["private_key"] not in caught.value.message


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "not a JSON"),
        ('{"type": "authorized_user"}', "not a service account"),
        ('{"type": "service_account", "client_email": "a@b"}', "private_key"),
        (
            '{"type": "service_account", "client_email": "a@b", "private_key": "nope"}',
            "cannot be read",
        ),
    ],
)
def test_bad_service_accounts_are_refused(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_service_account(text)


# ---------------------------------------------------------------------- errors, safety
@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "ai_auth_failed"),
        (403, "ai_auth_failed"),
        (429, "ai_rate_limited"),
        (400, "ai_bad_request"),
        (404, "ai_bad_request"),
        (500, "ai_unavailable"),
        (503, "ai_unavailable"),
    ],
)
def test_http_errors_are_mapped_and_never_echo_the_key(status: int, code: str) -> None:
    reply = json_reply({"error": {"message": f"Incorrect API key provided: {KEY}"}}, status)
    provider = OpenAIProvider(model="m", api_key=KEY, transport=Recorder(reply).transport())
    with pytest.raises(ProviderError) as caught:
        provider.complete("", [Message("user", "q")])
    assert caught.value.code == code
    assert KEY not in caught.value.message
    assert "***" in caught.value.message


def test_stream_errors_are_mapped_too() -> None:
    reply = json_reply({"error": {"type": "authentication_error", "message": "bad key"}}, 401)
    provider = AnthropicProvider(model="m", api_key=KEY, transport=Recorder(reply).transport())
    with pytest.raises(ProviderError) as caught:
        collect(provider.stream("", [Message("user", "q")]))
    assert caught.value.code == "ai_auth_failed"


def test_redirects_are_not_followed() -> None:
    rec = Recorder(lambda _: httpx.Response(307, headers={"location": "https://evil.example/"}))
    provider = AnthropicProvider(model="m", api_key=KEY, transport=rec.transport())
    with pytest.raises(ProviderError) as caught:
        provider.complete("", [Message("user", "q")])
    assert len(rec.requests) == 1
    assert caught.value.code == "ai_bad_request"


def test_network_errors_and_timeouts() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    provider = GeminiProvider(model="g", api_key=KEY, transport=httpx.MockTransport(fail))
    with pytest.raises(ProviderError) as caught:
        provider.complete("", [Message("user", "q")])
    assert caught.value.code == "ai_unavailable"
    assert "in time" in caught.value.message


def test_unreadable_answer() -> None:
    reply = lambda _: httpx.Response(200, content=b"<html>proxy</html>")  # noqa: E731
    provider = OpenAIProvider(model="m", api_key=KEY, transport=httpx.MockTransport(reply))
    with pytest.raises(ProviderError) as caught:
        provider.complete("", [Message("user", "q")])
    assert caught.value.code == "ai_bad_response"


@pytest.mark.parametrize(
    "url",
    ["ftp://x", "localhost:8000", "http://user:pw@host/v1", "https://h/v1?x=1", "https:///v1"],
)
def test_bad_addresses_are_refused(url: str) -> None:
    with pytest.raises(ValueError, match="address"):
        check_base_url(url)


def test_good_address_loses_its_trailing_slash() -> None:
    assert check_base_url(" http://vllm:8000/v1/ ") == "http://vllm:8000/v1"
