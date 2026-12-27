"""Settings, retries and odd answers, without a server."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from driftwise_client import ApiError, Client, ConnectionFailedError, DriftwiseError, client


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    out: list[float] = []
    monkeypatch.setattr(client.time, "sleep", out.append)
    return out


def fake(*answers: httpx.Response | Exception) -> tuple[Client, list[httpx.Request]]:
    left, seen = list(answers), []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return Client("http://dw/", "dw_k", transport=httpx.MockTransport(handle)), seen


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRIFTWISE_API_KEY", raising=False)
    with pytest.raises(DriftwiseError, match="DRIFTWISE_API_KEY"):
        Client("http://dw")
    monkeypatch.setenv("DRIFTWISE_API_KEY", "dw_env")
    monkeypatch.setenv("DRIFTWISE_API_URL", "https://dw.example.com/api/v1/")
    assert Client().url == "https://dw.example.com"
    with pytest.raises(DriftwiseError, match="must start with http"):
        Client("dw.example.com")


def test_reads_are_repeated(waits: list[float]) -> None:
    dw, seen = fake(
        httpx.ConnectError("refused"),
        httpx.Response(503, headers={"Retry-After": "7"}, json={}),
        httpx.Response(200, json=[]),
    )
    assert dw.models() == []
    assert len(seen) == 3
    assert waits == [0.5, 7.0]


def test_a_long_wait_is_cut_short_and_the_last_error_is_raised(waits: list[float]) -> None:
    busy = {"error": {"code": "rate_limited", "message": "Slow down", "details": {}}}
    dw, _ = fake(*[httpx.Response(429, headers={"Retry-After": "3600"}, json=busy)] * 3)
    with pytest.raises(ApiError, match="Slow down") as caught:
        dw.models()
    assert caught.value.code == "rate_limited"
    assert waits == [30.0, 30.0]


@pytest.mark.parametrize("answer", [httpx.ReadTimeout("slow"), httpx.Response(503, json={})])
def test_writes_are_never_repeated(waits: list[float], answer: httpx.Response | Exception) -> None:
    dw, seen = fake(answer)
    with pytest.raises((ApiError, ConnectionFailedError)):
        dw.predict("m", [{"a": 1}])
    assert len(seen) == 1
    assert waits == []


@pytest.mark.parametrize(
    "make",
    [
        lambda: httpx.Response(200, html="<html>console</html>"),
        lambda: httpx.Response(502, html="Bad gateway"),
        lambda: httpx.Response(307, headers={"Location": "https://elsewhere.example"}),
    ],
)
def test_other_servers_are_recognised(
    waits: list[float], make: Callable[[], httpx.Response]
) -> None:
    dw, seen = fake(*[make() for _ in range(3)])
    with pytest.raises(ApiError, match="check the address") as caught:
        dw.models()
    assert caught.value.code == "unexpected_response"
    # The key goes to the configured host only, also when that host redirects.
    assert {r.url.host for r in seen} == {"dw"}
