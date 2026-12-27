"""The MCP server, used by the official client library, in front of the real API."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Callable, Coroutine, Iterator
from typing import Any

import httpx
import httpx2
import pytest
from mcp import Client as McpClient
from mcp import MCPError, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from tests.live_server import serve

from driftwise_client import Client
from driftwise_client.mcp_server import MAX_TEXT, _slim, http_app

MakeKey = Callable[..., str]
TOOLS = {
    "workspace_overview",
    "monitoring_summary",
    "list_events",
    "list_models",
    "get_model",
    "list_versions",
    "compare_versions",
    "live_accuracy",
    "list_drift_reports",
    "get_drift_report",
    "list_jobs",
    "get_job",
    "list_experiments",
    "list_runs",
}


def switch(env: Any, enabled: bool) -> None:
    response = env.client.patch(
        "/api/v1/system/features/mcp",
        json={"enabled": enabled},
        headers=env.auth.headers("admin"),
    )
    assert response.status_code == 200, response.text


@pytest.fixture
def mcp_on(env: Any) -> Iterator[None]:
    switch(env, True)
    yield
    switch(env, False)


@pytest.fixture(scope="module")
def mcp_url(url: str) -> Iterator[str]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DRIFTWISE_API_URL", url)
        # HTTP callers must bring their own key, so a wrong one here must never be used.
        patch.setenv("DRIFTWISE_API_KEY", "dw_of-somebody-else")
        with serve(http_app(["mcp.example.com"])) as address:
            yield address


def run(work: Callable[[McpClient], Coroutine[Any, Any, Any]], mcp_url: str, key: str) -> Any:
    async def session() -> Any:
        headers = {"Authorization": f"Bearer {key}"}
        async with (
            httpx2.AsyncClient(headers=headers, timeout=30) as http,
            McpClient(streamable_http_client(f"{mcp_url}/mcp", http_client=http)) as client,
        ):
            return await work(client)

    return asyncio.run(session())


def call(mcp_url: str, key: str, tool: str, **arguments: Any) -> Any:
    result = run(lambda c: c.call_tool(tool, arguments), mcp_url, key)
    assert not result.is_error, result.content
    assert len(result.content[0].text) < 20_000
    return result.structured_content


def refusal(mcp_url: str, key: str, tool: str, **arguments: Any) -> str:
    result = run(lambda c: c.call_tool(tool, arguments), mcp_url, key)
    assert result.is_error
    return str(result.content[0].text)


@pytest.fixture
def key(make_key: MakeKey) -> str:
    return make_key("read", "editor")


def test_every_tool_is_described_and_read_only(mcp_url: str, key: str) -> None:
    tools = run(lambda c: c.list_tools(), mcp_url, key).tools
    assert {t.name for t in tools} == TOOLS
    for tool in tools:
        assert tool.annotations.read_only_hint is True, tool.name
        assert len(tool.description) > 30, tool.name
        assert "ctx" not in tool.input_schema.get("properties", {}), tool.name


@pytest.mark.usefixtures("mcp_on")
def test_tools_read_the_workspace_with_a_read_key(
    env: Any, url: str, mcp_url: str, key: str, make_key: MakeKey
) -> None:
    name = env.model
    row = {f["name"]: 1.0 for f in Client(url, key).model(name)["schema"]["features"]}
    with Client(url, make_key()) as api:
        api.predict(name, [row] * 60)
        api.check_drift(name)
    env.run_jobs()

    overview = call(mcp_url, key, "workspace_overview")
    assert overview["numbers"]["predictions_24h"] >= 60
    assert name in [m["name"] for m in overview["models"]]
    assert name in [m["name"] for m in call(mcp_url, key, "list_models")["items"]]
    model = call(mcp_url, key, "get_model", model=name)
    assert {i["name"] for i in model["inputs"]} == set(row)
    assert "psi_threshold" in model["policy"]

    versions = call(mcp_url, key, "list_versions", model=name)["items"]
    numbers = [v["version"] for v in versions]
    assert numbers == sorted(numbers, reverse=True)
    compared = call(mcp_url, key, "compare_versions", model=name, versions=[1])["versions"]
    assert compared[0]["confusion_matrix"]
    assert compared[0]["top_inputs"]

    report = call(mcp_url, key, "list_drift_reports", model=name)["reports"][0]
    detail = call(mcp_url, key, "get_drift_report", report_id=report["id"], top=1)
    assert len(detail["inputs"]) == 1
    assert detail["inputs_not_shown"] == len(row) - 1
    assert "histogram" not in detail["inputs"][0]
    assert call(mcp_url, key, "monitoring_summary")["items"]

    jobs = call(mcp_url, key, "list_jobs", limit=1)
    assert jobs["total"] > 1
    assert jobs["next_offset"] == 1
    assert "logs" not in jobs["items"][0]
    job = call(mcp_url, key, "get_job", job_id=jobs["items"][0]["id"], lines=1)
    assert len(job["log"]) == 1
    assert job["log_lines_before"] >= 1

    assert call(mcp_url, key, "list_events", model=name)["items"]
    assert call(mcp_url, key, "list_experiments")["items"]
    assert call(mcp_url, key, "list_runs", model=name)["runs"][0]["metrics"]
    assert "days" in call(mcp_url, key, "live_accuracy", model=name)


@pytest.mark.usefixtures("mcp_on")
def test_errors_say_what_is_wrong(mcp_url: str, key: str) -> None:
    assert "404" in refusal(mcp_url, key, "get_model", model="nope")
    assert "not a valid name" in refusal(mcp_url, key, "get_model", model="..")
    assert "401" in refusal(mcp_url, "dw_wrong", "list_models")
    assert "limit" in refusal(mcp_url, key, "list_models", limit=1000)


@pytest.mark.usefixtures("mcp_on")
def test_prompts(env: Any, mcp_url: str, key: str) -> None:
    async def both(client: McpClient) -> list[str]:
        assert {p.name for p in (await client.list_prompts()).prompts} == {
            "why_drifting",
            "daily_report",
        }
        why = await client.get_prompt("why_drifting", {"model": env.model})
        daily = await client.get_prompt("daily_report")
        return [p.messages[0].content.text for p in (why, daily)]

    why, daily = run(both, mcp_url, key)
    assert env.model in why
    assert "daily report" in daily


def test_refuses_while_the_feature_is_off(mcp_url: str, key: str) -> None:
    assert "switched off" in refusal(mcp_url, key, "list_models")

    async def ask(client: McpClient) -> None:
        with pytest.raises(MCPError, match="switched off"):
            await client.get_prompt("daily_report")

    run(ask, mcp_url, key)


def post(mcp_url: str, **headers: str) -> int:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    accept = {"Accept": "application/json, text/event-stream"}
    return httpx.post(f"{mcp_url}/mcp", json=body, headers=accept | headers).status_code


def test_http_needs_a_key_and_a_known_host_and_origin(mcp_url: str, key: str) -> None:
    auth = {"Authorization": f"Bearer {key}"}
    assert post(mcp_url) == 401
    assert post(mcp_url, Authorization="Bearer") == 401
    assert post(mcp_url, Authorization=f"Basic {key}") == 401
    assert post(mcp_url, **auth) == 200
    assert post(mcp_url, **auth, Host="mcp.example.com") == 200
    assert post(mcp_url, **auth, Host="evil.example") == 421
    assert post(mcp_url, **auth, Origin="https://mcp.example.com") == 200
    assert post(mcp_url, **auth, Origin="https://evil.example") == 403
    assert httpx.get(f"{mcp_url}/healthz").json() == {"status": "ok"}


@pytest.mark.usefixtures("mcp_on")
def test_stdio(env: Any, url: str, key: str) -> None:
    async def session() -> Any:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "driftwise_client.mcp_server"],
            env={"DRIFTWISE_API_URL": url, "DRIFTWISE_API_KEY": key},
        )
        async with McpClient(stdio_client(server)) as client:
            return await client.call_tool("list_models", {})

    result = asyncio.run(session())
    assert env.model in [m["name"] for m in result.structured_content["items"]]


def test_stdio_without_a_key_says_so() -> None:
    environ = {k: v for k, v in os.environ.items() if k != "DRIFTWISE_API_KEY"}
    done = subprocess.run(
        [sys.executable, "-m", "driftwise_client.mcp_server"],
        env=environ,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 2
    assert "DRIFTWISE_API_KEY" in done.stderr
    assert done.stdout == ""


def test_long_values_are_cut_and_say_so() -> None:
    cut = _slim({"text": "x" * 2000, "rows": list(range(60)), "p": 0.000123456, "none": None})
    assert len(cut["text"]) < MAX_TEXT + 30
    assert "2000 characters" in cut["text"]
    assert cut["rows"][-1] == "… 10 more"
    assert cut["p"] == 0.0001235
    assert "none" not in cut
    json.dumps(cut)
