"""The API must keep answering while a slow request is being processed.

Regression test for a stall found in review: ``POST /api/v1/datasets`` was an ``async def``
handler that parsed and profiled the CSV inline, so a large upload blocked the event loop and
``/healthz`` went unanswered for seconds (3.9 s measured for a 48 MB CSV). The handler now
offloads that work to the threadpool.
"""

from __future__ import annotations

import inspect
import socket
import threading
import time
from collections.abc import Iterable, Iterator
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.routing import APIRoute

from tests.conftest import ADMIN_EMAIL, PASSWORD

#: How long the (simulated) CSV processing blocks the thread that runs it.
SLOW_SECONDS = 1.5
#: A health probe must answer well before the slow request finishes. Generous on purpose so a
#: loaded CI runner does not flake; a blocked event loop answers only after SLOW_SECONDS.
MAX_PROBE_MS = 750

#: Route handlers allowed to be ``async def``. Anything listed here must not block: it may only
#: await I/O and must push CPU or blocking work to the threadpool. Sync ``def`` handlers run in
#: the threadpool automatically and are always fine.
ASYNC_HANDLERS = {"upload_dataset"}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def live_server(app: Any) -> Iterator[str]:
    """The application served by a real uvicorn server (one event loop) in a thread."""
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():  # pragma: no cover
            pytest.fail("uvicorn did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


def test_healthz_answers_while_a_large_upload_is_processed(
    live_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.services import datasets as dataset_service

    original = dataset_service.create_from_upload
    processing = threading.Event()

    def slow_create_from_upload(*args: Any, **kwargs: Any) -> Any:
        processing.set()
        time.sleep(SLOW_SECONDS)  # stands in for parsing/profiling a CSV near MAX_UPLOAD_MB
        return original(*args, **kwargs)

    monkeypatch.setattr(dataset_service, "create_from_upload", slow_create_from_upload)

    with httpx.Client(base_url=live_server, timeout=30) as http:
        login = http.post("/api/v1/auth/login", json={"email": ADMIN_EMAIL, "password": PASSWORD})
        assert login.status_code == 200, login.text
        token = login.json()["access_token"]

    result: dict[str, Any] = {}

    def upload() -> None:
        with httpx.Client(base_url=live_server, timeout=60) as http:
            result["response"] = http.post(
                "/api/v1/datasets",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 1000, "text/csv")},
                data={"name": "concurrency-check"},
            )
        result["finished"] = time.monotonic()

    uploader = threading.Thread(target=upload)
    uploader.start()
    assert processing.wait(timeout=30), "the upload never reached the CSV processing step"

    probes: list[float] = []
    with httpx.Client(base_url=live_server, timeout=30) as http:
        while uploader.is_alive() and len(probes) < 10:
            started = time.monotonic()
            assert http.get("/healthz").status_code == 200
            answered = time.monotonic()
            if "finished" in result and result["finished"] < answered:
                break  # answered only after the upload was done: does not count
            probes.append((answered - started) * 1000)
            time.sleep(0.05)
    uploader.join(timeout=60)

    assert result["response"].status_code == 201, result["response"].text
    assert probes, "no /healthz probe completed while the upload was being processed"
    assert max(probes) < MAX_PROBE_MS, f"/healthz stalled during the upload: {probes}"


def _api_routes(routes: Iterable[Any]) -> Iterator[APIRoute]:
    """Every APIRoute, also inside included routers (newer FastAPI keeps them nested)."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif (included := getattr(route, "original_router", None)) is not None:
            yield from _api_routes(included.routes)


def test_only_reviewed_handlers_are_async(app: Any) -> None:
    """A new ``async def`` route must be reviewed for blocking work and listed above."""
    routes = list(_api_routes(app.routes))
    assert len(routes) >= 40  # the walk really reached the included routers
    async_handlers = {
        r.endpoint.__name__ for r in routes if inspect.iscoroutinefunction(r.endpoint)
    }
    assert async_handlers == ASYNC_HANDLERS
