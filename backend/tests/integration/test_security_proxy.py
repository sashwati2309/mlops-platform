"""Login rate limiting behind a reverse proxy (nginx in the compose stack).

uvicorn rewrites the client address from ``X-Forwarded-For`` only for peers listed in
``FORWARDED_ALLOW_IPS`` (``driftwise api --forwarded-allow-ips``). These tests run a real uvicorn
server, play the proxy from 127.0.0.1 and check that the limiter keys on the forwarded client
address when the proxy is trusted, and ignores the header otherwise.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from tests.conftest import ADMIN_EMAIL, PASSWORD
from tests.live_server import serve

ATTACKER = "203.0.113.7"
NEIGHBOUR = "198.51.100.9"


@contextmanager
def _proxied(app: Any, trusted: str) -> Iterator[Any]:
    with (
        serve(app, proxy_headers=True, forwarded_allow_ips=trusted) as url,
        httpx.Client(base_url=url, timeout=30) as http,
    ):

        def login(password: str, forwarded_for: str) -> int:
            response = http.post(
                "/api/v1/auth/login",
                json={"email": ADMIN_EMAIL, "password": password},
                headers={"X-Forwarded-For": forwarded_for, "X-Forwarded-Proto": "https"},
            )
            return response.status_code

        yield login


def test_limiter_keys_on_the_forwarded_client_when_the_proxy_is_trusted(app: Any, ctx: Any) -> None:
    limit = ctx.settings.login_max_attempts
    with _proxied(app, trusted="127.0.0.1") as login:
        for _ in range(limit):
            assert login("wrong-password", ATTACKER) == 401
        assert login(PASSWORD, ATTACKER) == 429
        # Another client behind the same proxy keeps its own budget …
        assert login(PASSWORD, NEIGHBOUR) == 200
        # … and the locked-out client cannot escape by prepending a made-up address: uvicorn
        # takes the right-most untrusted entry, which the proxy itself appended.
        assert login(PASSWORD, f"192.0.2.1, {ATTACKER}") == 429


def test_forwarded_header_is_ignored_from_untrusted_peers(app: Any, ctx: Any) -> None:
    limit = ctx.settings.login_max_attempts
    with _proxied(app, trusted="10.255.255.1") as login:
        for _ in range(limit):
            assert login("wrong-password", ATTACKER) == 401
        # The header is not trusted, so every request counts against the real peer (127.0.0.1):
        # changing X-Forwarded-For does not reset the budget.
        assert login(PASSWORD, NEIGHBOUR) == 429
