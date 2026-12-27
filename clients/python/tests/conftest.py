"""A real server with one trained model, and keys for it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from tests.live_server import serve


@pytest.fixture(scope="module")
def url(env: Any) -> Iterator[str]:
    with serve(env.client.app) as address:
        yield address


@pytest.fixture(scope="module")
def make_key(env: Any) -> Callable[..., str]:
    def make(access: str = "full", role: str = "admin") -> str:
        response = env.client.post(
            "/api/v1/api-keys",
            json={"name": f"client-{access}", "access": access},
            headers=env.auth.headers(role),
        )
        assert response.status_code == 201, response.text
        return str(response.json()["key"])

    return make
