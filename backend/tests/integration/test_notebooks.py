"""The optional JupyterLab workspace (X-06): the console's link to it, and its guard."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from driftwise.api.app import create_app
from tests.conftest import PASSWORD, make_settings

URL = "/api/v1/system/notebooks"
SWITCH = "/api/v1/system/features/notebooks"


def test_off_by_default_and_then_only_for_signed_in_users(client: Any, auth: Any) -> None:
    assert client.get(URL).status_code == 401
    r = client.get(URL, headers=auth.viewer)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "feature_disabled")
    client.patch(SWITCH, json={"enabled": True}, headers=auth.admin)
    r = client.get(URL, headers=auth.viewer)
    assert (r.status_code, r.json()) == (200, {"url": None})


def test_the_address_is_given_while_switched_on(tmp_path: Any, mlflow_store: Any) -> None:
    settings = make_settings(
        tmp_path,
        mlflow_store,
        notebook_url="http://127.0.0.1:8888/",
        features="notebooks=on",
    )
    with TestClient(create_app(settings)) as client:
        token = client.post(
            "/api/v1/auth/login", json={"email": "admin@driftwise.dev", "password": PASSWORD}
        ).json()["access_token"]
        r = client.get(URL, headers={"Authorization": f"Bearer {token}"})
        assert r.json() == {"url": "http://127.0.0.1:8888"}
        # The public product information does not reveal it.
        assert "8888" not in client.get("/api/v1/system/info").text


@pytest.mark.parametrize(
    "value",
    [
        "http://127.0.0.1:8888/lab?token=abc",
        "http://user:secret@127.0.0.1:8888",
        "http://127.0.0.1:8888/#token=abc",
        "javascript:alert(1)",
        "127.0.0.1:8888",
    ],
)
def test_an_address_with_a_secret_or_another_scheme_is_refused(
    tmp_path: Any, mlflow_store: Any, value: str
) -> None:
    with pytest.raises(ValidationError, match="DRIFTWISE_NOTEBOOK_URL"):
        make_settings(tmp_path, mlflow_store, notebook_url=value)
