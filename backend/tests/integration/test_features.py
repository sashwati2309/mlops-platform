"""Feature switches: defaults, the admin's choice, the server lock and the route guard."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from driftwise.api.app import create_app
from driftwise.api.deps import require_feature
from driftwise.config import Settings
from driftwise.db.models import Event
from driftwise.services import features
from tests.conftest import PASSWORD, make_settings

URL = "/api/v1/system/features"


def states(client: Any, headers: Any) -> dict[str, bool]:
    return {f["key"]: f["enabled"] for f in client.get(URL, headers=headers).json()}


def test_only_built_parts_are_listed_with_their_defaults(client: Any, auth: Any) -> None:
    listed = states(client, auth.viewer)
    assert listed == {f.key: f.default for f in features.FEATURES.values() if f.available}
    assert listed["playground"] is True


def test_parts_that_open_a_door_start_off() -> None:
    assert {f.key for f in features.FEATURES.values() if not f.default} == {
        "mcp",
        "notebooks",
        "ai_insights",
        "ai_assistant",
    }


def test_admin_switches_a_part_and_it_is_logged_once(client: Any, auth: Any, session: Any) -> None:
    for _ in range(2):  # the second call changes nothing
        res = client.patch(f"{URL}/playground", json={"enabled": False}, headers=auth.admin)
        assert res.status_code == 200, res.text
        assert res.json()["enabled"] is False
    assert res.json()["updated_by"] == "admin@driftwise.dev"
    assert states(client, auth.viewer)["playground"] is False
    logged = session.query(Event).filter(Event.type == "feature.changed").all()
    assert [(e.title, e.payload) for e in logged] == [
        ("Playground switched off", {"feature": "playground", "enabled": False})
    ]
    client.patch(f"{URL}/playground", json={"enabled": True}, headers=auth.admin)
    assert states(client, auth.viewer)["playground"] is True


def test_unknown_and_unbuilt_parts_are_404(
    client: Any, auth: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    unbuilt = features.Feature("unbuilt", "Unbuilt", "", available=False)
    monkeypatch.setitem(features.FEATURES, "unbuilt", unbuilt)
    for key in ("nope", "unbuilt"):
        res = client.patch(f"{URL}/{key}", json={"enabled": True}, headers=auth.admin)
        assert res.status_code == 404


def test_server_setting_wins_and_locks(tmp_path: Any, mlflow_store: Any) -> None:
    settings = make_settings(tmp_path, mlflow_store, features="playground=off")
    with TestClient(create_app(settings)) as client:
        token = client.post(
            "/api/v1/auth/login", json={"email": "admin@driftwise.dev", "password": PASSWORD}
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        row = next(f for f in client.get(URL, headers=headers).json() if f["key"] == "playground")
        assert (row["enabled"], row["locked"]) == (False, True)
        res = client.patch(f"{URL}/playground", json={"enabled": True}, headers=headers)
        assert (res.status_code, res.json()["error"]["code"]) == (409, "feature_locked")


def test_routes_of_a_part_that_is_off_are_refused(client: Any, auth: Any) -> None:
    app: FastAPI = client.app

    @app.get("/guarded", dependencies=[require_feature("playground")])
    def guarded() -> str:
        return "ok"

    # The app may end with a catch-all route; the guarded one must come first.
    app.router.routes.insert(0, app.router.routes.pop())
    assert client.get("/guarded").status_code == 401
    assert client.get("/guarded", headers=auth.viewer).status_code == 200
    client.patch(f"{URL}/playground", json={"enabled": False}, headers=auth.admin)
    res = client.get("/guarded", headers=auth.viewer)
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "feature_disabled"
    assert res.json()["error"]["details"] == {"feature": "playground"}


@pytest.mark.parametrize("value", ["nope=on", "mcp", "mcp=maybe"])
def test_a_wrong_server_setting_stops_the_start(value: str) -> None:
    with pytest.raises(ValidationError, match=r"mcp|unknown feature"):
        Settings(features=value, _env_file=None)  # type: ignore[call-arg]


def test_overrides_are_forgiving_about_spaces_and_case() -> None:
    assert features.parse_overrides(" MCP = on , live=OFF ,") == {"mcp": True, "live": False}
