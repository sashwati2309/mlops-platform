"""`POST /models/{name}/explain`: champion and older versions, no log entry, errors, the switch."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import func, select

from driftwise.db.models import Prediction
from tests.conftest import create_trained_model

API = "/api/v1"
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def test_explains_the_champion_and_older_versions(
    client: Any, auth: Any, run_jobs: Any, model_name: str, ctx: Any
) -> None:
    url = f"{API}/models/{model_name}/explain"
    create_trained_model(client, auth.editor, run_jobs, model_name)
    r = client.post(url, json={"instance": SETOSA}, headers=auth.editor)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["model_version"], body["prediction"]) == (1, "setosa")
    parts = body["contributions"]
    assert {p["feature"]: p["value"] for p in parts} == SETOSA
    assert body["base_value"] + sum(p["contribution"] for p in parts) == pytest.approx(
        body["value"]
    )
    sizes = [abs(p["contribution"]) for p in parts]
    assert sizes == sorted(sizes, reverse=True)
    assert parts[0]["feature"].startswith("petal")  # what tells a setosa apart
    predicted = client.post(
        f"{API}/models/{model_name}/predict", json={"instances": [SETOSA]}, headers=auth.editor
    ).json()["predictions"][0]
    assert body["value"] == pytest.approx(predicted["probabilities"]["setosa"], abs=1e-6)

    # Only the predict call is in the log.
    with ctx.db.session() as s:
        query = select(func.count()).where(Prediction.model_name == model_name)
        assert s.scalar(query) == 1

    client.post(
        f"{API}/jobs",
        json={
            "type": "train",
            "model_name": model_name,
            "params": {"algorithm": "logistic_regression"},
        },
        headers=auth.editor,
    )
    run_jobs()
    other = client.post(url, json={"instance": SETOSA, "version": 2}, headers=auth.editor).json()
    assert other["model_version"] == 2
    assert other["value"] != body["value"]


def test_errors(client: Any, auth: Any, run_jobs: Any, model_name: str) -> None:
    url = f"{API}/models/{model_name}/explain"
    client.post(
        f"{API}/models",
        json={
            "name": model_name,
            "display_name": "X",
            "dataset": "iris",
            "train_now": True,
        },
        headers=auth.editor,
    )

    def code(body: dict[str, Any]) -> tuple[int, str]:
        r = client.post(url, json=body, headers=auth.editor)
        return r.status_code, r.json()["error"]["code"]

    assert code({"instance": SETOSA}) == (409, "no_champion")
    run_jobs()
    assert code({"instance": {**SETOSA, "petal_width": None}}) == (422, "schema_error")
    assert code({"instance": SETOSA, "version": 99}) == (404, "not_found")
    client.patch(f"{API}/system/features/explanations", json={"enabled": False}, headers=auth.admin)
    assert code({"instance": SETOSA}) == (403, "feature_disabled")
