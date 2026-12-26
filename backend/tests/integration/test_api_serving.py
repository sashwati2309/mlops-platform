"""Serving, prediction log, feedback, traffic and performance (SPEC 7.7)."""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import Env, create_trained_model

API = "/api/v1"
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
VIRGINICA = {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2}


def predict(env: Env, instances: list[dict[str, Any]], **kw: Any) -> Any:
    return env.client.post(
        f"{API}/models/{env.model}/predict",
        json={"instances": instances, **kw},
        headers=env.auth.editor,
    )


def test_predict_batch_with_probabilities(env: Env) -> None:
    r = predict(env, [SETOSA, VIRGINICA])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] == 1
    assert [p["prediction"] for p in body["predictions"]] == ["setosa", "virginica"]
    assert body["predictions"][0]["class_index"] == 0
    probs = body["predictions"][0]["probabilities"]
    assert set(probs) == {"setosa", "versicolor", "virginica"}
    assert abs(sum(probs.values()) - 1) < 1e-4
    assert body["latency_ms"] >= 0
    r = predict(env, [SETOSA], return_probabilities=False)
    assert r.json()["predictions"][0]["probabilities"] is None


def test_predict_schema_errors(env: Env) -> None:
    r = predict(env, [{"sepal_length": "abc", "sepal_width": 1}])
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "schema_error"
    assert set(error["details"]["missing"]) == {"petal_length", "petal_width"}
    assert error["details"]["non_numeric"] == ["sepal_length"]
    assert {"sepal_length", "petal_length", "petal_width"} <= set(error["details"]["fields"])
    r = predict(env, [{**SETOSA, "petal_width": None}])
    assert r.json()["error"]["details"]["fields"] == ["petal_width"]
    assert predict(env, []).status_code == 422
    r = env.client.post(
        f"{API}/models/nope/predict", json={"instances": [SETOSA]}, headers=env.auth.editor
    )
    assert r.status_code == 404


def test_predict_rbac_and_api_key(env: Env) -> None:
    c = env.client
    assert (
        c.post(
            f"{API}/models/{env.model}/predict",
            json={"instances": [SETOSA]},
            headers=env.auth.viewer,
        ).status_code
        == 403
    )
    key = c.post(f"{API}/api-keys", json={"name": "svc"}, headers=env.auth.editor).json()["key"]
    r = c.post(
        f"{API}/models/{env.model}/predict",
        json={"instances": [SETOSA]},
        headers={"X-API-Key": key},
    )
    assert r.status_code == 200
    pid = r.json()["predictions"][0]["id"]
    rows = c.get(f"{API}/models/{env.model}/predictions?limit=500", headers=env.auth.viewer).json()[
        "items"
    ]
    row = next(p for p in rows if p["id"] == pid)
    assert row["source"] == "api"
    assert row["features"] == SETOSA


def test_feedback_single_and_bulk(env: Env) -> None:
    c = env.client
    ids = [p["id"] for p in predict(env, [SETOSA, VIRGINICA, SETOSA]).json()["predictions"]]
    r = c.post(
        f"{API}/predictions/{ids[0]}/feedback", json={"label": "setosa"}, headers=env.auth.editor
    )
    assert r.status_code == 200
    assert r.json()["label"] == "setosa"
    assert r.json()["correct"] is True
    r = c.post(f"{API}/predictions/{ids[1]}/feedback", json={"label": 0}, headers=env.auth.editor)
    assert r.json()["label"] == "setosa"
    assert r.json()["correct"] is False
    r = c.post(
        f"{API}/predictions/{ids[2]}/feedback", json={"label": "tulip"}, headers=env.auth.editor
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_label"
    assert (
        c.post(
            f"{API}/predictions/nope/feedback", json={"label": 1}, headers=env.auth.editor
        ).status_code
        == 404
    )
    r = c.post(
        f"{API}/models/{env.model}/feedback",
        json={"items": [{"prediction_id": ids[2], "label": "2"}]},
        headers=env.auth.editor,
    )
    assert r.json() == {"updated": 1}
    r = c.post(
        f"{API}/models/{env.model}/feedback",
        json={"items": [{"prediction_id": "missing", "label": "2"}]},
        headers=env.auth.editor,
    )
    assert r.status_code == 404
    assert r.json()["error"]["details"]["missing_ids"] == ["missing"]
    labeled = c.get(
        f"{API}/models/{env.model}/predictions?labeled=true&limit=500", headers=env.auth.viewer
    ).json()
    assert {ids[0], ids[1], ids[2]} <= {p["id"] for p in labeled["items"]}
    unlabeled = c.get(
        f"{API}/models/{env.model}/predictions?labeled=false", headers=env.auth.viewer
    ).json()
    assert all(p["label"] is None for p in unlabeled["items"])


def test_traffic_and_performance(env: Env) -> None:
    c = env.client
    predict(env, [SETOSA] * 5)
    series = c.get(
        f"{API}/models/{env.model}/traffic?hours=3&bucket_minutes=30", headers=env.auth.viewer
    ).json()
    assert len(series) in (6, 7)
    assert sum(p["count"] for p in series) >= 5
    last = series[-1]
    assert last["class_counts"].get("setosa", 0) >= 5
    assert last["p95_latency_ms"] >= last["avg_latency_ms"] * 0.5
    perf = c.get(f"{API}/models/{env.model}/performance?days=3", headers=env.auth.viewer).json()
    assert len(perf) == 3
    assert perf[0]["accuracy"] is None
    assert perf[-1]["n_labeled"] >= 0
    assert (
        c.get(f"{API}/models/{env.model}/traffic?hours=0", headers=env.auth.viewer).status_code
        == 422
    )


def test_overview(env: Env) -> None:
    url = f"{API}/models/{env.model}/predict"
    assert (
        env.client.post(url, json={"instances": [SETOSA]}, headers=env.auth.editor).status_code
        == 200
    )
    body = env.client.get(f"{API}/overview", headers=env.auth.viewer).json()
    assert body["kpis"]["models"] >= 1
    assert body["kpis"]["predictions_24h"] >= 1
    # the last 24 h start mid-hour, so they span 25 hourly buckets (24 when exactly on the hour)
    assert len(body["traffic"]) in (24, 25)
    assert sum(p["count"] for p in body["traffic"]) == body["kpis"]["predictions_24h"]
    assert any(m["name"] == env.model for m in body["models"])
    assert body["recent_events"]
    assert "class_counts" not in body["traffic"][0]


def test_hot_reload_after_promotion_in_another_process(
    client: Any,
    auth: Any,
    run_jobs: Any,
    model_name: str,
    ctx: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A promotion made elsewhere (e.g. the worker) is picked up within the TTL."""
    # Wait for the reload itself: on a busy machine it can take longer than the default second,
    # after which a request is answered from the cache (covered by the slow-MLflow test below).
    monkeypatch.setattr(ctx.settings, "model_refresh_wait_seconds", 60.0)
    create_trained_model(client, auth.editor, run_jobs, model_name)
    url = f"{API}/models/{model_name}/predict"
    assert (
        client.post(url, json={"instances": [SETOSA]}, headers=auth.editor).json()["model_version"]
        == 1
    )
    job = client.post(
        f"{API}/jobs",
        json={"type": "train", "model_name": model_name, "params": {"auto_promote": False}},
        headers=auth.editor,
    ).json()
    run_jobs()
    assert (
        client.get(f"{API}/jobs/{job['id']}", headers=auth.viewer).json()["status"] == "succeeded"
    )
    # Promote via the registry directly (simulates another process): cache still serves v1 ...
    ctx.registry.promote(model_name, 2, actor="other-process", reason="test")
    assert (
        client.post(url, json={"instances": [SETOSA]}, headers=auth.editor).json()["model_version"]
        == 1
    )
    # ... until the TTL elapses.
    ctx.settings.model_cache_ttl_seconds = 0.0
    try:
        assert (
            client.post(url, json={"instances": [SETOSA]}, headers=auth.editor).json()[
                "model_version"
            ]
            == 2
        )
    finally:
        ctx.settings.model_cache_ttl_seconds = 60.0


@pytest.mark.parametrize("label", ["virginica", 2, "2"])
def test_label_normalisation(env: Env, label: Any) -> None:
    pid = predict(env, [VIRGINICA]).json()["predictions"][0]["id"]
    r = env.client.post(
        f"{API}/predictions/{pid}/feedback", json={"label": label}, headers=env.auth.editor
    )
    assert r.json()["label"] == "virginica"


def test_serving_survives_registry_outage(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached champion keeps serving when MLflow is down; a cold cache answers 503."""
    from driftwise.core.registry import RegistryUnavailableError

    assert predict(env, [SETOSA]).status_code == 200  # warm the cache

    def down(*_args: Any, **_kwargs: Any) -> None:
        raise RegistryUnavailableError("mlflow down")

    monkeypatch.setattr(env.ctx.registry, "get_alias", down)
    monkeypatch.setattr(env.ctx.settings, "model_cache_ttl_seconds", 0.0)
    assert predict(env, [SETOSA]).status_code == 200
    env.ctx.serving.invalidate(env.model)
    cold = predict(env, [SETOSA])
    assert cold.status_code == 503
    assert cold.json()["error"]["code"] == "registry_unavailable"


def test_hanging_registry_does_not_block_serving(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow/hanging MLflow delays at most one request by MODEL_REFRESH_WAIT_SECONDS."""
    import threading
    import time

    assert predict(env, [SETOSA]).status_code == 200  # warm the cache
    release = threading.Event()
    calls: list[float] = []
    original = env.ctx.registry.get_alias

    def hanging(*args: Any, **kwargs: Any) -> Any:
        calls.append(time.monotonic())
        release.wait(30)
        return original(*args, **kwargs)

    monkeypatch.setattr(env.ctx.registry, "get_alias", hanging)
    monkeypatch.setattr(env.ctx.settings, "model_cache_ttl_seconds", 0.0)
    monkeypatch.setattr(env.ctx.settings, "model_refresh_wait_seconds", 0.3)
    try:
        started = time.monotonic()
        first = predict(env, [SETOSA])
        first_s = time.monotonic() - started
        started = time.monotonic()
        second = predict(env, [SETOSA])  # refresh still in flight: served at once
        second_s = time.monotonic() - started
        assert first.status_code == second.status_code == 200
        assert first.json()["model_version"] == 1
        assert first_s < 2.0
        assert second_s < 1.0
        assert len(calls) == 1  # no pile-up of lookups against the hanging registry
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while env.ctx.serving.refresh_in_flight(env.model) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not env.ctx.serving.refresh_in_flight(env.model)
