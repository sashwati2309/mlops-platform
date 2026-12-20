"""The heart of the product (SPEC 8), end to end through the API and the worker:

create → train → promote → serve traffic → drift + labels → drift check detects drift →
auto-queued retrain learns from production feedback → promotion decision → events.
"""

from __future__ import annotations

from typing import Any

from tests.conftest import create_trained_model

API = "/api/v1"
DRIFT_FEATURES = ["petal_length", "petal_width"]


def job(client: Any, auth: Any, job_id: int) -> dict[str, Any]:
    return client.get(f"{API}/jobs/{job_id}", headers=auth.viewer).json()


def launch(
    client: Any, auth: Any, run_jobs: Any, type_: str, model: str, **params: Any
) -> dict[str, Any]:
    r = client.post(
        f"{API}/jobs",
        json={"type": type_, "model_name": model, "params": params},
        headers=auth.editor,
    )
    assert r.status_code == 201, r.text
    run_jobs()
    body = job(client, auth, r.json()["id"])
    assert body["status"] == "succeeded", body["logs"]
    return body


def test_closed_loop(client: Any, auth: Any, run_jobs: Any, model_name: str) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    r = client.put(
        f"{API}/models/{model_name}/policy",
        json={"window_hours": 1, "min_samples": 50, "auto_retrain": True, "auto_promote": True},
        headers=auth.editor,
    )
    assert r.status_code == 200

    # Production traffic: a calm period, then petal measurements drift (true classes unchanged).
    launch(
        client,
        auth,
        run_jobs,
        "simulate_traffic",
        model_name,
        n=150,
        drift=0.0,
        label_fraction=0.5,
        seed=11,
    )
    drifted = launch(
        client,
        auth,
        run_jobs,
        "simulate_traffic",
        model_name,
        n=450,
        drift=0.8,
        drift_features=DRIFT_FEATURES,
        label_fraction=0.6,
        seed=12,
    )
    assert drifted["result"]["labeled"] > 200

    perf_before = client.get(f"{API}/models/{model_name}", headers=auth.viewer).json()
    assert perf_before["live_accuracy"] is not None

    # The drift check detects drift and queues a drift-triggered retrain pipeline.
    r = client.post(f"{API}/models/{model_name}/drift/check", json={}, headers=auth.editor)
    check_id = r.json()["id"]
    from driftwise.worker.runner import Worker

    worker = Worker(client.app.state.ctx, worker_id="loop-worker", run_scheduler=False)
    assert worker.run_once()  # only the drift check
    check = job(client, auth, check_id)
    assert check["status"] == "succeeded", check["logs"]
    assert check["result"]["dataset_drift"] is True
    retrain_id = check["result"]["retrain_job_id"]
    assert retrain_id is not None
    queued = job(client, auth, retrain_id)
    assert queued["type"] == "retrain_pipeline"
    assert queued["trigger"] == "drift"
    assert queued["status"] == "queued"

    # The retrain learns from labelled production rows and goes through the promotion gate.
    assert worker.run_once()
    retrain = job(client, auth, retrain_id)
    assert retrain["status"] == "succeeded", retrain["logs"]
    result = retrain["result"]
    assert result["retrained"] is True
    assert result["n_production_rows"] > 0
    assert result["trigger"] == "drift"
    assert result["decision"]["reason"] in ("beats_champion", "did_not_beat_champion")
    assert result["champion_metrics_source"] == "holdout"
    assert "Training" in retrain["logs"]
    # Measurement drift hurts the old champion, so the retrained candidate must win.
    assert result["promoted"] is True, result["decision"]
    assert result["metrics"]["accuracy"] > result["champion_metrics"]["accuracy"]

    versions = client.get(f"{API}/models/{model_name}/versions", headers=auth.viewer).json()
    assert versions[0]["version"] == 2
    assert versions[0]["trigger"] == "drift"
    assert versions[0]["n_production_rows"] == result["n_production_rows"]
    assert "champion" in versions[0]["aliases"]
    assert "previous" in versions[1]["aliases"]

    # Serving switched to the new champion immediately (same process).
    from tests.integration.test_api_serving import SETOSA

    p = client.post(
        f"{API}/models/{model_name}/predict", json={"instances": [SETOSA]}, headers=auth.editor
    )
    assert p.json()["model_version"] == 2

    # Drift persists (reference unchanged) but the cooldown prevents a retrain storm.
    again = launch(client, auth, run_jobs, "drift_check", model_name)
    assert again["result"]["dataset_drift"] is True
    assert again["result"]["retrain_job_id"] is None

    types = [
        e["type"]
        for e in client.get(
            f"{API}/events?model={model_name}&limit=100", headers=auth.viewer
        ).json()["items"]
    ]
    for expected in (
        "model.created",
        "model.trained",
        "model.promoted",
        "drift.detected",
        "retrain.triggered",
    ):
        assert expected in types, types
    assert types.count("drift.detected") == 1  # emitted on state change only

    overview = client.get(f"{API}/overview", headers=auth.viewer).json()
    assert overview["kpis"]["drift_alerts_7d"] >= 1
    assert overview["kpis"]["labeled_24h"] > 0


def test_retrain_pipeline_without_drift_is_a_noop_unless_forced(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    launch(client, auth, run_jobs, "simulate_traffic", model_name, n=120, seed=5)
    calm = launch(client, auth, run_jobs, "retrain_pipeline", model_name, min_samples=50)
    assert calm["result"]["retrained"] is False
    assert calm["result"]["dataset_drift"] is False
    forced = launch(
        client,
        auth,
        run_jobs,
        "retrain_pipeline",
        model_name,
        min_samples=50,
        force=True,
        algorithm="gradient_boosting",
    )
    assert forced["result"]["retrained"] is True
    assert forced["result"]["algorithm"] == "gradient_boosting"
    assert forced["result"]["n_production_rows"] > 0
