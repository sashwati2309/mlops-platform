"""Monitoring endpoints and drift checks (SPEC 7.8)."""

from __future__ import annotations

from typing import Any

from tests.conftest import create_trained_model

API = "/api/v1"


def simulate(client: Any, auth: Any, run_jobs: Any, model: str, **params: Any) -> dict[str, Any]:
    job = client.post(
        f"{API}/jobs",
        json={"type": "simulate_traffic", "model_name": model, "params": params},
        headers=auth.editor,
    )
    assert job.status_code == 201, job.text
    run_jobs()
    body = client.get(f"{API}/jobs/{job.json()['id']}", headers=auth.viewer).json()
    assert body["status"] == "succeeded", body["logs"]
    return body["result"]


def check(client: Any, auth: Any, run_jobs: Any, model: str, **params: Any) -> dict[str, Any]:
    r = client.post(f"{API}/models/{model}/drift/check", json=params, headers=auth.editor)
    assert r.status_code == 201, r.text
    assert r.json()["type"] == "drift_check"
    run_jobs()
    job = client.get(f"{API}/jobs/{r.json()['id']}", headers=auth.viewer).json()
    assert job["status"] == "succeeded", job["logs"]
    return job["result"]


def test_drift_lifecycle(client: Any, auth: Any, run_jobs: Any, model_name: str) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    client.put(
        f"{API}/models/{model_name}/policy", json={"auto_retrain": False}, headers=auth.editor
    )

    skipped = check(client, auth, run_jobs, model_name)
    assert skipped["skipped"] is True
    assert skipped["reason"] == "insufficient_samples"

    simulate(client, auth, run_jobs, model_name, n=150, drift=0.0, seed=1)
    healthy = check(client, auth, run_jobs, model_name, min_samples=50)
    assert healthy["dataset_drift"] is False

    result = simulate(
        client,
        auth,
        run_jobs,
        model_name,
        n=300,
        drift=0.9,
        seed=2,
        drift_features=["petal_length", "petal_width", "sepal_length"],
    )
    assert result["n"] == 300
    drifted = check(client, auth, run_jobs, model_name, window_hours=1, min_samples=50)
    assert drifted["dataset_drift"] is True
    assert drifted["retrain_job_id"] is None  # auto_retrain off

    reports = client.get(f"{API}/models/{model_name}/drift/reports", headers=auth.viewer).json()
    assert len(reports) == 2
    detail = client.get(f"{API}/drift/reports/{reports[0]['id']}", headers=auth.viewer).json()
    assert detail["dataset_drift"] is True
    assert len(detail["features"]) == 4
    feature = next(f for f in detail["features"] if f["feature"] == "petal_length")
    assert feature["drifted"] is True
    assert set(feature["histogram"]) >= {"bin_edges", "reference", "current"}
    assert detail["prediction_drift"] is not None
    assert detail["thresholds"]["psi"] == 0.2
    assert detail["job_id"] is not None

    timeline = client.get(
        f"{API}/models/{model_name}/drift/timeline?days=1", headers=auth.viewer
    ).json()
    assert len(timeline) == 2
    assert set(timeline[-1]["features"]) == {
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    }
    summary = client.get(f"{API}/monitoring/summary", headers=auth.viewer).json()
    entry = next(s for s in summary if s["model_name"] == model_name)
    assert entry["drift_status"] == "drifting"
    model = client.get(f"{API}/models/{model_name}", headers=auth.viewer).json()
    assert model["drift_status"] == "drifting"
    assert model["live_accuracy"] is not None

    events = client.get(f"{API}/events?model={model_name}&type=drift.", headers=auth.viewer).json()[
        "items"
    ]
    assert [e["type"] for e in events] == ["drift.detected"]

    assert client.get(f"{API}/drift/reports/999999", headers=auth.viewer).status_code == 404
    assert (
        client.post(f"{API}/models/{model_name}/drift/check", headers=auth.viewer).status_code
        == 403
    )
    metrics = client.get("/metrics").text
    assert f'driftwise_drift_share{{model="{model_name}"}}' in metrics
