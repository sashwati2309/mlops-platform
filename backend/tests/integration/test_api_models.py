"""Models & versions endpoints (SPEC 7.4) against the real core and a temp MLflow store."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from tests.conftest import Env, create_trained_model

API = "/api/v1"
IRIS_ROW = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def test_list_and_detail(env: Env) -> None:
    c, h = env.client, env.auth.viewer
    models = c.get(f"{API}/models", headers=h).json()
    summary = next(m for m in models if m["name"] == env.model)
    assert summary["dataset"] == "iris"
    assert summary["n_features"] == 4
    assert summary["class_names"] == ["setosa", "versicolor", "virginica"]
    assert summary["champion"]["version"] == 1
    assert summary["champion"]["algorithm"] == "random_forest"
    assert summary["champion"]["metrics"]["accuracy"] > 0.8
    assert summary["drift_status"] == "unknown"
    assert summary["n_versions"] == 1

    detail = c.get(f"{API}/models/{env.model}", headers=h).json()
    assert [f["name"] for f in detail["schema"]["features"]][:2] == ["sepal_length", "sepal_width"]
    assert detail["schema"]["features"][0]["unit"] == "cm"
    assert detail["policy"]["auto_retrain"] is True
    assert detail["reference_dataset_id"] is not None
    assert c.get(f"{API}/models/nope", headers=h).status_code == 404


def test_versions_and_version_detail(env: Env) -> None:
    c, h = env.client, env.auth.viewer
    versions = c.get(f"{API}/models/{env.model}/versions", headers=h).json()
    assert versions[0]["version"] == 1
    assert versions[0]["aliases"] == ["champion"]
    assert versions[0]["status"] == "champion"
    assert versions[0]["trigger"] == "manual"
    assert versions[0]["n_train"] > 0
    assert versions[0]["n_production_rows"] == 0
    assert versions[0]["promoted_at"] is not None
    detail = c.get(f"{API}/models/{env.model}/versions/1", headers=h).json()
    assert len(detail["confusion_matrix"]) == 3
    assert abs(sum(detail["feature_importance"].values()) - 1) < 1e-6
    assert detail["class_names"] == ["setosa", "versicolor", "virginica"]
    missing = c.get(f"{API}/models/{env.model}/versions/99", headers=h)
    assert missing.status_code == 404
    compare = c.get(f"{API}/models/{env.model}/compare?versions=1", headers=h).json()
    assert [v["version"] for v in compare["versions"]] == [1]
    bad = c.get(f"{API}/models/{env.model}/compare?versions=a,b", headers=h)
    assert bad.status_code == 422


def test_patch_model(env: Env) -> None:
    c = env.client
    r = c.patch(
        f"{API}/models/{env.model}", json={"description": "Updated"}, headers=env.auth.editor
    )
    assert r.json()["description"] == "Updated"
    assert (
        c.patch(
            f"{API}/models/{env.model}", json={"description": "x"}, headers=env.auth.viewer
        ).status_code
        == 403
    )


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"name": "Bad Name", "display_name": "x", "dataset": "iris"}, 422, "validation_error"),
        ({"name": "ok-name", "display_name": "x", "dataset": "mnist"}, 422, "invalid_dataset"),
        ({"name": "ok-name", "display_name": "x", "dataset": "dataset:999"}, 404, "not_found"),
        (
            {"name": "ok-name", "display_name": "x", "dataset": "dataset:abc"},
            422,
            "invalid_dataset",
        ),
    ],
)
def test_create_model_errors(env: Env, body: dict[str, str], status: int, code: str) -> None:
    r = env.client.post(f"{API}/models", json=body, headers=env.auth.editor)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code


def test_create_duplicate_and_rbac(env: Env) -> None:
    body = {"name": env.model, "display_name": "dup", "dataset": "iris"}
    r = env.client.post(f"{API}/models", json=body, headers=env.auth.editor)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "model_exists"
    assert env.client.post(f"{API}/models", json=body, headers=env.auth.viewer).status_code == 403


def test_create_without_training_has_no_champion(client: Any, auth: Any, model_name: str) -> None:
    r = client.post(
        f"{API}/models",
        json={"name": model_name, "display_name": "Wine", "dataset": "wine", "train_now": False},
        headers=auth.editor,
    )
    assert r.status_code == 201
    assert r.json()["initial_job_id"] is None
    assert r.json()["champion"] is None
    assert r.json()["latest_version"] is None
    p = client.post(
        f"{API}/models/{model_name}/predict", json={"instances": [{"x": 1}]}, headers=auth.editor
    )
    assert p.status_code == 409
    assert p.json()["error"]["code"] == "no_champion"
    assert client.get(f"{API}/models/{model_name}/versions", headers=auth.viewer).json() == []


def test_promote_reject_and_rollback(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    # A weak candidate is rejected by the gate.
    job = client.post(
        f"{API}/jobs",
        json={
            "type": "train",
            "model_name": model_name,
            "params": {"algorithm": "logistic_regression", "hyperparams": {"C": 0.001}},
        },
        headers=auth.editor,
    ).json()
    run_jobs()
    result = client.get(f"{API}/jobs/{job['id']}", headers=auth.viewer).json()["result"]
    assert result["version"] == 2
    assert result["promoted"] is False
    assert result["decision"]["reason"] == "did_not_beat_champion"
    assert result["champion_metrics_source"] == "holdout"
    versions = client.get(f"{API}/models/{model_name}/versions", headers=auth.viewer).json()
    assert versions[0]["status"] == "rejected"

    # Manual promotion overrides the gate; rollback returns to v1.
    r = client.post(
        f"{API}/models/{model_name}/versions/2/promote",
        json={"reason": "demo"},
        headers=auth.editor,
    )
    assert r.status_code == 200, r.text
    assert "champion" in r.json()["aliases"]
    assert (
        client.post(
            f"{API}/models/{model_name}/versions/2/promote", headers=auth.viewer
        ).status_code
        == 403
    )
    r = client.post(f"{API}/models/{model_name}/rollback", json={}, headers=auth.editor)
    assert r.status_code == 200
    assert r.json()["version"] == 1
    summary = client.get(f"{API}/models/{model_name}", headers=auth.viewer).json()
    assert summary["champion"]["version"] == 1
    types = [
        e["type"]
        for e in client.get(f"{API}/events?model={model_name}", headers=auth.viewer).json()["items"]
    ]
    for expected in (
        "model.created",
        "model.trained",
        "model.rejected",
        "model.promoted",
        "model.rolled_back",
    ):
        assert expected in types
    r = client.post(f"{API}/models/{model_name}/rollback", json={"version": 7}, headers=auth.editor)
    assert r.status_code == 404


def test_rollback_without_previous(client: Any, auth: Any, run_jobs: Any, model_name: str) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    r = client.post(f"{API}/models/{model_name}/rollback", headers=auth.editor)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "no_previous_version"


def test_policy_endpoints(env: Env) -> None:
    c = env.client
    policy = c.get(f"{API}/models/{env.model}/policy", headers=env.auth.viewer).json()
    assert policy["model_name"] == env.model
    r = c.put(
        f"{API}/models/{env.model}/policy",
        json={"window_hours": 12, "promotion_metric": "f1_macro"},
        headers=env.auth.editor,
    )
    assert r.status_code == 200
    assert r.json()["window_hours"] == 12
    assert r.json()["updated_by"] == "editor@driftwise.dev"
    bad = c.put(
        f"{API}/models/{env.model}/policy", json={"window_hours": 0}, headers=env.auth.editor
    )
    assert bad.status_code == 422
    bad = c.put(
        f"{API}/models/{env.model}/policy",
        json={"promotion_metric": "nope"},
        headers=env.auth.editor,
    )
    assert bad.status_code == 422
    assert (
        c.put(f"{API}/models/{env.model}/policy", json={}, headers=env.auth.viewer).status_code
        == 403
    )
    c.put(
        f"{API}/models/{env.model}/policy",
        json={"window_hours": 24, "promotion_metric": "accuracy"},
        headers=env.auth.editor,
    )


def test_experiments_and_runs(env: Env) -> None:
    c, h = env.client, env.auth.viewer
    experiments = c.get(f"{API}/experiments", headers=h).json()
    exp = next(e for e in experiments if e["name"] == f"driftwise/{env.model}")
    assert exp["n_runs"] >= 1
    runs = c.get(f"{API}/runs?model={env.model}", headers=h).json()
    assert runs[0]["model_name"] == env.model
    assert runs[0]["model_version"] == 1
    assert runs[0]["metrics"]["accuracy"] > 0
    assert runs[0]["experiment_name"] == f"driftwise/{env.model}"
    by_exp = c.get(f"{API}/runs?experiment_id={exp['id']}", headers=h).json()
    assert {r["run_id"] for r in by_exp} == {r["run_id"] for r in runs}
    detail = c.get(f"{API}/runs/{runs[0]['run_id']}", headers=h).json()
    assert "accuracy" in detail["metric_history"]
    assert any(a.endswith("confusion_matrix.json") for a in detail["artifacts"])
    assert c.get(f"{API}/runs/does-not-exist", headers=h).status_code == 404
    assert c.get(f"{API}/runs?experiment_id=999999", headers=h).status_code == 404
    assert c.get(f"{API}/runs?model=nope", headers=h).status_code == 404


def test_concurrent_promotions_keep_one_champion_and_a_consistent_trail(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    """R-03: racing promote calls end with one champion and an unbroken v_a -> v_b event chain."""
    import threading

    create_trained_model(client, auth.editor, run_jobs, model_name)
    for _ in range(2):  # v2 and v3 as plain candidates
        client.post(
            f"{API}/jobs",
            json={"type": "train", "model_name": model_name, "params": {"auto_promote": False}},
            headers=auth.editor,
        )
    run_jobs()
    headers = auth.editor
    start = threading.Barrier(8)
    codes: list[int] = []

    def promote(version: int) -> None:
        start.wait()
        response = client.post(
            f"{API}/models/{model_name}/versions/{version}/promote", headers=headers
        )
        codes.append(response.status_code)

    threads = [threading.Thread(target=promote, args=(3 - i % 3,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert codes == [200] * 8
    versions = client.get(f"{API}/models/{model_name}/versions", headers=auth.viewer).json()
    champions = [v["version"] for v in versions if v["status"] == "champion"]
    holders = [v["version"] for v in versions if "champion" in v["aliases"]]
    assert len(champions) == 1
    assert champions == holders
    promoted = client.get(
        f"{API}/events?model={model_name}&type=model.promoted&limit=100", headers=auth.viewer
    ).json()["items"][::-1]
    chain = [(e["payload"]["previous_version"], e["payload"]["version"]) for e in promoted]
    for (_, before), (after_previous, _) in itertools.pairwise(chain):
        assert after_previous == before
    assert chain[-1][1] == champions[0]


def test_guardrail_policy_and_decisions(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    """R-09: guardrails are part of the policy and of every gate decision against a champion."""
    create_trained_model(client, auth.editor, run_jobs, model_name)
    policy = client.get(f"{API}/models/{model_name}/policy", headers=auth.viewer).json()
    assert policy["guardrail_metrics"] == ["log_loss", "roc_auc_ovr"]
    assert policy["guardrail_tolerance"] == 0.05
    for bad in (
        {"guardrail_metrics": ["nope"]},
        {"guardrail_metrics": ["log_loss", "log_loss"]},
        {"guardrail_tolerance": 2},
        {"guardrail_tolerance": -0.1},
    ):
        r = client.put(f"{API}/models/{model_name}/policy", json=bad, headers=auth.editor)
        assert r.status_code == 422, (bad, r.text)
    # a zero-tolerance log-loss guardrail: any calibration regression blocks promotion
    r = client.put(
        f"{API}/models/{model_name}/policy",
        json={"guardrail_metrics": ["log_loss"], "guardrail_tolerance": 0.0},
        headers=auth.editor,
    )
    assert r.status_code == 200, r.text
    assert r.json()["guardrail_metrics"] == ["log_loss"]
    job = client.post(
        f"{API}/jobs",
        json={"type": "train", "model_name": model_name, "params": {"seed": 7}},
        headers=auth.editor,
    ).json()
    run_jobs()
    decision = client.get(f"{API}/jobs/{job['id']}", headers=auth.viewer).json()["result"][
        "decision"
    ]
    assert [g["metric"] for g in decision["guardrails"]] == ["log_loss"]
    guard = decision["guardrails"][0]
    assert set(guard) == {"metric", "candidate", "champion", "tolerance", "passed"}
    assert guard["passed"] is (guard["candidate"] <= guard["champion"] + 1e-9)
    if decision["reason"] == "guardrail_failed":
        assert decision["promote"] is False
    # an empty list switches guardrails off
    r = client.put(
        f"{API}/models/{model_name}/policy", json={"guardrail_metrics": []}, headers=auth.editor
    )
    assert r.json()["guardrail_metrics"] == []
    events = client.get(
        f"{API}/events?model={model_name}&type=policy.updated", headers=auth.viewer
    ).json()["items"]
    assert events[0]["title"] == f"Automation policy updated for {model_name.title()}"
