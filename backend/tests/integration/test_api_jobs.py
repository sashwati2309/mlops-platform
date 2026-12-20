"""Jobs endpoints (SPEC 7.6)."""

from __future__ import annotations

from typing import Any

from tests.conftest import Env

API = "/api/v1"


def test_create_list_get_cancel(env: Env) -> None:
    c = env.client
    r = c.post(
        f"{API}/jobs",
        json={
            "type": "simulate_traffic",
            "model_name": env.model,
            "params": {"n": 20, "drift": 0.3},
        },
        headers=env.auth.editor,
    )
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["status"] == "queued"
    assert job["trigger"] == "manual"
    assert job["created_by"] == "editor@driftwise.dev"
    assert job["params"]["label_fraction"] == 0.5  # defaults applied
    listed = c.get(
        f"{API}/jobs?status=queued&type=simulate_traffic&model={env.model}", headers=env.auth.viewer
    ).json()
    assert listed["total"] >= 1
    assert listed["items"][0]["id"] == job["id"]
    cancelled = c.post(f"{API}/jobs/{job['id']}/cancel", headers=env.auth.editor).json()
    assert cancelled["status"] == "cancelled"
    again = c.post(f"{API}/jobs/{job['id']}/cancel", headers=env.auth.editor)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "job_finished"
    assert c.get(f"{API}/jobs/99999", headers=env.auth.viewer).status_code == 404
    page = c.get(f"{API}/jobs?limit=1&offset=0", headers=env.auth.viewer).json()
    assert len(page["items"]) == 1
    assert page["total"] >= 2


def test_create_job_validation(env: Env) -> None:
    c, h = env.client, env.auth.editor
    bad_params = c.post(
        f"{API}/jobs",
        json={"type": "simulate_traffic", "model_name": env.model, "params": {"n": -1}},
        headers=h,
    )
    assert bad_params.status_code == 422
    assert bad_params.json()["error"]["code"] == "invalid_params"
    unknown_feature = c.post(
        f"{API}/jobs",
        json={
            "type": "simulate_traffic",
            "model_name": env.model,
            "params": {"drift_features": ["nope"]},
        },
        headers=h,
    )
    assert unknown_feature.json()["error"]["details"]["unknown"] == ["nope"]
    no_model = c.post(f"{API}/jobs", json={"type": "train"}, headers=h)
    assert no_model.status_code == 422
    missing_model = c.post(f"{API}/jobs", json={"type": "train", "model_name": "ghost"}, headers=h)
    assert missing_model.status_code == 404
    bad_type = c.post(f"{API}/jobs", json={"type": "nap", "model_name": env.model}, headers=h)
    assert bad_type.status_code == 422
    assert (
        c.post(
            f"{API}/jobs", json={"type": "train", "model_name": env.model}, headers=env.auth.viewer
        ).status_code
        == 403
    )


def test_seed_job_requires_admin(env: Env) -> None:
    c = env.client
    r = c.post(f"{API}/jobs", json={"type": "seed_demo"}, headers=env.auth.editor)
    assert r.status_code == 403
    r = c.post(f"{API}/jobs", json={"type": "seed_demo"}, headers=env.auth.admin)
    assert r.status_code == 201
    assert r.json()["model_name"] is None
    c.post(f"{API}/jobs/{r.json()['id']}/cancel", headers=env.auth.admin)


def test_api_key_jobs_have_api_trigger(env: Env) -> None:
    key = env.client.post(f"{API}/api-keys", json={"name": "ci"}, headers=env.auth.editor).json()[
        "key"
    ]
    r = env.client.post(
        f"{API}/models/{env.model}/drift/check",
        json={"min_samples": 10},
        headers={"X-API-Key": key},
    )
    assert r.status_code == 201
    assert r.json()["trigger"] == "api"
    assert r.json()["params"] == {"min_samples": 10}
    env.run_jobs()
    done: dict[str, Any] = env.client.get(
        f"{API}/jobs/{r.json()['id']}", headers=env.auth.viewer
    ).json()
    assert done["status"] == "succeeded"
    assert done["duration_s"] is not None
