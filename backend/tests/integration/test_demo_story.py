"""The demo story (X-05): simulated drift, a drift check and the normal retrain, as four steps."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import func, select

from driftwise.db.base import utcnow
from driftwise.db.models import DriftReport, Job, Prediction
from driftwise.services import demo_story
from tests.conftest import Env, create_trained_model

API = "/api/v1"


def url(model: str) -> str:
    return f"{API}/models/{model}/demo-story"


def error(response: Any) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def states(story: dict[str, Any]) -> list[str]:
    return [s["state"] for s in story["steps"]]


def test_one_click_runs_detection_retraining_and_approval(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    none = client.get(url(model_name), headers=auth.viewer)
    assert (none.status_code, none.json()) == (200, None)  # no story yet is not an error

    r = client.post(url(model_name), json={"seed": 7}, headers=auth.editor)
    assert r.status_code == 202, r.text
    story = r.json()
    assert story["simulated"] is True
    assert story["status"] == "running"
    assert [s["key"] for s in story["steps"]] == ["traffic", "check", "retrain", "gate"]
    assert states(story) == ["waiting"] * 4
    assert story["params"] == {"n": 600, "drift": 0.7, "drift_features": [], "retrain": True}
    assert story["cooldown_s"] > 0

    run_jobs()  # the story, then the retrain it led to
    story = client.get(url(model_name), headers=auth.viewer).json()
    assert story["status"] == "finished", story
    assert states(story) == ["done"] * 4, story["steps"]
    job = client.get(f"{API}/jobs/{story['job_id']}", headers=auth.viewer).json()
    assert (job["type"], job["status"], job["trigger"]) == ("demo_story", "succeeded", "manual")
    assert job["result"]["retrain_reason"] == "policy"
    assert "Step 2 of 4" in job["logs"]

    # The check covered exactly the simulated traffic, and says that it was simulated.
    report = client.get(f"{API}/drift/reports/{story['report_id']}", headers=auth.viewer).json()
    assert report["simulated"] is True
    assert report["dataset_drift"] is True
    assert report["n_current"] == 600
    with client.app.state.ctx.db.session() as s:
        sources = dict(
            s.execute(
                select(Prediction.source, func.count())
                .where(Prediction.model_name == model_name)
                .group_by(Prediction.source)
            ).all()
        )
    assert sources == {"simulator": 600}

    # The normal loop retrained, and the approval gate promoted the winner.
    retrain = client.get(f"{API}/jobs/{story['retrain_job_id']}", headers=auth.viewer).json()
    assert (retrain["type"], retrain["trigger"]) == ("retrain_pipeline", "drift")
    assert story["promoted"] is True, retrain["result"]["decision"]
    assert story["new_version"] == 2
    assert "now serves the traffic" in story["steps"][3]["detail"]

    events = client.get(f"{API}/events?model={model_name}", headers=auth.viewer).json()
    titles = {e["type"]: e["title"] for e in events["items"]}
    assert titles["demo.started"].startswith("Simulated drift started")
    assert titles["drift.detected"].endswith("(simulated)")
    assert titles["retrain.triggered"].endswith("(simulated drift)")


def test_the_story_retrains_when_the_policy_would_not(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    client.app.state.ctx.settings.demo_story_cooldown_seconds = 0
    r = client.put(
        f"{API}/models/{model_name}/policy", json={"auto_retrain": False}, headers=auth.editor
    )
    assert r.status_code == 200, r.text

    declined = client.post(url(model_name), json={"retrain": False, "seed": 3}, headers=auth.editor)
    assert declined.status_code == 202, declined.text
    run_jobs()
    story = client.get(url(model_name), headers=auth.viewer).json()
    assert states(story) == ["done", "done", "skipped", "skipped"], story["steps"]
    assert story["retrain_job_id"] is None
    assert "asked not to" in story["steps"][2]["detail"]

    r = client.post(url(model_name), json={"seed": 4}, headers=auth.editor)
    assert r.status_code == 202, r.text
    run_jobs()
    story = client.get(url(model_name), headers=auth.viewer).json()
    assert states(story) == ["done"] * 4, story["steps"]
    assert "auto-retrain is off" in story["steps"][2]["detail"]
    retrain = client.get(f"{API}/jobs/{story['retrain_job_id']}", headers=auth.viewer).json()
    assert retrain["trigger"] == "manual"
    assert retrain["params"]["demo_story_job_id"] == story["job_id"]


def test_one_at_a_time_and_a_cooldown(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env.ctx.settings, "demo_story_cooldown_seconds", 300)
    first = env.client.post(url(env.model), json={"n": 60}, headers=env.auth.editor)
    assert first.status_code == 202, first.text
    again = env.client.post(url(env.model), json={}, headers=env.auth.editor)
    assert error(again) == (409, "demo_story_running")
    assert again.json()["error"]["details"]["job_id"] == first.json()["job_id"]

    env.run_jobs()
    wait = env.client.post(url(env.model), json={}, headers=env.auth.editor)
    assert error(wait) == (429, "demo_story_cooldown")
    assert 0 < int(wait.headers["Retry-After"]) <= 300

    # The wait counts from the previous story, and 0 switches it off.
    with env.ctx.db.session() as s:
        last = s.get(Job, first.json()["job_id"])
        last.created_at = utcnow() - timedelta(seconds=301)
        s.commit()
        assert demo_story.cooldown_left(env.ctx, s, env.model) == 0
    monkeypatch.setattr(env.ctx.settings, "demo_story_cooldown_seconds", 0)
    ok = env.client.post(url(env.model), json={"n": 60}, headers=env.auth.editor)
    assert ok.status_code == 202, ok.text
    env.run_jobs()


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"n": 0}, "validation_error"),
        ({"n": 5001}, "validation_error"),
        ({"drift": 0.05}, "validation_error"),
        ({"drift_features": ["no_such_input"]}, "invalid_params"),
    ],
)
def test_bad_requests_are_refused(env: Env, body: dict[str, Any], code: str) -> None:
    r = env.client.post(url(env.model), json=body, headers=env.auth.editor)
    assert error(r) == (422, code)


def test_only_editors_and_only_while_switched_on(env: Env) -> None:
    assert env.client.post(url(env.model), json={}).status_code == 401
    assert error(env.client.post(url(env.model), json={}, headers=env.auth.viewer))[0] == 403
    assert error(env.client.get(url("nope"), headers=env.auth.viewer)) == (404, "not_found")
    switch = f"{API}/system/features/simulate_drift"
    env.client.patch(switch, json={"enabled": False}, headers=env.auth.admin)
    try:
        for r in (
            env.client.post(url(env.model), json={}, headers=env.auth.editor),
            env.client.get(url(env.model), headers=env.auth.viewer),
        ):
            assert error(r) == (403, "feature_disabled")
    finally:
        env.client.patch(switch, json={"enabled": True}, headers=env.auth.admin)


def test_a_model_without_a_champion_or_archived_is_refused(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    r = client.post(
        f"{API}/models",
        json={"name": model_name, "display_name": "New", "dataset": "iris"},
        headers=auth.editor,
    )
    assert r.status_code == 201, r.text
    assert error(client.post(url(model_name), json={}, headers=auth.editor)) == (
        409,
        "no_champion",
    )
    run_jobs()
    client.post(f"{API}/models/{model_name}/archive", headers=auth.editor)
    assert error(client.post(url(model_name), json={}, headers=auth.editor)) == (
        409,
        "model_archived",
    )
    with client.app.state.ctx.db.session() as s:
        assert s.scalar(select(func.count(DriftReport.id))) == 0
