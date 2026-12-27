"""The tune job end to end: search, MLflow trial runs, registration, gate, switch and errors."""

from __future__ import annotations

from typing import Any

import pytest

from driftwise.core.registry import TAG_JOB_ID, TAG_PARENT_RUN, TAG_RUN_KIND
from tests.conftest import Env

API = "/api/v1"
SMALL = {
    "algorithms": ["random_forest", "logistic_regression"],
    "max_trials": 2,
    "time_budget_s": 120,
    "seed": 3,
}


def launch(env: Env, params: dict[str, Any], **extra: Any) -> Any:
    return env.client.post(
        f"{API}/jobs",
        json={"type": "tune", "model_name": env.model, "params": params, **extra},
        headers=env.auth.editor,
    )


def get_job(env: Env, job_id: int) -> dict[str, Any]:
    return env.client.get(f"{API}/jobs/{job_id}", headers=env.auth.viewer).json()  # type: ignore[no-any-return]


def test_tunes_registers_the_best_and_runs_the_gate(env: Env) -> None:
    r = launch(env, SMALL)
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["type"] == "tune"
    assert job["params"]["search"] == "grid"  # defaults applied
    env.run_jobs()
    job = get_job(env, job["id"])
    assert job["status"] == "succeeded", job["logs"]
    result, tuning = job["result"], job["result"]["tuning"]

    # Every trial is listed, ranked, and logged as a nested MLflow run of the job.
    trials = tuning["trials"]
    assert len(trials) == tuning["n_trials"] == 4
    assert [t["algorithm"] for t in trials] == [
        "random_forest",
        "logistic_regression",
        "random_forest",
        "logistic_regression",
    ]
    assert trials[0]["hyperparams"] == {}
    assert trials[1]["hyperparams"] == {}
    assert all(t["status"] == "ok" and t["run_id"] for t in trials)
    assert sorted(t["rank"] for t in trials) == [1, 2, 3, 4]
    best = next(t for t in trials if t["index"] == tuning["best_index"])
    assert best["rank"] == 1
    assert best["eligible"]
    assert tuning["running"] is False
    assert tuning["metric"] == "accuracy"
    assert tuning["n_fit_rows"] + tuning["n_validation_rows"] == result["n_train"]

    registry = env.ctx.registry
    parent = registry.get_run(tuning["parent_run_id"])
    assert parent.tags[TAG_RUN_KIND] == "tuning"
    assert parent.tags[TAG_JOB_ID] == str(job["id"])
    assert parent.tags["driftwise.best_run_id"] == best["run_id"]
    assert parent.status == "FINISHED"
    child = registry.get_run(best["run_id"])
    assert child.tags[TAG_PARENT_RUN] == parent.run_id
    assert child.tags[TAG_RUN_KIND] == "tuning_trial"
    assert child.params["algorithm"] == best["algorithm"]
    assert child.metrics["val_accuracy"] == pytest.approx(best["metrics"]["accuracy"], abs=1e-6)

    # The winner was trained, registered and judged by the normal gate.
    assert result["algorithm"] == best["algorithm"]
    assert result["decision"]["reason"] in {"beats_champion", "did_not_beat_champion"}
    version = env.client.get(
        f"{API}/models/{env.model}/versions/{result['version']}", headers=env.auth.viewer
    ).json()
    assert version["tags"]["driftwise.tuning_run_id"] == parent.run_id
    assert version["tags"][TAG_JOB_ID] == str(job["id"])
    assert version["algorithm"] == best["algorithm"]
    assert job["data_checks"]["status"] == "passed"
    assert "Trial 4/4" in job["logs"]


def test_same_seed_same_trials(env: Env) -> None:
    params = {**SMALL, "algorithms": ["logistic_regression"], "max_trials": 3, "search": "random"}
    ids = [launch(env, params).json()["id"] for _ in range(2)]
    env.run_jobs()
    first, second = (get_job(env, i)["result"]["tuning"] for i in ids)
    strip = [
        [(t["algorithm"], t["hyperparams"], t["metrics"], t["rank"]) for t in tuning["trials"]]
        for tuning in (first, second)
    ]
    assert strip[0] == strip[1]
    assert first["best_index"] == second["best_index"]


def test_budget_stops_new_trials(env: Env, monkeypatch: Any) -> None:
    from driftwise.core import tuning

    ticks = iter(range(0, 10_000, 7))  # every look at the clock is 7 "seconds" later
    monkeypatch.setattr(tuning.time, "monotonic", lambda: float(next(ticks)))
    job_id = launch(env, {**SMALL, "max_trials": 5, "time_budget_s": 10}).json()["id"]
    env.run_jobs()
    job = get_job(env, job_id)
    assert job["status"] == "succeeded", job["logs"]
    tuning_result = job["result"]["tuning"]
    assert tuning_result["budget_exhausted"] is True
    statuses = [t["status"] for t in tuning_result["trials"]]
    assert statuses[0] == "ok"
    assert "skipped" in statuses
    assert tuning_result["n_skipped"] == statuses.count("skipped")


def test_invalid_params_and_switch(env: Env) -> None:
    for params in (
        {"max_trials": 0},
        {"max_trials": 21},
        {"time_budget_s": 5},
        {"algorithms": []},
        {"algorithms": ["svm"]},
        {"search": "bayes"},
    ):
        r = launch(env, params)
        assert (r.status_code, r.json()["error"]["code"]) == (422, "invalid_params"), params
    defaults = launch(env, {})  # every default is valid
    assert defaults.status_code == 201
    assert defaults.json()["params"] == {
        "algorithms": ["random_forest", "gradient_boosting", "logistic_regression"],
        "search": "grid",
        "max_trials": 4,
        "time_budget_s": 300,
        "seed": 42,
    }
    env.client.post(f"{API}/jobs/{defaults.json()['id']}/cancel", headers=env.auth.editor)

    url = f"{API}/system/features/tuning"
    env.client.patch(url, json={"enabled": False}, headers=env.auth.admin)
    try:
        r = launch(env, SMALL)
        assert (r.status_code, r.json()["error"]["code"]) == (403, "feature_disabled")
        # A job queued before the switch went off fails with a clear reason.
        env.client.patch(url, json={"enabled": True}, headers=env.auth.admin)
        job_id = launch(env, SMALL).json()["id"]
        env.client.patch(url, json={"enabled": False}, headers=env.auth.admin)
        env.run_jobs()
        job = get_job(env, job_id)
        assert job["status"] == "failed"
        assert "switched off" in job["error"]
    finally:
        env.client.patch(url, json={"enabled": True}, headers=env.auth.admin)


def test_viewers_cannot_tune(env: Env) -> None:
    r = env.client.post(
        f"{API}/jobs",
        json={"type": "tune", "model_name": env.model, "params": SMALL},
        headers=env.auth.viewer,
    )
    assert r.status_code == 403
