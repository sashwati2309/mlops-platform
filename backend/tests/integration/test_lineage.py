"""Lineage: dataset → job → run → version → predictions → drift reports → retrain."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tests.conftest import Auth, create_trained_model

API = "/api/v1"


def job(client: Any, auth: Auth, run_jobs: Callable[[], int], **body: Any) -> dict[str, Any]:
    r = client.post(f"{API}/jobs", json=body, headers=auth.editor)
    assert r.status_code == 201, r.text
    run_jobs()
    done = client.get(f"{API}/jobs/{r.json()['id']}", headers=auth.viewer).json()
    assert done["status"] == "succeeded", done["logs"]
    return done  # type: ignore[no-any-return]


def lineage(client: Any, auth: Auth, model: str, version: int | None = None) -> Any:
    query = f"?version={version}" if version is not None else ""
    return client.get(f"{API}/models/{model}/lineage{query}", headers=auth.viewer)


def by_id(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {n["id"]: n for n in graph["nodes"]}


def edges(graph: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {(e["source"], e["target"], e["kind"]) for e in graph["edges"]}


def test_traces_versions_from_data_to_drift_and_retrain(
    client: Any, auth: Auth, run_jobs: Callable[[], int], model_name: str
) -> None:
    m = create_trained_model(client, auth.editor, run_jobs, model_name)
    first_job = client.get(f"{API}/jobs?model={m}", headers=auth.viewer).json()["items"][0]
    job(
        client,
        auth,
        run_jobs,
        type="simulate_traffic",
        model_name=m,
        params={"n": 120, "drift": 0.8, "label_fraction": 1.0, "seed": 4},
    )
    check = job(
        client, auth, run_jobs, type="drift_check", model_name=m, params={"min_samples": 20}
    )
    report_id = check["result"]["report_id"]
    retrain = job(
        client,
        auth,
        run_jobs,
        type="retrain_pipeline",
        model_name=m,
        params={"force": True, "drift_report_id": report_id},
    )
    v2 = retrain["result"]["version"]
    detail = client.get(f"{API}/models/{m}", headers=auth.viewer).json()
    reference_id = detail["reference_dataset_id"]
    run_v1 = client.get(f"{API}/models/{m}/versions/1", headers=auth.viewer).json()["run_id"]

    # Version 1: data → job → run → version → predictions → drift report → retrain job.
    r = lineage(client, auth, m, 1)
    assert r.status_code == 200, r.text
    g = r.json()
    assert (g["model_name"], g["version"], g["truncated"]) == (m, 1, False)
    nodes = by_id(g)
    assert nodes[f"dataset:{reference_id}"]["link"] == f"/datasets/{reference_id}"
    last_check = client.get(f"{API}/datasets/{reference_id}", headers=auth.viewer).json()["checks"]
    assert last_check["status"] == "warning"  # the drifted rows of the retrain lie out of range
    assert nodes[f"dataset:{reference_id}"]["status"] == "warning"
    assert nodes[f"job:{first_job['id']}"]["link"] == f"/jobs/{first_job['id']}"
    assert nodes[f"job:{first_job['id']}"]["details"]["data_checks"] == "passed"
    assert nodes[f"run:{run_v1}"]["link"] == f"/runs/{run_v1}"
    assert nodes["version:1"]["link"] == f"/models/{m}/versions/1"
    assert nodes["version:1"]["status"] in {"champion", "archived"}
    assert nodes["predictions:1"]["details"]["count"] == 120
    assert nodes["predictions:1"]["details"]["labelled"] == 120
    assert nodes[f"drift_report:{report_id}"]["status"] == "drift"
    assert nodes[f"drift_report:{report_id}"]["link"] == f"/monitoring/reports/{report_id}"
    assert {
        (f"dataset:{reference_id}", f"job:{first_job['id']}", "trained"),
        (f"job:{first_job['id']}", f"run:{run_v1}", "logged"),
        (f"run:{run_v1}", "version:1", "registered"),
        ("version:1", "predictions:1", "served"),
        ("predictions:1", f"drift_report:{report_id}", "checked"),
    } <= edges(g)
    assert all(n["timestamp"] for n in g["nodes"])

    # Version 2 was trained on the reference plus labelled production rows, after the report.
    g2 = lineage(client, auth, m, v2).json()
    nodes2 = by_id(g2)
    assert nodes2[f"feedback:{v2}"]["details"]["rows"] > 0
    retrain_node = f"job:{retrain['id']}"
    assert nodes2[retrain_node]["details"]["type"] == "retrain_pipeline"
    assert {
        (f"feedback:{v2}", retrain_node, "trained"),
        (f"dataset:{reference_id}", retrain_node, "trained"),
        (f"drift_report:{report_id}", retrain_node, "triggered"),
    } <= edges(g2)
    assert f"predictions:{v2}" not in nodes2  # it has served nothing yet

    # The model's graph holds both versions, joined through the report and the retrain.
    whole = lineage(client, auth, m).json()
    assert whole["version"] is None
    assert {"version:1", f"version:{v2}"} <= set(by_id(whole))
    assert (f"drift_report:{report_id}", retrain_node, "triggered") in edges(whole)
    ids = [n["id"] for n in whole["nodes"]]
    assert len(ids) == len(set(ids))  # the shared dataset appears once
    for e in whole["edges"]:
        assert e["source"] in ids
        assert e["target"] in ids


def test_unknown_version_and_switched_off(
    client: Any, auth: Auth, run_jobs: Callable[[], int], model_name: str
) -> None:
    m = create_trained_model(client, auth.editor, run_jobs, model_name)
    assert lineage(client, auth, m, 99).status_code == 404
    assert lineage(client, auth, "no-such-model").status_code == 404
    assert lineage(client, auth, m, 0).status_code == 422
    client.patch(f"{API}/system/features/lineage", json={"enabled": False}, headers=auth.admin)
    r = lineage(client, auth, m, 1)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "feature_disabled")


def test_versions_of_tune_jobs_link_to_their_job(
    client: Any, auth: Auth, run_jobs: Callable[[], int], model_name: str
) -> None:
    m = create_trained_model(client, auth.editor, run_jobs, model_name)
    tuned = job(
        client,
        auth,
        run_jobs,
        type="tune",
        model_name=m,
        params={"algorithms": ["logistic_regression"], "max_trials": 2},
    )
    version = tuned["result"]["version"]
    nodes = by_id(lineage(client, auth, m, version).json())
    assert nodes[f"job:{tuned['id']}"]["label"] == f"Tuning job #{tuned['id']}"
    # The model card finds the tune job too.
    card = client.get(f"{API}/models/{m}/versions/{version}/card", headers=auth.viewer).json()
    assert card["training"]["job_id"] == tuned["id"]
