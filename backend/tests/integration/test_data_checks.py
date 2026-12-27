"""Data checks before training: warn and block policies, dataset checks, policy field, switch."""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

from sqlalchemy import select

from driftwise.db.base import utcnow
from driftwise.db.models import Dataset, Event, MLModel, Prediction
from tests.conftest import Auth, create_trained_model

API = "/api/v1"
GOOD = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def add_feedback(ctx: Any, model: str, rows: list[dict[str, Any]], label: str = "setosa") -> None:
    with ctx.db.session() as s:
        for features in rows:
            s.add(
                Prediction(
                    model_name=model,
                    model_version=1,
                    features=features,
                    prediction=label,
                    class_index=0,
                    label=label,
                    label_at=utcnow(),
                    source="api",
                )
            )
        s.commit()


def train(client: Any, auth: Auth, run_jobs: Callable[[], int], model: str) -> dict[str, Any]:
    r = client.post(
        f"{API}/jobs",
        json={
            "type": "train",
            "model_name": model,
            "params": {"hyperparams": {"n_estimators": 20}},
        },
        headers=auth.editor,
    )
    assert r.status_code == 201, r.text
    run_jobs()
    return client.get(f"{API}/jobs/{r.json()['id']}", headers=auth.viewer).json()  # type: ignore[no-any-return]


def bad_rows() -> list[dict[str, Any]]:
    """40 rows far outside the reference's petal length, 10 of them without a sepal width."""
    return [
        {**GOOD, "petal_length": 40.0, "sepal_width": None if i < 10 else 3.4} for i in range(40)
    ]


def checks_by_key(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["key"]: c for c in report["checks"]}


def test_warn_lets_the_training_go_on(
    client: Any, auth: Auth, ctx: Any, run_jobs: Callable[[], int], model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    first = client.get(f"{API}/jobs?model={model_name}", headers=auth.viewer).json()["items"][0]
    assert first["data_checks"]["status"] == "passed"  # the initial training was checked too
    assert first["data_checks"]["n_production_rows"] == 0

    add_feedback(ctx, model_name, bad_rows())
    job = train(client, auth, run_jobs, model_name)
    assert job["status"] == "succeeded", job["logs"]
    report = job["data_checks"]
    assert (report["status"], report["policy"], report["source"]) == ("warning", "warn", "training")
    n_reference = report["n_reference_rows"]
    assert report["n_production_rows"] == 40
    assert report["n_rows"] == n_reference + 40
    assert report["job_id"] == job["id"]
    by_key = checks_by_key(report)
    assert [i["feature"] for i in by_key["ranges"]["issues"]] == ["petal_length"]
    assert by_key["ranges"]["issues"][0]["value"] == round(40 / (n_reference + 40), 6)
    assert [i["feature"] for i in by_key["missing_values"]["issues"]] == ["sepal_width"]
    assert by_key["types"]["passed"]
    assert by_key["new_categories"]["passed"]
    assert report["summary"] == "2 problems found (missing values, ranges)."
    assert "Data check ranges: 40 value(s) of petal_length" in job["logs"]

    with ctx.db.session() as s:
        event = s.scalars(select(Event).where(Event.type == "data_checks.failed")).one()
        assert (event.severity, event.model_name) == ("warning", model_name)
        reference_id = s.scalar(
            select(MLModel.reference_dataset_id).where(MLModel.name == model_name)
        )
    detail = client.get(f"{API}/datasets/{reference_id}", headers=auth.viewer).json()
    assert detail["checks"]["job_id"] == job["id"]
    assert detail["checks"]["status"] == "warning"


def test_block_fails_the_job_with_a_clear_reason(
    client: Any, auth: Auth, ctx: Any, run_jobs: Callable[[], int], model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    r = client.put(
        f"{API}/models/{model_name}/policy",
        json={"data_check_policy": "block"},
        headers=auth.editor,
    )
    assert r.json()["data_check_policy"] == "block"
    add_feedback(ctx, model_name, bad_rows())
    versions = len(client.get(f"{API}/models/{model_name}/versions", headers=auth.viewer).json())

    job = train(client, auth, run_jobs, model_name)
    assert job["status"] == "failed"
    assert job["error"].startswith("Data checks failed and the policy blocks training: 2 problems")
    assert job["data_checks"]["status"] == "failed"
    after = client.get(f"{API}/models/{model_name}/versions", headers=auth.viewer).json()
    assert len(after) == versions  # nothing was trained or registered

    # Retrain pipelines and tune jobs stop the same way.
    for type_, params in (("retrain_pipeline", {"force": True}), ("tune", {"max_trials": 1})):
        r = client.post(
            f"{API}/jobs",
            json={"type": type_, "model_name": model_name, "params": params},
            headers=auth.editor,
        )
        run_jobs()
        job = client.get(f"{API}/jobs/{r.json()['id']}", headers=auth.viewer).json()
        assert job["status"] == "failed", type_
        assert job["data_checks"]["status"] == "failed", type_


def test_new_classes_and_unknown_labels(
    client: Any, auth: Auth, ctx: Any, run_jobs: Callable[[], int], model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    with ctx.db.session() as s:
        model = s.scalar(select(MLModel).where(MLModel.name == model_name))
        reference = s.get(Dataset, model.reference_dataset_id)
        profile = dict(reference.profile)
        in_reference = profile["target"]["virginica"]
        profile["target"] = {**profile["target"], "virginica": 0}  # as if it had none
        reference.profile = profile
        s.commit()
    add_feedback(ctx, model_name, [GOOD] * 5, label="virginica")
    job = train(client, auth, run_jobs, model_name)
    issues = checks_by_key(job["data_checks"])["new_categories"]["issues"]
    assert [i["message"] for i in issues] == [
        f"{in_reference + 5} row(s) are labelled 'virginica', a class the reference has no rows of"
    ]


def test_checks_a_dataset_from_its_page(
    client: Any, auth: Auth, run_jobs: Callable[[], int], model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    csv = (
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "5.1,3.5,1.4,0.2,setosa\n"
        "5.0,n/a,1.3,0.2,setosa\n"
        "6.0,3.0,4.5,1.5,versicolor\n"
        "6.1,2.9,99,1.4,daisy\n"
    )
    r = client.post(
        f"{API}/datasets",
        files={"file": ("week.csv", io.BytesIO(csv.encode()), "text/csv")},
        data={"name": "week", "kind": "upload"},
        headers=auth.editor,
    )
    assert r.status_code == 201, r.text
    plain = r.json()["id"]
    assert (
        client.post(f"{API}/datasets/{plain}/checks", headers=auth.editor).json()["error"]["code"]
        == "no_model"
    )

    # With a model the upload is refused by the schema (n/a is text), so build the case through
    # a stored dataset of the model: upload clean, then check the file as it is on disk.
    clean = csv.replace("n/a", "3.1").replace("daisy", "virginica")
    r = client.post(
        f"{API}/datasets",
        files={"file": ("week.csv", io.BytesIO(clean.encode()), "text/csv")},
        data={"name": "week", "kind": "upload", "model_name": model_name},
        headers=auth.editor,
    )
    assert r.status_code == 201, r.text
    dataset_id = r.json()["id"]
    detail = client.get(f"{API}/datasets/{dataset_id}", headers=auth.viewer).json()
    report = detail["checks"]  # checked on upload
    assert (report["source"], report["dataset_id"], report["status"]) == (
        "dataset",
        dataset_id,
        "warning",
    )
    assert [i["feature"] for i in checks_by_key(report)["ranges"]["issues"]] == ["petal_length"]

    again = client.post(f"{API}/datasets/{dataset_id}/checks", headers=auth.editor)
    assert again.status_code == 200, again.text
    assert again.json()["checks"] == report["checks"]
    assert (
        client.post(f"{API}/datasets/{dataset_id}/checks", headers=auth.viewer).status_code == 403
    )


def test_policy_field_is_validated(
    client: Any, auth: Auth, run_jobs: Callable[[], int], model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    r = client.put(
        f"{API}/models/{model_name}/policy",
        json={"data_check_policy": "maybe"},
        headers=auth.editor,
    )
    assert r.status_code == 422
    policy = client.get(f"{API}/models/{model_name}/policy", headers=auth.viewer).json()
    assert policy["data_check_policy"] == "warn"


def test_switched_off(
    client: Any, auth: Auth, ctx: Any, run_jobs: Callable[[], int], model_name: str
) -> None:
    client.patch(f"{API}/system/features/data_checks", json={"enabled": False}, headers=auth.admin)
    create_trained_model(client, auth.editor, run_jobs, model_name)
    add_feedback(ctx, model_name, bad_rows())
    job = train(client, auth, run_jobs, model_name)
    assert job["status"] == "succeeded"
    assert job["data_checks"] is None
    with ctx.db.session() as s:
        reference_id = s.scalar(
            select(MLModel.reference_dataset_id).where(MLModel.name == model_name)
        )
    assert (
        client.get(f"{API}/datasets/{reference_id}", headers=auth.viewer).json()["checks"] is None
    )
    r = client.post(f"{API}/datasets/{reference_id}/checks", headers=auth.editor)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "feature_disabled")
