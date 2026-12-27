"""Model cards: recorded facts, the editors' texts, Markdown export and the switch."""

from __future__ import annotations

from typing import Any

from driftwise.db.models import Event, Job
from tests.conftest import create_trained_model

API = "/api/v1"
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def card(client: Any, auth: Any, name: str, version: int = 1) -> dict[str, Any]:
    r = client.get(f"{API}/models/{name}/versions/{version}/card", headers=auth.viewer)
    assert r.status_code == 200, r.text
    return r.json()  # type: ignore[no-any-return]


def markdown(client: Any, auth: Any, name: str, version: int = 1) -> str:
    r = client.get(f"{API}/models/{name}/versions/{version}/card?format=md", headers=auth.viewer)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "text/markdown; charset=utf-8"
    assert f'filename="{name}-v{version}-card.md"' in r.headers["content-disposition"]
    return str(r.text)


def test_card_holds_the_recorded_facts(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    first = card(client, auth, model_name)
    assert first["algorithm"] == "random_forest"
    assert first["hyperparams"]["n_estimators"] == "200"
    assert not any(k.startswith(("dataset.", "n_train")) for k in first["hyperparams"])
    training = first["training"]
    assert (training["source"], training["target"]) == ("iris", "species")
    assert training["n_train"] + training["n_test"] == training["n_reference_rows"]
    assert training["n_production_rows"] == 0
    assert training["reference_dataset_name"] == f"{model_name} reference (iris)"
    assert training["started_by"] == "editor@driftwise.dev"
    assert first["champion"] is None
    assert (first["gate"]["passed"], first["gate"]["reason"]) == (True, "no_champion")
    assert first["approval"]["automatic"] is True
    assert (first["drift"], first["live"]) == (None, None)

    # A second training does not beat the first: the card shows the champion of that moment.
    job = client.post(
        f"{API}/jobs", json={"type": "train", "model_name": model_name}, headers=auth.editor
    ).json()
    run_jobs()
    second = card(client, auth, model_name, 2)
    assert second["champion"]["version"] == 1
    assert second["champion"]["same_data"] is True
    assert set(second["champion"]["metrics"]) == set(second["metrics"])
    assert second["gate"]["passed"] is False
    assert second["approval"] is None
    assert second["training"]["job_id"] == job["id"]
    assert "never promoted" in markdown(client, auth, model_name, 2)

    client.post(
        f"{API}/models/{model_name}/versions/2/promote",
        json={"reason": "Agreed in review"},
        headers=auth.editor,
    )
    approval = card(client, auth, model_name, 2)["approval"]
    assert approval["automatic"] is False
    assert (approval["approved_by"], approval["reason"]) == (
        "editor@driftwise.dev",
        "Agreed in review",
    )


def test_live_accuracy_and_drift_belong_to_the_version(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    items = client.post(
        f"{API}/models/{model_name}/predict",
        json={"instances": [SETOSA] * 4},
        headers=auth.editor,
    ).json()["predictions"]
    labels = ["setosa", "setosa", "setosa", "virginica"]
    client.post(
        f"{API}/models/{model_name}/feedback",
        json={
            "items": [
                {"prediction_id": p["id"], "label": label}
                for p, label in zip(items, labels, strict=True)
            ]
        },
        headers=auth.editor,
    )
    client.post(
        f"{API}/models/{model_name}/drift/check", json={"min_samples": 2}, headers=auth.editor
    )
    run_jobs()
    got = card(client, auth, model_name)
    assert got["live"] == {"accuracy": 0.75, "n_labeled": 4, "days": 7}
    assert got["drift"]["n_features"] >= 4
    text = markdown(client, auth, model_name)
    assert "75.0% of 4 labelled predictions, last 7 days" in text


def test_missing_facts_are_not_invented(
    client: Any, auth: Any, run_jobs: Any, session: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    session.query(Job).delete()  # for example a version logged by another tool
    session.commit()
    got = card(client, auth, model_name)
    assert (got["champion"], got["gate"], got["training"]["job_id"]) == (None, None, None)
    text = markdown(client, auth, model_name)
    assert "| Gate decision | not recorded |" in text
    assert "## Purpose\n\nnot recorded" in text
    assert "Comparison with the champion at that time: not recorded." in text


def test_editors_write_the_texts(
    client: Any, auth: Any, run_jobs: Any, session: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    url = f"{API}/models/{model_name}/card"
    body = {
        "purpose": "Sorts flowers.\n\n- by petal\n---",
        "limitations": "Not for <script>alert(1)</script> [x](http://evil) | pipes",
    }
    for _ in range(2):  # saving the same text again is not an event
        r = client.put(url, json=body, headers=auth.editor)
        assert r.status_code == 200, r.text
    assert r.json()["updated_by"] == "editor@driftwise.dev"
    client.put(url, json={"intended_use": "Teaching"}, headers=auth.editor)
    text = card(client, auth, model_name)["text"]
    assert text["purpose"] == body["purpose"]  # fields that are left out stay
    assert text["intended_use"] == "Teaching"
    logged = session.query(Event).filter_by(type="model.card_updated").order_by(Event.id).all()
    assert [e.payload["fields"] for e in logged] == [["purpose", "limitations"], ["intended_use"]]

    doc = markdown(client, auth, model_name)
    assert "## Purpose\n\nSorts flowers.\n\n- by petal\n\\---\n" in doc
    assert r"\<script\>" in doc
    assert r"\[x\](http://evil) \| pipes" in doc
    assert client.put(url, json={"purpose": "x" * 5001}, headers=auth.editor).status_code == 422


def test_unknown_version_and_switched_off(
    client: Any, auth: Any, run_jobs: Any, model_name: str
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    url = f"{API}/models/{model_name}/versions"
    assert client.get(f"{url}/99/card", headers=auth.viewer).status_code == 404
    client.patch(f"{API}/system/features/model_cards", json={"enabled": False}, headers=auth.admin)
    for r in (
        client.get(f"{url}/1/card", headers=auth.viewer),
        client.put(f"{API}/models/{model_name}/card", json={}, headers=auth.editor),
    ):
        assert (r.status_code, r.json()["error"]["code"]) == (403, "feature_disabled")
