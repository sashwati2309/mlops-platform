"""The client against the real API over HTTP."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, get_type_hints

import pytest

from driftwise_client import ApiError, Client, ConnectionFailedError, DriftwiseError, types

ROW = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture(scope="module")
def client(url: str, make_key: Callable[..., str]) -> Iterator[Client]:
    with Client(url, make_key(), retries=0) as c:
        yield c


def test_predict_and_feedback(client: Client, env: Any) -> None:
    result = client.predict(env.model, [ROW, ROW])
    first, second = result["predictions"]
    assert first["prediction"] == "setosa"
    assert first["probabilities"] is not None
    assert client.send_feedback(first["id"], "setosa")["correct"] is True
    assert client.send_feedback_many(env.model, {second["id"]: 1}) == 1
    log = client.predictions(env.model, labeled=True, limit=1)
    assert log["total"] == 2
    assert len(log["items"]) == 1
    bare = client.predict(env.model, [ROW], return_probabilities=False)
    assert bare["predictions"][0]["probabilities"] is None


def test_models_versions_and_compare(client: Client, env: Any) -> None:
    (model,) = client.models()
    assert model["name"] == env.model
    assert client.models(archived=True) == []
    assert client.model(env.model)["schema"]["features"][0]["name"] == "sepal_length"
    assert [v["version"] for v in client.versions(env.model)] == [1]
    assert client.compare(env.model, [1])[0]["confusion_matrix"]


def test_jobs_and_drift(client: Client, env: Any) -> None:
    client.predict(env.model, [ROW] * 60)
    job = client.check_drift(env.model, min_samples=30)
    with pytest.raises(DriftwiseError, match="still queued"):
        client.wait_for_job(job["id"], timeout=0)
    env.run_jobs()
    done = client.wait_for_job(job["id"])
    assert done["status"] == "succeeded", done["logs"]
    report = client.drift_reports(env.model)[0]
    assert client.drift_report(report["id"])["features"]
    train = client.train(env.model, algorithm="logistic_regression")
    assert client.request("POST", f"/jobs/{train['id']}/cancel")["status"] == "cancelled"


def test_errors_carry_code_details_and_request_id(
    client: Client, url: str, env: Any, make_key: Callable[..., str]
) -> None:
    with pytest.raises(ApiError, match="schema_error") as caught:
        client.predict(env.model, [{"sepal_length": 1}])
    error = caught.value
    assert (error.status, error.code) == (422, "schema_error")
    assert "missing" in str(error.details)
    assert error.request_id

    key = make_key("read")
    with Client(url, key) as reader:
        assert reader.models()
        with pytest.raises(ApiError) as denied:
            reader.predict(env.model, [ROW])
        assert denied.value.code == "insufficient_scope"
        assert key not in repr(reader) + str(denied.value)
    with Client(url, "dw_" + "x" * 32) as stranger, pytest.raises(ApiError) as unknown:
        stranger.models()
    assert unknown.value.code == "invalid_api_key"


def test_names_cannot_reach_another_route(client: Client) -> None:
    with pytest.raises(ApiError) as caught:
        client.model("../jobs")
    assert caught.value.status == 404
    with pytest.raises(DriftwiseError, match="not a valid name"):
        client.model("..")


def test_a_wrong_address_is_explained(url: str) -> None:
    with (
        Client("http://127.0.0.1:9", "dw_x", retries=0) as nobody,
        pytest.raises(ConnectionFailedError, match="No answer from http://127"),
    ):
        nobody.models()


def test_types_match_the_api(client: Client) -> None:
    schemas = client.request("GET", "/openapi.json")["components"]["schemas"]
    for name in ("PredictionItem", "PredictResponse", "VersionRef", "ModelSummary", "Job"):
        fields = set(get_type_hints(getattr(types, name)))
        assert fields <= set(schemas[name]["properties"]), name
