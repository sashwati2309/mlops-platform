"""Datasets: upload validation, profiles, previews and reference switching (SPEC 7.9)."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from tests.conftest import Env

API = "/api/v1"


def upload(env: Env, frame: pd.DataFrame | bytes, **form: str) -> Any:
    content = frame if isinstance(frame, bytes) else frame.to_csv(index=False).encode()
    return env.client.post(
        f"{API}/datasets",
        files={"file": ("data.csv", io.BytesIO(content), "text/csv")},
        data=form,
        headers=env.auth.editor,
    )


def iris_frame() -> pd.DataFrame:
    from driftwise.core.datasets import load_builtin

    frame, _ = load_builtin("iris")
    return frame


def test_upload_without_model_profiles_numeric_columns(env: Env) -> None:
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [0.5, None, 1.5], "c": ["x", "y", "z"]})
    r = upload(env, frame, name="tiny")
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["kind"] == "upload"
    assert ds["n_rows"] == 3
    assert ds["columns"] == ["a", "b", "c"]
    detail = env.client.get(f"{API}/datasets/{ds['id']}", headers=env.auth.viewer).json()
    assert set(detail["profile"]["features"]) == {"a", "b"}
    assert detail["profile"]["features"]["b"]["missing"] == 1
    assert detail["profile"]["target"] is None
    assert detail["preview"][1] == {"a": 2, "b": None, "c": "y"}


def test_upload_validated_against_model(env: Env) -> None:
    good = upload(env, iris_frame(), model_name=env.model, kind="training", name="iris-labels")
    assert good.status_code == 201, good.text
    detail = env.client.get(f"{API}/datasets/{good.json()['id']}", headers=env.auth.viewer).json()
    assert detail["profile"]["target"]["setosa"] == 50
    bad = upload(
        env,
        iris_frame().drop(columns=["petal_width", "species"]).assign(sepal_length="oops"),
        model_name=env.model,
    )
    assert bad.status_code == 422
    details = bad.json()["error"]["details"]
    assert bad.json()["error"]["code"] == "schema_mismatch"
    assert details["missing"] == ["petal_width"]
    assert details["non_numeric"] == ["sepal_length"]
    no_target = upload(
        env, iris_frame().drop(columns=["species"]), model_name=env.model, kind="reference"
    )
    assert no_target.status_code == 422
    listed = env.client.get(f"{API}/datasets?model={env.model}", headers=env.auth.viewer).json()
    assert {d["kind"] for d in listed} >= {"reference", "training"}


def test_upload_rejects_bad_files(env: Env) -> None:
    assert upload(env, b"").json()["error"]["code"] == "empty_file"
    assert upload(env, b"a,b\n").json()["error"]["code"] == "empty_file"
    assert upload(env, b'a,b\n1,"2\n').status_code == 422
    r = upload(env, iris_frame(), model_name="nope")
    assert r.status_code == 404
    r = upload(env, iris_frame(), kind="weird")
    assert r.status_code == 422
    r = env.client.post(
        f"{API}/datasets", files={"file": ("d.csv", b"a\n1\n")}, headers=env.auth.viewer
    )
    assert r.status_code == 403
    assert env.client.get(f"{API}/datasets/99999", headers=env.auth.viewer).status_code == 404


def test_upload_size_limit(env: Env) -> None:
    original = env.ctx.settings.max_upload_mb
    env.ctx.settings.max_upload_mb = 1
    try:
        big = b"a,b\n" + b"1,2\n" * 300_000
        assert upload(env, big).json()["error"]["code"] == "file_too_large"
    finally:
        env.ctx.settings.max_upload_mb = original


def test_set_reference(env: Env) -> None:
    ds = upload(
        env, iris_frame().sample(90, random_state=1), model_name=env.model, kind="reference"
    ).json()
    r = env.client.post(
        f"{API}/models/{env.model}/reference",
        json={"dataset_id": ds["id"]},
        headers=env.auth.editor,
    )
    assert r.status_code == 200, r.text
    assert r.json()["reference_dataset_id"] == ds["id"]
    loose = upload(env, pd.DataFrame({"a": [1.0, 2.0]})).json()
    bad = env.client.post(
        f"{API}/models/{env.model}/reference",
        json={"dataset_id": loose["id"]},
        headers=env.auth.editor,
    )
    assert bad.status_code == 422
    assert (
        env.client.post(
            f"{API}/models/{env.model}/reference",
            json={"dataset_id": 99999},
            headers=env.auth.editor,
        ).status_code
        == 404
    )


def test_model_from_uploaded_dataset(env: Env) -> None:
    frame = iris_frame().rename(columns={"species": "label"})
    frame["label"] = frame["label"].map({0: "a", 1: "b", 2: "c"})
    ds = upload(env, frame, name="custom").json()
    r = env.client.post(
        f"{API}/models",
        json={
            "name": "custom-flowers",
            "display_name": "Custom",
            "dataset": f"dataset:{ds['id']}",
            "target": "label",
            "train_now": False,
        },
        headers=env.auth.editor,
    )
    assert r.status_code == 201, r.text
    assert r.json()["schema"]["target"] == "label"
    assert r.json()["class_names"] == ["a", "b", "c"]
    bad = env.client.post(
        f"{API}/models",
        json={
            "name": "custom-2",
            "display_name": "x",
            "dataset": f"dataset:{ds['id']}",
            "target": "missing_col",
            "train_now": False,
        },
        headers=env.auth.editor,
    )
    assert bad.status_code == 422


def test_model_from_integer_labels_trains_serves_and_takes_feedback(env: Env) -> None:
    """R-04: a CSV whose target is 1/2 (not 0..k-1) is fully usable end to end."""
    import uuid

    frame = iris_frame()
    frame = frame[frame["species"] < 2].rename(columns={"species": "label"})
    frame["label"] = frame["label"] + 1  # labels 1 and 2
    ds = upload(env, frame, name="int-labels").json()
    name = f"int-labels-{uuid.uuid4().hex[:6]}"
    r = env.client.post(
        f"{API}/models",
        json={"name": name, "display_name": "Ints", "dataset": f"dataset:{ds['id']}"},
        headers=env.auth.editor,
    )
    assert r.status_code == 201, r.text
    assert r.json()["class_names"] == ["1", "2"]
    env.run_jobs()
    job = env.client.get(f"{API}/jobs/{r.json()['initial_job_id']}", headers=env.auth.viewer)
    assert job.json()["status"] == "succeeded", job.json()["logs"]
    assert job.json()["result"]["metrics"]["accuracy"] > 0.9

    rows = frame.drop(columns="label").head(2).to_dict("records")
    predicted = env.client.post(
        f"{API}/models/{name}/predict", json={"instances": rows}, headers=env.auth.editor
    )
    assert predicted.status_code == 200, predicted.text
    item = predicted.json()["predictions"][0]
    assert item["prediction"] == "1"
    assert item["class_index"] == 0

    feedback = env.client.post(
        f"{API}/predictions/{item['id']}/feedback", json={"label": 2}, headers=env.auth.editor
    )
    assert feedback.status_code == 200, feedback.text
    assert feedback.json()["label"] == "2"
    for bad in (0, 3, True, "0"):
        r = env.client.post(
            f"{API}/predictions/{item['id']}/feedback",
            json={"label": bad},
            headers=env.auth.editor,
        )
        assert r.status_code == 422, (bad, r.text)
    # a retrain merges labelled production rows (class names) with the reference correctly
    retrain = env.client.post(
        f"{API}/jobs", json={"type": "train", "model_name": name}, headers=env.auth.editor
    ).json()
    env.run_jobs()
    done = env.client.get(f"{API}/jobs/{retrain['id']}", headers=env.auth.viewer).json()
    assert done["status"] == "succeeded", done["logs"]


def _create_from(env: Env, frame: pd.DataFrame, **extra: Any) -> Any:
    import uuid

    ds = upload(env, frame, name="src")
    assert ds.status_code == 201, ds.text
    return env.client.post(
        f"{API}/models",
        json={
            "name": f"m-{uuid.uuid4().hex[:8]}",
            "display_name": "M",
            "dataset": f"dataset:{ds.json()['id']}",
            "train_now": False,
            **extra,
        },
        headers=env.auth.editor,
    )


def _reference_problems(response: Any) -> list[str]:
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "invalid_reference"
    return list(error["details"]["problems"])


def test_references_that_cannot_train_are_rejected(env: Env) -> None:
    """R-05: tiny, constant-target, all-NaN and float32-overflowing references are refused."""
    good = iris_frame().sample(40, random_state=3)
    # one row
    assert _reference_problems(_create_from(env, good.head(1))) == [
        "too_few_rows",
        "single_class",
    ]
    # constant target
    constant = good.assign(species=0)
    assert _reference_problems(_create_from(env, constant)) == ["single_class"]
    # a feature column that is entirely missing
    empty = good.assign(petal_width=float("nan"))
    r = _create_from(env, empty)
    problems = _reference_problems(r)
    assert problems[0] == "empty_features"
    assert r.json()["error"]["details"]["empty_features"] == ["petal_width"]
    # a class with a single row
    rare = pd.concat([good[good["species"] != 2], good[good["species"] == 2].head(1)])
    r = _create_from(env, rare)
    assert _reference_problems(r) == ["rare_classes"]
    assert r.json()["error"]["details"]["rare_classes"] == ["2"]
    # values a model cannot score
    huge = good.copy()
    huge.iloc[0, 0] = 1e39
    r = _create_from(env, huge)
    assert _reference_problems(r) == ["out_of_range_values"]
    assert r.json()["error"]["details"]["out_of_range_features"] == ["sepal_length"]
    # the same checks guard POST /models/{name}/reference
    five = pd.concat([good[good["species"] == 0].head(3), good[good["species"] == 1].head(2)])
    small = upload(env, five, model_name=env.model, kind="reference").json()
    r = env.client.post(
        f"{API}/models/{env.model}/reference",
        json={"dataset_id": small["id"]},
        headers=env.auth.editor,
    )
    assert _reference_problems(r) == ["too_few_rows"]
    details = r.json()["error"]["details"]
    assert details["n_complete_rows"] == 5
    assert details["min_rows"] == 20


def test_model_lists_the_columns_it_ignores(env: Env) -> None:
    """R-20: non-numeric columns of the source upload are reported, not silently dropped."""
    frame = iris_frame().assign(color="red", ok=True)
    r = _create_from(env, frame, target="species")
    assert r.status_code == 201, r.text
    assert r.json()["ignored_columns"] == ["color", "ok"]
    assert r.json()["n_features"] == 4
    detail = env.client.get(f"{API}/models/{r.json()['name']}", headers=env.auth.viewer).json()
    assert detail["ignored_columns"] == ["color", "ok"]
    builtin = env.client.get(f"{API}/models/{env.model}", headers=env.auth.viewer).json()
    assert builtin["ignored_columns"] == []


def test_duplicate_headers_are_rejected_before_parsing(env: Env) -> None:
    """R-21: pandas would rename a repeated column to ``x.1`` and training would use one copy."""
    r = upload(env, b"x,y,x\n1,2,3\n4,5,6\n")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "duplicate_columns"
    assert r.json()["error"]["details"]["columns"] == ["x"]
    # names that only differ by surrounding spaces collide too (they are stripped on upload)
    r = upload(env, b"a, a\n1,2\n")
    assert r.json()["error"]["code"] == "duplicate_columns"


def test_extreme_values_upload_without_a_500_or_orphans(env: Env) -> None:
    """R-06: ±1e308 used to crash the histogram; a failed upload must not leave its file."""
    data_dir = env.ctx.settings.data_dir / "uploads"
    before = set(data_dir.glob("*")) if data_dir.exists() else set()
    r = upload(env, b"a,b\n1e308,1\n-1e308,2\n0,3\n", name="huge")
    assert r.status_code == 201, r.text
    profile = env.client.get(f"{API}/datasets/{r.json()['id']}", headers=env.auth.viewer).json()
    stats = profile["profile"]["features"]["a"]
    assert stats["histogram"] == {"bin_edges": [], "counts": []}
    assert stats["max"] == 1e308
    assert len(set(data_dir.glob("*")) - before) == 1


def test_failed_upload_leaves_no_file(env: Env, monkeypatch: Any) -> None:
    from driftwise.services import events

    data_dir = env.ctx.settings.data_dir / "uploads"
    before = set(data_dir.glob("*")) if data_dir.exists() else set()

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("database went away")

    monkeypatch.setattr(events, "emit", boom)
    with __import__("pytest").raises(RuntimeError):
        upload(env, b"a,b\n1,2\n3,4\n", name="doomed")
    assert set(data_dir.glob("*")) - before == set()


def test_delete_dataset(env: Env) -> None:
    """R-24: admins delete datasets (row and file); a model's reference is protected."""
    from driftwise.services import datasets as dataset_service

    ds = upload(env, iris_frame().head(30), name="junk").json()
    with env.ctx.db.session() as session:
        path = dataset_service.dataset_path(env.ctx, dataset_service.get_dataset(session, ds["id"]))
    assert path.exists()
    url = f"{API}/datasets/{ds['id']}"
    assert env.client.delete(url, headers=env.auth.editor).status_code == 403
    r = env.client.delete(url, headers=env.auth.admin)
    assert r.status_code == 204, r.text
    assert not path.exists()
    assert env.client.get(url, headers=env.auth.viewer).status_code == 404
    assert env.client.delete(url, headers=env.auth.admin).status_code == 404
    event = env.client.get(f"{API}/events?type=dataset.deleted", headers=env.auth.viewer).json()
    assert event["items"][0]["payload"] == {"dataset_id": ds["id"], "kind": "upload"}

    model = env.client.get(f"{API}/models/{env.model}", headers=env.auth.viewer).json()
    in_use = env.client.delete(
        f"{API}/datasets/{model['reference_dataset_id']}", headers=env.auth.admin
    )
    assert in_use.status_code == 409
    assert in_use.json()["error"]["code"] == "dataset_in_use"
    assert in_use.json()["error"]["details"]["models"] == [env.model]


def test_reference_change_has_its_own_event(env: Env) -> None:
    """R-23: switching a reference is ``reference.changed``, not ``dataset.uploaded``."""
    before = env.client.get(f"{API}/models/{env.model}", headers=env.auth.viewer).json()
    ds = upload(env, iris_frame().sample(60, random_state=7), model_name=env.model).json()
    r = env.client.post(
        f"{API}/models/{env.model}/reference",
        json={"dataset_id": ds["id"]},
        headers=env.auth.editor,
    )
    assert r.status_code == 200, r.text
    events = env.client.get(
        f"{API}/events?model={env.model}&type=reference.changed", headers=env.auth.viewer
    ).json()["items"]
    assert events[0]["severity"] == "info"
    assert events[0]["payload"] == {
        "dataset_id": ds["id"],
        "previous_dataset_id": before["reference_dataset_id"],
    }
    total = len(events)
    again = env.client.post(
        f"{API}/models/{env.model}/reference",
        json={"dataset_id": ds["id"]},
        headers=env.auth.editor,
    )
    assert again.status_code == 200
    assert (
        env.client.get(
            f"{API}/events?model={env.model}&type=reference.changed", headers=env.auth.viewer
        ).json()["total"]
        == total
    )  # setting the same reference again changes nothing
    # restore the module's original reference for the other tests
    env.client.post(
        f"{API}/models/{env.model}/reference",
        json={"dataset_id": before["reference_dataset_id"]},
        headers=env.auth.editor,
    )
