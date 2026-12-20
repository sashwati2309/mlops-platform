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
