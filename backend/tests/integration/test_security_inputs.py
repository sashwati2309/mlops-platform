"""Security review (P6-01): untrusted input on uploads, predictions and filters."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import Env

API = "/api/v1"
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def upload(env: Env, content: bytes, filename: str = "data.csv", **form: str) -> Any:
    return env.client.post(
        f"{API}/datasets",
        files={"file": (filename, io.BytesIO(content), "text/csv")},
        data=form,
        headers=env.auth.editor,
    )


# ------------------------------------------------------------------------------- uploads
@pytest.mark.parametrize("filename", ["model.pkl", "data.exe", "report.xlsx", "x.csv.php"])
def test_upload_rejects_non_csv_extensions(env: Env, filename: str) -> None:
    r = upload(env, b"a,b\n1,2\n", filename=filename)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "unsupported_file_type"


@pytest.mark.parametrize("filename", ["data.csv", "DATA.CSV", "export.txt", "noextension"])
def test_upload_accepts_csv_like_names(env: Env, filename: str) -> None:
    assert upload(env, b"a,b\n1,2\n", filename=filename).status_code == 201


def test_upload_rejects_binary_content(env: Env) -> None:
    r = upload(env, b"a,b\n1,2\n\x00\x01\x02binary")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_csv"


@pytest.mark.parametrize(
    "filename",
    ["../../etc/passwd.csv", "..\\..\\windows\\evil.csv", "C:\\Users\\me\\Desktop\\iris.csv"],
)
def test_upload_names_cannot_traverse_paths(env: Env, filename: str) -> None:
    r = upload(env, b"a,b\n1,2\n", filename=filename)
    assert r.status_code == 201, r.text
    dataset = r.json()
    assert "/" not in dataset["name"]
    assert "\\" not in dataset["name"]
    assert ".." not in dataset["name"]
    from driftwise.db.models import Dataset

    with env.ctx.db.session() as session:
        stored = session.get(Dataset, dataset["id"]).path
    data_dir = Path(env.ctx.settings.data_dir).resolve()
    path = (data_dir / stored).resolve()
    assert path.is_relative_to(data_dir / "uploads")
    assert path.exists()


def test_windows_path_upload_keeps_the_file_name(env: Env) -> None:
    r = upload(env, b"a,b\n1,2\n", filename="C:\\Users\\me\\Desktop\\iris.csv")
    assert r.json()["name"] == "iris"


def test_upload_strips_a_utf8_bom(env: Env) -> None:
    """Excel on Windows saves "CSV UTF-8" with a byte-order mark before the first header."""
    r = upload(env, "\ufeffa,b\n1,2\n".encode())
    assert r.status_code == 201
    assert r.json()["columns"] == ["a", "b"]


def test_upload_row_limit(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from driftwise.services import datasets

    monkeypatch.setattr(datasets, "MAX_ROWS", 3)
    assert upload(env, b"a\n1\n2\n3\n").status_code == 201
    r = upload(env, b"a\n1\n2\n3\n4\n")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "too_many_rows"


# ---------------------------------------------------------------------------- predictions
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), "1e999", 1e39, "NaN", True])
def test_predict_rejects_non_finite_values(env: Env, value: Any) -> None:
    import json

    body = json.dumps({"instances": [{**SETOSA, "petal_width": value}]})  # allow_nan default
    r = env.client.post(
        f"{API}/models/{env.model}/predict",
        content=body,
        headers={**env.auth.editor, "Content-Type": "application/json"},
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "schema_error"
    assert error["details"]["fields"] == ["petal_width"]


def test_predict_ignores_unknown_keys_without_building_huge_frames(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the model's features are read: no 5000-column frame from one body."""
    from driftwise.services.serving import PredictionService

    widths: list[int] = []
    original = PredictionService.infer

    def spy(self: PredictionService, loaded: Any, schema: Any, features: Any) -> Any:
        widths.append(features.shape[1])
        return original(self, loaded, schema, features)

    monkeypatch.setattr(PredictionService, "infer", spy)
    junk = {f"junk_{i}": i for i in range(5000)}
    # A numeric string forces the validating path (the all-numbers fast path builds no wide
    # frame by construction).
    row = {**SETOSA, "sepal_length": "5.1", **junk}
    r = env.client.post(
        f"{API}/models/{env.model}/predict",
        json={"instances": [row] * 3},
        headers=env.auth.editor,
    )
    assert r.status_code == 200, r.text
    assert widths
    assert max(widths) <= 4
    pid = r.json()["predictions"][0]["id"]
    stored = env.client.get(f"{API}/models/{env.model}/predictions", headers=env.auth.viewer)
    row = next(p for p in stored.json()["items"] if p["id"] == pid)
    assert set(row["features"]) == set(SETOSA)


# -------------------------------------------------------------------------------- filters
def test_event_type_prefix_filter_escapes_like_wildcards(env: Env) -> None:
    everything = env.client.get(f"{API}/events?type=%25.", headers=env.auth.viewer)
    assert everything.status_code == 200
    assert everything.json()["total"] == 0  # "%." must not behave like a wildcard
    underscore = env.client.get(f"{API}/events?type=mode_.", headers=env.auth.viewer)
    assert underscore.json()["total"] == 0
    assert env.client.get(f"{API}/events?type=model.", headers=env.auth.viewer).json()["total"]


@pytest.mark.parametrize(
    "path",
    ["/events?limit=501", "/jobs?limit=0", "/events?offset=-1", "/jobs?limit=99999999999"],
)
def test_pagination_bounds(env: Env, path: str) -> None:
    assert env.client.get(f"{API}{path}", headers=env.auth.viewer).status_code == 422


def test_untrusted_model_artifact_is_reported_not_loaded(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.core.registry import UntrustedModelError

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise UntrustedModelError("Refusing to load a model serialized as 'pickle'")

    env.ctx.serving.invalidate(env.model)
    monkeypatch.setattr(env.ctx.registry, "load_model", refuse)
    r = env.client.post(
        f"{API}/models/{env.model}/predict", json={"instances": [SETOSA]}, headers=env.auth.editor
    )
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "untrusted_model"
    assert "pickle" not in r.text  # details stay in the server log
    monkeypatch.undo()
    env.ctx.serving.invalidate(env.model)
    assert (
        env.client.post(
            f"{API}/models/{env.model}/predict",
            json={"instances": [SETOSA]},
            headers=env.auth.editor,
        ).status_code
        == 200
    )
