"""Batch predictions: upload, job, result file, clean-up, errors, permissions and the switch."""

from __future__ import annotations

import csv
import io
import os
from typing import Any

import pytest
from sqlalchemy import func, select

from driftwise.db.models import Job, Prediction
from driftwise.services import batch
from tests.conftest import Env, create_trained_model

API = "/api/v1"
INPUTS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SETOSA = [5.1, 3.5, 1.4, 0.2]
VIRGINICA = [6.7, 3.0, 5.6, 2.2]


def to_csv(rows: list[list[Any]], header: list[str] = INPUTS) -> bytes:
    out = io.StringIO()
    csv.writer(out).writerows([header, *rows])
    return out.getvalue().encode()


def submit(env: Env, content: bytes, filename: str = "flowers.csv", **form: Any) -> Any:
    return env.client.post(
        f"{API}/batch-predictions",
        files={"file": (filename, io.BytesIO(content), "text/csv")},
        data={"model_name": env.model, **form},
        headers=env.auth.editor,
    )


def get_job(env: Env, job_id: int) -> dict[str, Any]:
    r = env.client.get(f"{API}/jobs/{job_id}", headers=env.auth.viewer)
    return r.json()  # type: ignore[no-any-return]


def download(env: Env, job_id: int) -> Any:
    return env.client.get(f"{API}/batch-predictions/{job_id}/download", headers=env.auth.editor)


def error(response: Any) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def files(env: Env) -> list[str]:
    return sorted(p.name for p in batch._folder(env.ctx).glob("*"))


@pytest.fixture(autouse=True)
def clean_folder(env: Env) -> None:
    for path in batch._folder(env.ctx).glob("*"):
        path.unlink()


def test_scores_a_file_and_offers_it_for_download(env: Env) -> None:
    content = b"\xef\xbb\xbf" + to_csv(  # with the byte-order mark that Excel writes
        [
            ["=cmd|' /C calc'!A0", *SETOSA, "-1.50"],
            ["ok, quoted", *VIRGINICA, "+49 30 1234"],
            ["no width", 5.1, 3.5, "", "wide", "@x"],
        ],
        ["note", *INPUTS, "prediction"],
    )
    r = submit(env, content)
    assert r.status_code == 201, r.text
    job = r.json()
    assert (job["type"], job["status"], job["trigger"]) == ("batch_predict", "queued", "manual")
    assert error(download(env, job["id"])) == (409, "result_not_ready")
    with env.ctx.db.session() as s:
        logged = s.scalar(select(func.count(Prediction.id)))

    env.run_jobs()
    job = get_job(env, job["id"])
    assert (job["status"], job["progress"]) == ("succeeded", 1.0), job["logs"]
    version = job["params"]["version"]
    assert {k: job["result"][k] for k in ("model_version", "n_rows", "n_failed")} == {
        "model_version": version,
        "n_rows": 3,
        "n_failed": 1,
    }
    assert "Scored 2 of 3 rows" in job["logs"]

    r = download(env, job["id"])
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/csv; charset=utf-8"
    assert 'filename="flowers-predictions.csv"' in r.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r.text)))
    first, second, third = rows
    assert list(first) == [
        "note",
        *INPUTS,
        "prediction",
        "prediction_2",
        "probability_setosa",
        "probability_versicolor",
        "probability_virginica",
        "model_version",
        "error",
    ]
    # Text that looks like a formula is disarmed, numbers are untouched.
    assert first["note"] == "'=cmd|' /C calc'!A0"
    assert (first["prediction"], second["prediction"]) == ("-1.50", "'+49 30 1234")
    assert second["note"] == "ok, quoted"
    assert [r["prediction_2"] for r in rows] == ["setosa", "virginica", ""]
    assert first["model_version"] == str(version)
    assert third["error"] == "petal_length is empty, petal_width is not a number"
    assert (third["probability_setosa"], third["model_version"]) == ("", "")

    # The same numbers as the online endpoint, which logs; the batch did not.
    online = env.client.post(
        f"{API}/models/{env.model}/predict",
        json={"instances": [dict(zip(INPUTS, SETOSA, strict=True))]},
        headers=env.auth.editor,
    ).json()["predictions"][0]
    assert float(first["probability_setosa"]) == online["probabilities"]["setosa"]
    with env.ctx.db.session() as s:
        assert s.scalar(select(func.count(Prediction.id))) == logged + 1

    assert files(env) == [f"{job['params']['file']}-result.csv"]  # the upload is gone


def test_many_chunks_and_a_pinned_version(
    client: Any, auth: Any, run_jobs: Any, model_name: str, ctx: Any, monkeypatch: Any
) -> None:
    create_trained_model(client, auth.editor, run_jobs, model_name)
    env = Env(ctx, client, auth, model_name)
    monkeypatch.setattr(batch, "CHUNK_ROWS", 4)
    job = submit(env, to_csv([SETOSA, VIRGINICA] * 5)).json()
    # A new champion while the job waits does not change the version.
    client.post(
        f"{API}/jobs",
        json={"type": "train", "model_name": model_name, "params": {"auto_promote": False}},
        headers=auth.editor,
    )
    run_jobs()
    rows = list(csv.DictReader(io.StringIO(download(env, job["id"]).text)))
    assert [r["prediction"] for r in rows] == ["setosa", "virginica"] * 5
    assert {r["model_version"] for r in rows} == {"1"}

    second = submit(env, to_csv([SETOSA]), version=2).json()
    run_jobs()
    assert get_job(env, second["id"])["result"]["model_version"] == 2
    assert error(submit(env, to_csv([SETOSA]), version=99)) == (404, "not_found")


def test_cancel_leaves_no_files(env: Env, monkeypatch: Any) -> None:
    monkeypatch.setattr(batch, "CHUNK_ROWS", 1)
    job = submit(env, to_csv([SETOSA] * 3)).json()
    real = batch.classify_feature_value

    def cancel_midway(value: Any) -> Any:  # the user presses Cancel while the job runs
        with env.ctx.db.session() as s:
            s.get(Job, job["id"]).cancel_requested = True
            s.commit()
        return real(value)

    monkeypatch.setattr(batch, "classify_feature_value", cancel_midway)
    env.run_jobs()
    assert get_job(env, job["id"])["status"] == "cancelled"
    assert files(env) == []
    assert error(download(env, job["id"])) == (409, "result_not_ready")


def test_a_file_without_any_usable_row_fails(env: Env) -> None:
    job = submit(env, to_csv([["a", "b", "c", "d"]] * 2)).json()
    env.run_jobs()
    job = get_job(env, job["id"])
    assert job["status"] == "failed"
    assert job["error"].startswith("No row could be scored. First problem: sepal_length is not a")
    assert files(env) == []


@pytest.mark.parametrize(
    ("content", "filename", "code"),
    [
        (b"  ", "a.csv", "empty_file"),
        (b"\xef\xbb\xbf", "a.csv", "schema_mismatch"),
        (to_csv([]), "a.csv", "empty_file"),
        (to_csv([SETOSA]), "a.xlsx", "unsupported_file_type"),
        (b"PK\x00\x01", "a.csv", "invalid_csv"),
        (to_csv([[1, 2]], ["sepal_length", "x"]), "a.csv", "schema_mismatch"),
        (to_csv([SETOSA], ["x", *INPUTS[1:]]), "a.csv", "schema_mismatch"),
        (to_csv([SETOSA], ["sepal_width", *INPUTS[1:]]), "a.csv", "duplicate_columns"),
        (to_csv([SETOSA, [*SETOSA, 1]]), "a.csv", "invalid_csv"),
        (to_csv([SETOSA]) + b'"open,1,2,3\n', "a.csv", "invalid_csv"),
        (to_csv([SETOSA]) + b"\xff\xfe,1,2,3\n", "a.csv", "invalid_csv"),
    ],
)
def test_bad_files_are_refused_at_once(env: Env, content: bytes, filename: str, code: str) -> None:
    assert error(submit(env, content, filename)) == (422, code)
    assert files(env) == []


def test_too_many_rows(env: Env, monkeypatch: Any) -> None:
    monkeypatch.setattr(batch.dataset_service, "MAX_ROWS", 2)
    assert error(submit(env, to_csv([SETOSA] * 3))) == (422, "too_many_rows")


def test_expired_files_are_removed(env: Env) -> None:
    from driftwise.worker.runner import Worker

    old, new = (submit(env, to_csv([SETOSA])).json() for _ in range(2))
    env.run_jobs()
    path, _ = batch._paths(env.ctx, old["params"])
    result = path.with_name(f"{path.stem}-result.csv")
    age = env.ctx.settings.batch_retention_days * 86_400 + 60
    os.utime(result, (result.stat().st_mtime - age,) * 2)
    Worker(env.ctx, worker_id="w", run_scheduler=True).maybe_tick(force=True)
    assert files(env) == [f"{new['params']['file']}-result.csv"]
    assert error(download(env, old["id"])) == (404, "result_expired")


def test_other_jobs_have_no_result_file_and_cannot_be_faked(env: Env) -> None:
    r = env.client.get(f"{API}/jobs?type=train", headers=env.auth.viewer)
    train = r.json()["items"][0]
    assert error(download(env, train["id"])) == (404, "not_found")
    r = env.client.post(
        f"{API}/jobs",
        json={"type": "batch_predict", "model_name": env.model, "params": {"file": "../x"}},
        headers=env.auth.editor,
    )
    assert error(r) == (422, "validation_error")


def test_permissions_and_switch(env: Env) -> None:
    r = env.client.post(
        f"{API}/batch-predictions",
        files={"file": ("a.csv", io.BytesIO(to_csv([SETOSA])), "text/csv")},
        data={"model_name": env.model},
        headers=env.auth.viewer,
    )
    assert error(r) == (403, "forbidden")
    url = f"{API}/system/features/batch_scoring"
    env.client.patch(url, json={"enabled": False}, headers=env.auth.admin)
    try:
        assert error(submit(env, to_csv([SETOSA]))) == (403, "feature_disabled")
        assert error(download(env, 1)) == (403, "feature_disabled")
    finally:
        env.client.patch(url, json={"enabled": True}, headers=env.auth.admin)


@pytest.mark.parametrize("text", ["-1.5", "+3", "1e-5", "-.5", " -2 ", "-1.", "a=b", "", "x-1"])
def test_plain_cells_stay(text: str) -> None:
    assert batch.safe_cell(text) == text


@pytest.mark.parametrize(
    "text",
    ["=1+1", "+1+1", "-1+1", "@SUM(A1)", " =1", "\t=1", "\rx", "\nx", "-", "＝1"],  # noqa: RUF001
)
def test_formula_cells_get_an_apostrophe(text: str) -> None:
    assert batch.safe_cell(text) == f"'{text}"
