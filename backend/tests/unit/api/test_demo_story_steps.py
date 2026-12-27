"""How a demo story's job and its retrain become four steps, in every state."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from driftwise.services.demo_story import _steps

DONE = {
    "n": 600,
    "labeled": 360,
    "report_id": 9,
    "dataset_drift": True,
    "drift_share": 1.0,
    "n_drifted": 4,
    "n_features": 4,
    "retrain_job_id": 12,
    "retrain_reason": "policy",
}


def job(status: str, progress: float = 0.0, **kw: Any) -> Any:
    return SimpleNamespace(id=kw.pop("id", 11), status=status, progress=progress, error=None, **kw)


def states(story: Any, result: dict[str, Any] | None = None, retrain: Any = None) -> list[str]:
    return [s["state"] for s in _steps(story, result or {}, retrain)]


@pytest.mark.parametrize(
    ("status", "progress", "expected"),
    [
        ("queued", 0.0, ["waiting", "waiting", "waiting", "waiting"]),
        ("running", 0.3, ["running", "waiting", "waiting", "waiting"]),
        ("running", 0.8, ["done", "running", "waiting", "waiting"]),
        ("failed", 0.3, ["failed", "skipped", "skipped", "skipped"]),
        ("failed", 0.8, ["done", "failed", "skipped", "skipped"]),
        ("cancelled", 0.3, ["skipped", "skipped", "skipped", "skipped"]),
    ],
)
def test_the_story_job_itself(status: str, progress: float, expected: list[str]) -> None:
    assert states(job(status, progress)) == expected


def test_too_few_predictions_or_no_drift_end_the_story() -> None:
    assert states(job("succeeded", 1), {**DONE, "report_id": None}) == [
        "done",
        "skipped",
        "skipped",
        "skipped",
    ]
    calm = {**DONE, "dataset_drift": False, "drift_share": 0.25, "retrain_job_id": None}
    steps = _steps(job("succeeded", 1), {**calm, "retrain_reason": "no_drift"}, None)
    assert [s["state"] for s in steps] == ["done", "done", "skipped", "skipped"]
    assert steps[1]["detail"] == "No drift found (25% of inputs moved)"
    assert steps[2]["detail"] == "Nothing to retrain"


@pytest.mark.parametrize(
    ("retrain", "expected", "gate"),
    [
        (job("queued", id=12), ["done", "done", "waiting", "waiting"], None),
        (job("running", 0.4, id=12), ["done", "done", "running", "waiting"], None),
        (job("failed", id=12), ["done", "done", "failed", "skipped"], None),
        (
            job("succeeded", 1, id=12, result={"retrained": False}),
            ["done", "done", "skipped", "skipped"],
            None,
        ),
        (
            job(
                "succeeded",
                1,
                id=12,
                result={"version": 3, "promoted": False, "decision": {"promote": True}},
            ),
            ["done"] * 4,
            "v3 passed and waits for a person to promote it",
        ),
        (
            job(
                "succeeded",
                1,
                id=12,
                result={
                    "version": 3,
                    "promoted": False,
                    "decision": {"promote": False, "message": "not better"},
                },
            ),
            ["done"] * 4,
            "v3 was held back: not better",
        ),
    ],
)
def test_the_retrain_and_the_gate(retrain: Any, expected: list[str], gate: str | None) -> None:
    steps = _steps(job("succeeded", 1), DONE, retrain)
    assert [s["state"] for s in steps] == expected
    assert steps[2]["job_id"] == 12
    if gate:
        assert steps[3]["detail"] == gate
