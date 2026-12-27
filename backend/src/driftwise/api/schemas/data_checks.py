"""Data checks before training (feature ``data_checks``)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema


class DataCheckIssue(Schema):
    message: str = Field(examples=["7.5% of petal_width is empty (the reference has 0.0%)"])
    feature: str | None = None
    value: float | None = Field(default=None, description="Measured value, in the check's units.")
    limit: float | None = Field(default=None, description="Largest value that passes.")


class DataCheck(Schema):
    key: Literal["missing_values", "types", "ranges", "new_categories"]
    label: str
    passed: bool
    n_issues: int = Field(description="Problems found; `issues` lists at most 50 of them.")
    issues: list[DataCheckIssue] = Field(default_factory=list)
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-feature numbers: empty shares, allowed and observed ranges.",
    )


class DataCheckReport(Schema):
    """The outcome of the data checks on the rows a training used, or on one dataset."""

    status: Literal["passed", "warning", "failed"] = Field(
        description="`warning`: problems, and the policy lets training go on. `failed`: problems, "
        "and the policy blocks training."
    )
    policy: Literal["warn", "block"]
    summary: str = Field(examples=["2 problems found (ranges, new categories)."])
    n_issues: int
    source: Literal["training", "dataset"] = Field(
        description="`training`: the reference and labelled production rows a job used. "
        "`dataset`: one stored dataset, checked from its page."
    )
    checked_at: str
    job_id: int | None = None
    model_name: str | None = None
    dataset_id: int | None = None
    reference_dataset_id: int | None = None
    n_rows: int
    n_reference_rows: int
    n_production_rows: int
    thresholds: dict[str, float]
    checks: list[DataCheck]
