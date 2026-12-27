"""Datasets."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from driftwise.api.schemas.common import Schema
from driftwise.api.schemas.data_checks import DataCheckReport


class Dataset(Schema):
    id: int
    name: str = Field(examples=["iris-week-51"])
    model_name: str | None = None
    kind: str = Field(description="reference | training | upload")
    n_rows: int
    n_cols: int
    columns: list[str]
    created_by: str | None = None
    created_at: datetime


class DatasetDetail(Dataset):
    profile: dict[str, Any] | None = Field(
        default=None, description="Per-feature statistics and histograms."
    )
    preview: list[dict[str, Any]] = Field(description="First 50 rows.")
    checks: DataCheckReport | None = Field(
        default=None,
        description="The newest data check that looked at this file: a training that used it as "
        "reference, or a check from its page. Null while the feature `data_checks` is off.",
    )


class SetReferenceRequest(Schema):
    dataset_id: int
