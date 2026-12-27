"""Data checks before training: is this data like the reference the model was built on?

Four checks compare a frame (the rows a training would use, or an uploaded dataset) with the
stored profile of the model's reference dataset (:func:`driftwise.core.datasets.profile`):

* ``missing_values`` — a feature column is absent, or more of its values are empty than allowed
  (and more than in the reference);
* ``types`` — a feature holds values that are not finite numbers (text, ``inf``);
* ``ranges`` — more values than allowed fall outside the reference's range, widened by a margin;
* ``new_categories`` — the target holds a class that the reference does not contain, or a label
  that is not one of the model's classes at all.

The functions are pure: no database, no MLflow. :func:`summarize` turns the results into the
report stored on jobs and datasets, with the outcome under the model's policy (``warn`` lets
the training go on, ``block`` stops it).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from driftwise.core.schema import DatasetSchema, SchemaError, canonical_label

__all__ = [
    "CHECK_LABELS",
    "DATA_CHECK_POLICIES",
    "DEFAULT_THRESHOLDS",
    "CheckKey",
    "CheckResult",
    "DataCheckPolicy",
    "Issue",
    "Thresholds",
    "run_checks",
    "summarize",
]

CheckKey = Literal["missing_values", "types", "ranges", "new_categories"]
DataCheckPolicy = Literal["warn", "block"]
DATA_CHECK_POLICIES: tuple[DataCheckPolicy, ...] = get_args(DataCheckPolicy)

CHECK_LABELS: dict[CheckKey, str] = {
    "missing_values": "Missing values",
    "types": "Types",
    "ranges": "Ranges",
    "new_categories": "New categories",
}

#: Most issues listed per check; the count says how many there were.
MAX_ISSUES = 50


@dataclass(frozen=True)
class Thresholds:
    """When a check reports a problem. Shares are fractions of the checked rows (0..1)."""

    #: A feature may have at most this share of empty values more than the reference had.
    max_missing_share: float = 0.05
    #: At most this share of a feature's values may lie outside the widened reference range.
    max_out_of_range_share: float = 0.01
    #: The reference range is widened by this fraction of its width on both sides.
    range_margin: float = 0.1

    def __post_init__(self) -> None:
        for name in ("max_missing_share", "max_out_of_range_share"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if not math.isfinite(self.range_margin) or self.range_margin < 0:
            raise ValueError(f"range_margin must be a finite value >= 0, got {self.range_margin}")


DEFAULT_THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class Issue:
    """One problem found by a check. ``value`` and ``limit`` are in the check's own units."""

    message: str
    feature: str | None = None
    value: float | None = None
    limit: float | None = None


@dataclass(frozen=True)
class CheckResult:
    key: CheckKey
    issues: tuple[Issue, ...] = ()
    #: How many issues there were; ``issues`` holds at most :data:`MAX_ISSUES` of them.
    n_issues: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.n_issues == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": CHECK_LABELS[self.key],
            "passed": self.passed,
            "n_issues": self.n_issues,
            "issues": [asdict(i) for i in self.issues],
            "details": self.details,
        }


def _result(key: CheckKey, issues: list[Issue], **details: Any) -> CheckResult:
    return CheckResult(key, tuple(issues[:MAX_ISSUES]), len(issues), details)


def _ref_features(profile: Mapping[str, Any] | None) -> Mapping[str, Any]:
    features = (profile or {}).get("features") or {}
    return features if isinstance(features, Mapping) else {}


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _round(value: float) -> float:
    return round(float(value), 6)


# --------------------------------------------------------------------------- the four checks
def _numeric(frame: pd.DataFrame, name: str) -> tuple[pd.Series, pd.Series]:
    """A feature as floats (non-numbers and ±inf become NaN) and the mask of empty cells."""
    column = frame[name]
    if column.dtype == bool:
        column = column.astype(float)
    empty = column.isna()
    if column.dtype == object:
        empty = empty | column.map(lambda v: isinstance(v, str) and not v.strip())
    values = pd.to_numeric(column.where(~empty), errors="coerce").astype("float64")
    return values.where(np.isfinite(values)), empty


def check_missing_values(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    reference: Mapping[str, Any] | None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CheckResult:
    n = len(frame)
    ref_rows = int((reference or {}).get("n_rows") or 0)
    ref_features = _ref_features(reference)
    issues: list[Issue] = []
    shares: dict[str, float] = {}
    for name in schema.feature_names:
        if name not in frame.columns:
            issues.append(Issue(f"The column {name} is missing", feature=name, value=1.0))
            shares[name] = 1.0
            continue
        _, empty = _numeric(frame, name)
        share = _share(int(empty.sum()), n)
        shares[name] = _round(share)
        ref_missing = ref_features.get(name, {}).get("missing")
        ref_share = _share(int(ref_missing or 0), ref_rows)
        limit = min(1.0, ref_share + thresholds.max_missing_share)
        if share > limit + 1e-12:
            issues.append(
                Issue(
                    f"{share:.1%} of {name} is empty (the reference has {ref_share:.1%})",
                    feature=name,
                    value=_round(share),
                    limit=_round(limit),
                )
            )
    return _result("missing_values", issues, shares=shares)


def check_types(frame: pd.DataFrame, schema: DatasetSchema) -> CheckResult:
    issues: list[Issue] = []
    for name in schema.feature_names:
        if name not in frame.columns:
            continue  # reported by the missing-values check
        values, empty = _numeric(frame, name)
        bad = values.isna() & ~empty
        count = int(bad.sum())
        if count:
            examples = sorted({str(v)[:40] for v in frame.loc[bad, name].head(20).tolist()})[:3]
            issues.append(
                Issue(
                    f"{count} value(s) of {name} are not numbers, for example "
                    + ", ".join(repr(e) for e in examples),
                    feature=name,
                    value=float(count),
                    limit=0.0,
                )
            )
    return _result("types", issues)


def check_ranges(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    reference: Mapping[str, Any] | None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CheckResult:
    ref_features = _ref_features(reference)
    issues: list[Issue] = []
    bounds: dict[str, dict[str, float | None]] = {}
    for name in schema.feature_names:
        stats = ref_features.get(name) or {}
        low, high = stats.get("min"), stats.get("max")
        if name not in frame.columns or low is None or high is None:
            continue
        span = float(high) - float(low)
        margin = thresholds.range_margin * (span if span > 0 else max(abs(float(high)), 1.0))
        allowed_low, allowed_high = float(low) - margin, float(high) + margin
        values, _ = _numeric(frame, name)
        present = values.dropna()
        outside = int(((present < allowed_low) | (present > allowed_high)).sum())
        share = _share(outside, len(present))
        bounds[name] = {
            "low": _round(allowed_low),
            "high": _round(allowed_high),
            "observed_min": _round(present.min()) if len(present) else None,
            "observed_max": _round(present.max()) if len(present) else None,
        }
        if outside and share > thresholds.max_out_of_range_share + 1e-12:
            issues.append(
                Issue(
                    f"{outside} value(s) of {name} ({share:.1%}) lie outside "
                    f"{allowed_low:.4g} … {allowed_high:.4g}",
                    feature=name,
                    value=_round(share),
                    limit=thresholds.max_out_of_range_share,
                )
            )
    return _result("ranges", issues, bounds=bounds)


def check_new_categories(
    frame: pd.DataFrame, schema: DatasetSchema, reference: Mapping[str, Any] | None
) -> CheckResult:
    """Target labels the reference has no rows of, and labels that are not classes at all."""
    if schema.target not in frame.columns:
        return _result("new_categories", [], checked=False)
    labels = frame[schema.target].dropna()
    if labels.dtype == bool:
        labels = labels.map(str)
    ref_counts = (reference or {}).get("target") or {}
    known = {canonical_label(k) for k, v in ref_counts.items() if v} if ref_counts else None
    unknown: dict[str, int] = {}
    unseen: dict[str, int] = {}
    for value, count in labels.value_counts().items():
        try:
            name = schema.label_names([value])[0]
        except SchemaError:
            unknown[str(value)[:60]] = int(count)
            continue
        if known is not None and canonical_label(name) not in known:
            unseen[name] = unseen.get(name, 0) + int(count)
    issues = [
        Issue(
            f"{count} row(s) are labelled {label!r}, which is not a class of this model",
            value=float(count),
        )
        for label, count in sorted(unknown.items())
    ] + [
        Issue(
            f"{count} row(s) are labelled {label!r}, a class the reference has no rows of",
            value=float(count),
        )
        for label, count in sorted(unseen.items())
    ]
    return _result("new_categories", issues, checked=True)


def run_checks(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    reference_profile: Mapping[str, Any] | None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> list[CheckResult]:
    """Run the four checks on ``frame`` against a reference profile (missing profile: types,
    missing columns and unknown labels are still checked)."""
    return [
        check_missing_values(frame, schema, reference_profile, thresholds),
        check_types(frame, schema),
        check_ranges(frame, schema, reference_profile, thresholds),
        check_new_categories(frame, schema, reference_profile),
    ]


def summarize(
    results: Sequence[CheckResult],
    *,
    policy: str,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    **facts: Any,
) -> dict[str, Any]:
    """The stored report: outcome under ``policy``, one sentence, every check.

    ``status`` is ``passed`` (no issue), ``warning`` (issues, policy ``warn``) or ``failed``
    (issues, policy ``block``). ``facts`` (row counts, dataset ids) are copied in as they are.
    """
    if policy not in DATA_CHECK_POLICIES:
        raise ValueError(f"policy must be one of {', '.join(DATA_CHECK_POLICIES)}, got {policy!r}")
    failing = [r for r in results if not r.passed]
    n_issues = sum(r.n_issues for r in results)
    if not failing:
        status, summary = "passed", "All data checks passed."
    else:
        names = ", ".join(CHECK_LABELS[r.key].lower() for r in failing)
        noun = "problem" if n_issues == 1 else "problems"
        status = "failed" if policy == "block" else "warning"
        summary = f"{n_issues} {noun} found ({names})."
    return {
        "status": status,
        "policy": policy,
        "summary": summary,
        "n_issues": n_issues,
        "thresholds": asdict(thresholds),
        **facts,
        "checks": [r.to_dict() for r in results],
    }
