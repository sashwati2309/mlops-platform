"""Dataset schemas: the typed description of a model's inputs and labels.

A :class:`DatasetSchema` is the single source of truth for which columns a model
expects, in which order, and how class labels map to integer indices. Every other
module in :mod:`driftwise.core` (training, drift, simulation, the registry) works
against a schema, and the schema is stored with every registered model version as
``schema.json`` so a version can always be served and monitored on its own.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = ["DatasetSchema", "FeatureSpec", "SchemaError"]


class SchemaError(ValueError):
    """A frame or a label does not match a :class:`DatasetSchema`.

    The message lists every offending column or label, never just the first one.
    The structured lists are kept on the exception so API layers can return them
    as error details without parsing the message.
    """

    def __init__(
        self,
        message: str,
        *,
        missing: Sequence[str] = (),
        non_numeric: Sequence[str] = (),
        invalid_labels: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.missing: list[str] = list(missing)
        self.non_numeric: list[str] = list(non_numeric)
        self.invalid_labels: list[str] = list(invalid_labels)

    def to_dict(self) -> dict[str, list[str]]:
        """Structured details, suitable for an API error envelope."""
        return {
            "missing": self.missing,
            "non_numeric": self.non_numeric,
            "invalid_labels": self.invalid_labels,
        }


@dataclass(frozen=True)
class FeatureSpec:
    """One input column of a model."""

    name: str
    dtype: Literal["numeric"] = "numeric"
    description: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise SchemaError("feature name must be a non-empty string")
        if self.dtype != "numeric":
            raise SchemaError(f"unsupported dtype {self.dtype!r} for feature {self.name!r}")

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "description": self.description,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class DatasetSchema:
    """Typed description of a tabular classification dataset.

    ``class_names[i]`` is the human-readable name of encoded label ``i``.
    """

    features: tuple[FeatureSpec, ...]
    target: str
    class_names: tuple[str, ...]
    task: Literal["classification"] = "classification"
    _class_index: dict[str, int] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        # Accept lists for convenience but store tuples so the schema stays hashable.
        object.__setattr__(self, "features", tuple(self.features))
        object.__setattr__(self, "class_names", tuple(str(c) for c in self.class_names))
        if not self.features:
            raise SchemaError("a schema needs at least one feature")
        names = [f.name for f in self.features]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise SchemaError(f"duplicate feature names: {', '.join(duplicates)}")
        if not self.target:
            raise SchemaError("target column name must be non-empty")
        if self.target in names:
            raise SchemaError(f"target {self.target!r} must not also be a feature")
        if len(self.class_names) < 2:
            raise SchemaError("a classification schema needs at least two classes")
        if len(set(self.class_names)) != len(self.class_names):
            raise SchemaError("class names must be unique")
        if self.task != "classification":
            raise SchemaError(f"unsupported task {self.task!r}")
        object.__setattr__(self, "_class_index", {c: i for i, c in enumerate(self.class_names)})

    # ------------------------------------------------------------------ properties
    @property
    def feature_names(self) -> list[str]:
        """Feature column names in model order."""
        return [f.name for f in self.features]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def feature(self, name: str) -> FeatureSpec:
        """Return the :class:`FeatureSpec` called ``name`` (raises ``KeyError``)."""
        for spec in self.features:
            if spec.name == name:
                return spec
        raise KeyError(name)

    # ------------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation (inverse of :meth:`from_dict`)."""
        return {
            "features": [f.to_dict() for f in self.features],
            "target": self.target,
            "class_names": list(self.class_names),
            "task": self.task,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetSchema:
        """Build a schema from :meth:`to_dict` output.

        ``features`` may be a list of dicts or a list of plain column names.
        """
        try:
            raw_features = data["features"]
            target = data["target"]
            class_names = data["class_names"]
        except KeyError as exc:
            raise SchemaError(f"schema is missing key {exc.args[0]!r}") from exc
        features: list[FeatureSpec] = []
        for item in raw_features:
            if isinstance(item, str):
                features.append(FeatureSpec(name=item))
            elif isinstance(item, Mapping):
                features.append(
                    FeatureSpec(
                        name=str(item["name"]),
                        dtype=item.get("dtype", "numeric"),
                        description=str(item.get("description", "") or ""),
                        unit=str(item.get("unit", "") or ""),
                    )
                )
            else:
                raise SchemaError(f"invalid feature entry: {item!r}")
        return cls(
            features=tuple(features),
            target=str(target),
            class_names=tuple(str(c) for c in class_names),
            task=data.get("task", "classification"),
        )

    # ---------------------------------------------------------------- validation
    def validate_frame(self, df: pd.DataFrame, *, require_target: bool = False) -> pd.DataFrame:
        """Return a validated copy of ``df``.

        * Columns are ordered ``[features..., target?]``; extra columns are dropped.
        * Feature columns are coerced to ``float64``. Values that were already
          missing stay ``NaN``; values that cannot be parsed as numbers are errors.
        * The target column (kept when present, required when ``require_target``)
          is encoded to integer class indices. Class names and indices are both
          accepted. Unlabeled rows are allowed only when ``require_target`` is false,
          in which case the column uses the nullable ``Int64`` dtype.

        Raises :class:`SchemaError` listing *every* missing or non-numeric column.
        """
        if not isinstance(df, pd.DataFrame):
            raise SchemaError(f"expected a pandas DataFrame, got {type(df).__name__}")
        missing = [name for name in self.feature_names if name not in df.columns]
        if require_target and self.target not in df.columns:
            missing.append(self.target)

        out = pd.DataFrame(index=df.index)
        non_numeric: list[str] = []
        for name in self.feature_names:
            if name not in df.columns:
                continue
            column = df[name]
            if column.dtype == bool:
                column = column.astype(float)
            coerced = pd.to_numeric(column, errors="coerce")
            if bool((coerced.isna() & column.notna()).any()):
                non_numeric.append(name)
                continue
            out[name] = coerced.astype("float64")

        problems: list[str] = []
        if missing:
            problems.append(f"missing columns: {', '.join(missing)}")
        if non_numeric:
            problems.append(f"non-numeric columns: {', '.join(non_numeric)}")
        if problems:
            raise SchemaError("; ".join(problems), missing=missing, non_numeric=non_numeric)

        if self.target in df.columns:
            labels = df[self.target]
            labeled = labels.notna()
            if require_target and not bool(labeled.all()):
                raise SchemaError(
                    f"target column {self.target!r} has {int((~labeled).sum())} missing labels",
                    missing=[self.target],
                )
            if bool(labeled.all()):
                out[self.target] = self.encode_labels(labels.tolist())
            else:
                encoded = pd.Series(pd.NA, index=df.index, dtype="Int64")
                if bool(labeled.any()):
                    encoded[labeled] = self.encode_labels(labels[labeled].tolist())
                out[self.target] = encoded
        return out

    # ------------------------------------------------------------------- labels
    def encode_labels(self, labels: Iterable[Any]) -> np.ndarray:
        """Map class names *or* integer indices to integer indices.

        Strings are matched against ``class_names`` first, then parsed as an index
        (``"1"``). Integral floats (``1.0``) are accepted. Every unknown label is
        reported in one :class:`SchemaError`.
        """
        encoded: list[int] = []
        invalid: list[str] = []
        for label in labels:
            idx = self._encode_one(label)
            if idx is None:
                invalid.append(repr(label))
                encoded.append(-1)
            else:
                encoded.append(idx)
        if invalid:
            unique = list(dict.fromkeys(invalid))
            raise SchemaError(
                f"unknown labels for target {self.target!r}: {', '.join(unique[:20])}"
                f" (expected one of {', '.join(self.class_names)} or 0..{self.n_classes - 1})",
                invalid_labels=unique,
            )
        return np.asarray(encoded, dtype=np.int64)

    def _encode_one(self, label: Any) -> int | None:
        if isinstance(label, str):
            if label in self._class_index:
                return self._class_index[label]
            stripped = label.strip()
            if stripped in self._class_index:
                return self._class_index[stripped]
            try:
                return self._index_if_valid(int(stripped))
            except ValueError:
                return None
        if isinstance(label, bool | np.bool_):
            return None
        if isinstance(label, numbers.Integral):
            return self._index_if_valid(int(label))
        if isinstance(label, numbers.Real):
            value = float(label)
            if math.isfinite(value) and value.is_integer():
                return self._index_if_valid(int(value))
        return None

    def _index_if_valid(self, idx: int) -> int | None:
        return idx if 0 <= idx < self.n_classes else None

    def decode_labels(self, idx: Iterable[Any]) -> list[str]:
        """Map integer indices (or class names) to class names."""
        return [self.class_names[i] for i in self.encode_labels(idx)]
