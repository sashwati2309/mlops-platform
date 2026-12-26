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
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = [
    "MAX_FEATURE_MAGNITUDE",
    "DatasetSchema",
    "FeatureSpec",
    "SchemaError",
    "canonical_label",
]

#: Largest feature magnitude a model can score. scikit-learn's tree ensembles cast inputs to
#: float32 and refuse anything beyond its range ("value too large for dtype('float32')"), so
#: values above this are rejected up front instead of failing deep inside a prediction or a fit.
MAX_FEATURE_MAGNITUDE = float(np.finfo(np.float32).max)

_INTEGER_TEXT = re.compile(r"-?\d+")


def canonical_label(value: Any) -> str | None:
    """The text a label is matched by: ``1``, ``1.0``, ``"1"`` and ``" 1 "`` all become ``"1"``.

    Strings are stripped; integral numbers (and numeric strings such as ``"2.0"``) are written as
    integers; other finite numbers use ``str(float)``. Booleans, ``NaN``, infinities, ``None`` and
    any other type have no canonical form (``None``), so they never match a class.
    """
    if isinstance(value, bool | np.bool_):
        return None
    if isinstance(value, str):
        text = value.strip()
        try:
            number = float(text)
        except ValueError:
            return text or None
        if math.isfinite(number) and number.is_integer() and "e" not in text.lower():
            return str(int(number))
        return text or None
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        return str(int(number)) if number.is_integer() else str(number)
    return None


def _is_number_text(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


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
    _numeric_names: bool = field(default=False, init=False, repr=False, compare=False, hash=False)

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
        index: dict[str, int] = {}
        for i, name in enumerate(self.class_names):
            key = canonical_label(name)
            if key is None or key in index:
                raise SchemaError(
                    f"class names must be unique and non-empty (conflict at {name!r})"
                )
            index[key] = i
        object.__setattr__(self, "_class_index", index)
        # When any class *name* is itself a number (labels such as 1/2 or 3..8 straight from a
        # CSV), a bare integer label must mean that name, never a position: accepting both would
        # make "1" ambiguous between class "1" and the class at index 1.
        object.__setattr__(self, "_numeric_names", any(_is_number_text(k) for k in index))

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
          is encoded to integer class indices (raw labels, read as by
          :meth:`encode_labels`). Unlabeled rows are allowed only when ``require_target`` is false,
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
            if labels.dtype == bool:  # a True/False column read from a CSV: classes "True"/"False"
                labels = labels.map(str)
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
    @property
    def accepts_indices(self) -> bool:
        """Whether bare integers that are not class names are read as class *indices*.

        True for schemas whose class names are words (``setosa``, ``malignant``): ``0`` then means
        the first class, which is how the built-in datasets encode their targets. False as soon
        as any class name is a number, where only the names themselves are accepted.
        """
        return not self._numeric_names

    def encode_labels(self, labels: Iterable[Any]) -> np.ndarray:
        """Map raw labels (class names, or indices where allowed) to integer indices.

        Every label is first matched by name, after normalisation (:func:`canonical_label`: a
        label ``1``, ``1.0`` or ``" 1 "`` matches the class named ``"1"``). Only when no class name
        is numeric (:attr:`accepts_indices`) are other integers read as positions (``2`` → the
        third class). Booleans are never labels. Every unknown label is reported in one
        :class:`SchemaError`.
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
            expected = ", ".join(self.class_names)
            if self.accepts_indices:
                expected += f" or an index 0..{self.n_classes - 1}"
            raise SchemaError(
                f"unknown labels for target {self.target!r}: {', '.join(unique[:20])}"
                f" (expected one of {expected})",
                invalid_labels=unique,
            )
        return np.asarray(encoded, dtype=np.int64)

    def validate_indices(self, idx: Iterable[Any]) -> np.ndarray:
        """Check already-encoded class indices (model predictions, stored ``class_index``).

        Unlike :meth:`encode_labels` the values are positions, never names: ``1`` is the second
        class even when the class names are numbers. Raises :class:`SchemaError` for anything
        that is not an integer in ``0..n_classes-1``.
        """
        out: list[int] = []
        invalid: list[str] = []
        for value in idx:
            index: int | None = None
            if isinstance(value, numbers.Integral) and not isinstance(value, bool | np.bool_):
                index = self._index_if_valid(int(value))
            elif isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_):
                number = float(value)
                if math.isfinite(number) and number.is_integer():
                    index = self._index_if_valid(int(number))
            if index is None:
                invalid.append(repr(value))
                out.append(-1)
            else:
                out.append(index)
        if invalid:
            unique = list(dict.fromkeys(invalid))
            raise SchemaError(
                f"invalid class indices: {', '.join(unique[:20])} "
                f"(expected 0..{self.n_classes - 1})",
                invalid_labels=unique,
            )
        return np.asarray(out, dtype=np.int64)

    def _encode_one(self, label: Any) -> int | None:
        key = canonical_label(label)
        if key is None:
            return None
        if key in self._class_index:
            return self._class_index[key]
        if self.accepts_indices and _INTEGER_TEXT.fullmatch(key):
            return self._index_if_valid(int(key))
        return None

    def _index_if_valid(self, idx: int) -> int | None:
        return idx if 0 <= idx < self.n_classes else None

    def decode_labels(self, idx: Iterable[Any]) -> list[str]:
        """Map encoded class indices to class names (strings are looked up as names).

        Integers are always positions here (see :meth:`validate_indices`); use
        :meth:`encode_labels` first for raw labels whose meaning depends on the schema.
        """
        return [self.class_names[i] for i in self.indices_of(idx)]

    def indices_of(self, values: Iterable[Any]) -> np.ndarray:
        """Class indices for predictions given as class names (strings) or positions (integers)."""
        positions: list[int] = []
        for value in values:
            if isinstance(value, str):
                positions.append(int(self.encode_labels([value])[0]))
            else:
                positions.append(int(self.validate_indices([value])[0]))
        return np.asarray(positions, dtype=np.int64)

    def label_names(self, labels: Iterable[Any]) -> list[str]:
        """Class names for raw labels (as accepted by :meth:`encode_labels`)."""
        return [self.class_names[i] for i in self.encode_labels(labels)]
