"""Built-in datasets, splitting, profiling and the closed-loop training frame.

The three built-in datasets come from scikit-learn and are reshaped into tidy
frames with ``snake_case`` feature columns, human-readable class names, feature
descriptions and units. :func:`build_training_frame` is the heart of the
"learn from production" step: it merges the model's reference data with labeled
production rows while capping how much production data can dominate.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from sklearn import datasets as sk_datasets
from sklearn.model_selection import train_test_split

from driftwise.core.schema import DatasetSchema, FeatureSpec, SchemaError, canonical_label

__all__ = [
    "BUILTIN_DATASETS",
    "SOURCE_COLUMN",
    "SOURCE_PRODUCTION",
    "SOURCE_REFERENCE",
    "BuiltinDatasetInfo",
    "build_training_frame",
    "describe_builtin",
    "feedback_cap",
    "infer_schema",
    "load_builtin",
    "profile",
    "snake_case",
    "split",
]

SOURCE_COLUMN = "_source"
SOURCE_REFERENCE = "reference"
SOURCE_PRODUCTION = "production"

BUILTIN_DATASETS: dict[str, str] = {
    "iris": "Iris flowers",
    "wine": "Wine cultivars",
    "breast_cancer": "Breast cancer diagnosis",
}


@dataclass(frozen=True)
class BuiltinDatasetInfo:
    """Catalogue entry for a built-in dataset (used by the API and console)."""

    name: str
    title: str
    description: str
    target: str
    class_names: tuple[str, ...]
    n_rows: int
    n_features: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "target": self.target,
            "class_names": list(self.class_names),
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "source": self.source,
        }


# --------------------------------------------------------------------------- helpers
_UNIT_RE = re.compile(r"\(([^)]*)\)")


def snake_case(name: str) -> str:
    """Turn a human column name into ``snake_case``.

    Parenthesised units are dropped: ``"sepal length (cm)"`` -> ``"sepal_length"``,
    ``"od280/od315_of_diluted_wines"`` -> ``"od280_od315_of_diluted_wines"``.
    """
    without_units = _UNIT_RE.sub("", name)
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", without_units).strip("_").lower()
    return re.sub(r"_+", "_", cleaned)


_IRIS_DESCRIPTIONS = {
    "sepal_length": "Length of the sepal (the green leaf-like outer part of the flower).",
    "sepal_width": "Width of the sepal.",
    "petal_length": "Length of the petal.",
    "petal_width": "Width of the petal.",
}

_WINE_FEATURES: dict[str, tuple[str, str]] = {
    "alcohol": ("Alcohol content of the wine.", "% vol"),
    "malic_acid": ("Malic acid concentration; gives green-apple sourness.", "g/L"),
    "ash": ("Inorganic residue left after incineration.", "g/L"),
    "alcalinity_of_ash": ("Alkalinity of the ash.", ""),
    "magnesium": ("Magnesium concentration.", "mg/L"),
    "total_phenols": ("Total phenolic compounds (antioxidants, colour, bitterness).", ""),
    "flavanoids": ("Flavonoid phenols, a major driver of taste and colour.", ""),
    "nonflavanoid_phenols": ("Phenols that are not flavonoids.", ""),
    "proanthocyanins": ("Condensed tannins that give astringency.", ""),
    "color_intensity": ("Colour intensity measured by absorbance.", ""),
    "hue": ("Hue of the wine relative to a reference.", ""),
    "od280_od315_of_diluted_wines": (
        "Ratio of absorbance at 280 nm and 315 nm; a protein-content indicator.",
        "ratio",
    ),
    "proline": ("Proline amino-acid concentration.", "mg/L"),
}

_CANCER_BASE: dict[str, tuple[str, str]] = {
    "radius": ("radius (mean distance from the centre to points on the perimeter)", "px"),
    "texture": ("texture (standard deviation of grey-scale values)", ""),
    "perimeter": ("perimeter", "px"),
    "area": ("area", "px²"),
    "smoothness": ("smoothness (local variation in radius lengths)", ""),
    "compactness": ("compactness (perimeter² / area - 1.0)", ""),
    "concavity": ("concavity (severity of concave portions of the contour)", ""),
    "concave_points": ("number of concave portions of the contour", ""),
    "symmetry": ("symmetry", ""),
    "fractal_dimension": ('fractal dimension ("coastline approximation" - 1)', ""),
}

_CANCER_STATS = {
    "mean": "Mean {what} across the cell nuclei in the image.",
    "error": "Standard error of the {what} across the cell nuclei.",
    "worst": "Mean of the three largest values of the {what} across the cell nuclei.",
}


def _iris_specs(raw_names: list[str]) -> list[FeatureSpec]:
    specs = []
    for raw in raw_names:
        name = snake_case(raw)
        unit_match = _UNIT_RE.search(raw)
        specs.append(
            FeatureSpec(
                name=name,
                description=_IRIS_DESCRIPTIONS.get(name, ""),
                unit=unit_match.group(1) if unit_match else "",
            )
        )
    return specs


def _wine_specs(raw_names: list[str]) -> list[FeatureSpec]:
    specs = []
    for raw in raw_names:
        name = snake_case(raw)
        description, unit = _WINE_FEATURES.get(name, ("", ""))
        specs.append(FeatureSpec(name=name, description=description, unit=unit))
    return specs


def _cancer_specs(raw_names: list[str]) -> list[FeatureSpec]:
    specs = []
    for raw in raw_names:
        name = snake_case(raw)  # "mean radius" / "radius error" / "worst radius"
        if name.startswith("mean_"):
            stat, base = "mean", name.removeprefix("mean_")
        elif name.startswith("worst_"):
            stat, base = "worst", name.removeprefix("worst_")
        elif name.endswith("_error"):
            stat, base = "error", name.removesuffix("_error")
        else:  # pragma: no cover - sklearn always uses one of the three forms
            stat, base = "", name
        what, unit = _CANCER_BASE.get(base, (base.replace("_", " "), ""))
        template = _CANCER_STATS.get(stat, "{what}")
        specs.append(FeatureSpec(name=name, description=template.format(what=what), unit=unit))
    return specs


@dataclass(frozen=True)
class _BuiltinSpec:
    loader: Callable[..., Any]
    target: str
    class_names: tuple[str, ...]
    feature_builder: Callable[[list[str]], list[FeatureSpec]]
    description: str
    source: str


_BUILTINS: dict[str, _BuiltinSpec] = {
    "iris": _BuiltinSpec(
        loader=sk_datasets.load_iris,
        target="species",
        class_names=("setosa", "versicolor", "virginica"),
        feature_builder=_iris_specs,
        description=(
            "Fisher's classic dataset: sepal and petal measurements of 150 iris flowers "
            "from three species. Small, clean and perfect for demonstrating the loop."
        ),
        source="R. A. Fisher (1936), via scikit-learn",
    ),
    "wine": _BuiltinSpec(
        loader=sk_datasets.load_wine,
        target="cultivar",
        class_names=("cultivar_a", "cultivar_b", "cultivar_c"),
        feature_builder=_wine_specs,
        description=(
            "Chemical analysis of 178 Italian wines grown in the same region from three "
            "different cultivars."
        ),
        source="UCI Machine Learning Repository, via scikit-learn",
    ),
    "breast_cancer": _BuiltinSpec(
        loader=sk_datasets.load_breast_cancer,
        target="diagnosis",
        class_names=("malignant", "benign"),
        feature_builder=_cancer_specs,
        description=(
            "Breast Cancer Wisconsin (Diagnostic): 30 features computed from digitised "
            "images of fine-needle aspirates of 569 breast masses."
        ),
        source="UCI Machine Learning Repository, via scikit-learn",
    ),
}


@lru_cache(maxsize=len(_BUILTINS))
def _load_cached(name: str) -> tuple[pd.DataFrame, DatasetSchema]:
    spec = _BUILTINS[name]
    bunch = spec.loader()
    raw_names = [str(n) for n in bunch.feature_names]
    features = spec.feature_builder(raw_names)
    frame = pd.DataFrame(
        np.asarray(bunch.data, dtype=np.float64), columns=[f.name for f in features]
    )
    frame[spec.target] = np.asarray(bunch.target, dtype=np.int64)
    schema = DatasetSchema(
        features=tuple(features), target=spec.target, class_names=spec.class_names
    )
    return frame, schema


def load_builtin(name: str) -> tuple[pd.DataFrame, DatasetSchema]:
    """Load a built-in dataset as ``(frame, schema)``.

    The frame has ``snake_case`` feature columns (``float64``) and an integer
    target column. Raises ``KeyError`` for unknown names.
    """
    if name not in _BUILTINS:
        raise KeyError(f"unknown builtin dataset {name!r}; choose from {sorted(_BUILTINS)}")
    frame, schema = _load_cached(name)
    return frame.copy(), schema


def describe_builtin(name: str) -> BuiltinDatasetInfo:
    """Catalogue information about a built-in dataset (raises ``KeyError``)."""
    frame, schema = load_builtin(name)
    spec = _BUILTINS[name]
    return BuiltinDatasetInfo(
        name=name,
        title=BUILTIN_DATASETS[name],
        description=spec.description,
        target=schema.target,
        class_names=schema.class_names,
        n_rows=len(frame),
        n_features=len(schema.features),
        source=spec.source,
    )


def infer_schema(
    df: pd.DataFrame, target: str, *, class_names: list[str] | None = None
) -> DatasetSchema:
    """Infer a schema for an uploaded frame: every numeric column except ``target``.

    Class names default to the unique target values in their canonical text form
    (:func:`~driftwise.core.schema.canonical_label`: ``1.0`` → ``"1"``), sorted numerically when
    every value is a number and alphabetically otherwise. A ``True``/``False`` column becomes the
    classes ``"False"`` and ``"True"``.
    """
    if target not in df.columns:
        raise SchemaError(f"target column {target!r} not found", missing=[target])
    features = [
        FeatureSpec(name=str(col))
        for col in df.columns
        if col != target
        and col != SOURCE_COLUMN
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]
    if class_names is None:
        column = df[target].dropna()
        if pd.api.types.is_bool_dtype(column):
            column = column.map(str)
        names = list(dict.fromkeys(canonical_label(v) or str(v) for v in column.tolist()))
        if all(_is_number(n) for n in names):
            class_names = sorted(names, key=float)
        else:
            class_names = sorted(names)
    return DatasetSchema(features=tuple(features), target=target, class_names=tuple(class_names))


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


# ----------------------------------------------------------------------------- split
def split(
    df: pd.DataFrame, schema: DatasetSchema, *, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split (falls back to a plain split when a class is too rare)."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if len(df) < 2:
        raise ValueError("need at least two rows to split")
    labels = df[schema.target] if schema.target in df.columns else None
    stratify = None
    if labels is not None:
        counts = labels.value_counts()
        n_test = int(np.ceil(test_size * len(df)))
        n_train = len(df) - n_test
        if counts.min() >= 2 and n_test >= len(counts) and n_train >= len(counts):
            stratify = labels
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=stratify
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ------------------------------------------------------------------ training frame
def feedback_cap(n_reference: int, max_feedback_fraction: float = 0.7, *, available: int) -> int:
    """How many of ``available`` production rows :func:`build_training_frame` keeps (the newest)."""
    if max_feedback_fraction >= 1.0:
        return available
    cap = int(np.floor(max_feedback_fraction * n_reference / (1.0 - max_feedback_fraction) + 1e-9))
    return min(cap, available)


def build_training_frame(
    reference: pd.DataFrame,
    feedback: pd.DataFrame | None,
    schema: DatasetSchema,
    *,
    max_feedback_fraction: float = 0.7,
) -> pd.DataFrame:
    """Merge reference training data with labeled production rows (feedback).

    ``feedback`` holds feature columns plus the target column, given as class
    names or indices; unlabeled rows are ignored. Rows are assumed to be in
    chronological order unless a ``created_at`` (or ``label_at``) column is
    present, in which case it is used.

    Production rows may make up at most ``max_feedback_fraction`` of the result.
    When there are more, the **newest** rows are kept and the oldest left out, so
    the model learns the current distribution without forgetting the reference.

    The returned frame has columns ``[features..., target, "_source"]`` where the target holds
    class *names* and ``_source`` is ``"reference"`` or ``"production"``.
    """
    if not 0.0 <= max_feedback_fraction <= 1.0:
        raise ValueError(f"max_feedback_fraction must be in [0, 1], got {max_feedback_fraction}")
    ref = schema.validate_frame(reference, require_target=True).reset_index(drop=True)
    ref[SOURCE_COLUMN] = SOURCE_REFERENCE

    prod = pd.DataFrame(columns=[*schema.feature_names, schema.target])
    if feedback is not None and len(feedback) > 0:
        fb = feedback
        for time_col in ("created_at", "label_at"):
            if time_col in fb.columns:
                fb = fb.sort_values(time_col, kind="stable")
                break
        if schema.target not in fb.columns:
            raise SchemaError(
                f"feedback is missing the target column {schema.target!r}",
                missing=[schema.target],
            )
        fb = fb[fb[schema.target].notna()]
        prod = schema.validate_frame(fb, require_target=True).reset_index(drop=True)

    cap = feedback_cap(len(ref), max_feedback_fraction, available=len(prod))
    if len(prod) > cap:
        prod = prod.iloc[len(prod) - cap :] if cap > 0 else prod.iloc[0:0]
    prod = prod.copy()
    prod[SOURCE_COLUMN] = SOURCE_PRODUCTION

    frames = [frame for frame in (ref, prod) if len(frame) > 0]
    if not frames:
        raise ValueError("training frame is empty: no reference rows and no usable feedback")
    merged = pd.concat(frames, ignore_index=True)
    # Labels leave as class names, never positions: a frame can then be validated again by any
    # public function (train, evaluate) without "1" meaning both class "1" and index 1.
    names = np.asarray(schema.class_names, dtype=object)
    merged[schema.target] = names[merged[schema.target].astype(np.int64).to_numpy()]
    for name in schema.feature_names:
        merged[name] = merged[name].astype(np.float64)
    merged[SOURCE_COLUMN] = merged[SOURCE_COLUMN].astype(object)
    return merged[[*schema.feature_names, schema.target, SOURCE_COLUMN]]


# --------------------------------------------------------------------------- profile
def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _histogram(values: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """``np.histogram``, or no bins when the value range overflows float64 (e.g. ±1e308)."""
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            counts, edges = np.histogram(values, bins=bins)
        except ValueError:  # "Too many bins for data range"
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    if not np.isfinite(edges).all():
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    return counts, edges


def profile(df: pd.DataFrame, schema: DatasetSchema, *, bins: int = 10) -> dict[str, Any]:
    """Summary statistics for a dataset, JSON-safe (``NaN`` becomes ``None``).

    Returns ``{"n_rows", "n_cols", "features": {name: {mean, std, min, p25, p50,
    p75, max, missing, histogram: {bin_edges, counts}}}, "target": {class: count} | None}``.
    Feature columns absent from ``df`` are skipped; non-numeric and infinite values
    count as missing.
    """
    features: dict[str, Any] = {}
    for name in schema.feature_names:
        if name not in df.columns:
            continue
        values = pd.to_numeric(df[name], errors="coerce").astype("float64")
        values = values.where(np.isfinite(values))  # +/-inf counts as missing
        present = values.dropna().to_numpy()
        if present.size:
            counts, edges = _histogram(present, bins)
            # Extreme magnitudes (1e308) overflow sums and spreads: those stats become None.
            with np.errstate(over="ignore", invalid="ignore"):
                quantiles = np.quantile(present, [0.25, 0.5, 0.75])
                stats = {
                    "mean": _finite_or_none(present.mean()),
                    "std": _finite_or_none(present.std(ddof=1)) if present.size > 1 else None,
                    "min": _finite_or_none(np.min(present)),
                    "p25": _finite_or_none(quantiles[0]),
                    "p50": _finite_or_none(quantiles[1]),
                    "p75": _finite_or_none(quantiles[2]),
                    "max": _finite_or_none(np.max(present)),
                }
            histogram = {
                "bin_edges": [float(e) for e in edges],
                "counts": [int(c) for c in counts],
            }
        else:
            stats = dict.fromkeys(("mean", "std", "min", "p25", "p50", "p75", "max"))
            histogram = {"bin_edges": [], "counts": []}
        features[name] = {
            **stats,
            "missing": int(values.isna().sum()),
            "histogram": histogram,
        }

    target: dict[str, int] | None = None
    if schema.target in df.columns:
        labels = df[schema.target].dropna()
        target = dict.fromkeys(schema.class_names, 0)
        if pd.api.types.is_bool_dtype(labels):
            labels = labels.map(str)
        try:
            names = schema.label_names(labels.tolist())
        except SchemaError:
            names = [str(v) for v in labels.tolist()]
        for label in names:
            target[label] = target.get(label, 0) + 1

    return {
        "n_rows": len(df),
        "n_cols": int(df.shape[1]),
        "features": features,
        "target": target,
    }
