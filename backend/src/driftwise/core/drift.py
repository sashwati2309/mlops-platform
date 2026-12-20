"""Native drift detection: KS test, PSI and Jensen-Shannon distance per feature.

Driftwise does not depend on a heavy monitoring library for its core loop. The
three statistics below are well understood, cheap to compute and easy to explain
in a UI. See ``docs/ml-core.md`` for the formulas and the decision rule.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.special import rel_entr

from driftwise.core.schema import DatasetSchema

__all__ = [
    "PREDICTION_FEATURE",
    "DriftResult",
    "DriftThresholds",
    "FeatureDrift",
    "compute_drift",
    "export_evidently_html",
    "js_distance",
    "psi",
    "to_json_safe",
]

#: Name used for the prediction-drift entry.
PREDICTION_FEATURE = "prediction"
#: Probability floor used to smooth empty bins before taking logarithms.
PSI_EPSILON = 1e-4
#: Number of equal-width bins in the UI overlay histograms.
HISTOGRAM_BINS = 20


@dataclass(frozen=True)
class DriftThresholds:
    """Decision thresholds.

    A feature drifts when ``psi >= psi`` **or** when the KS test rejects
    (``p_value < ks_pvalue``) *and* the shift is material (``psi >= psi_min_for_ks``).
    The dataset drifts when the share of drifted features is ``>= drift_share``.
    """

    ks_pvalue: float = 0.05
    psi: float = 0.2
    psi_min_for_ks: float = 0.1
    drift_share: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.ks_pvalue < 1.0:
            raise ValueError(f"ks_pvalue must be in (0, 1), got {self.ks_pvalue}")
        if self.psi <= 0 or self.psi_min_for_ks < 0:
            raise ValueError("psi thresholds must be positive")
        if not 0.0 < self.drift_share <= 1.0:
            raise ValueError(f"drift_share must be in (0, 1], got {self.drift_share}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def is_drifted(self, *, p_value: float, psi_value: float) -> bool:
        """Apply the per-feature decision rule (NaN statistics never drift)."""
        if math.isnan(psi_value):
            return False
        if psi_value >= self.psi:
            return True
        return (
            (not math.isnan(p_value))
            and p_value < self.ks_pvalue
            and (psi_value >= self.psi_min_for_ks)
        )


@dataclass
class FeatureDrift:
    """Drift statistics for one feature (or for the predicted class distribution)."""

    feature: str
    ks_statistic: float
    p_value: float
    psi: float
    js_distance: float
    drifted: bool
    reference_stats: dict[str, float]
    current_stats: dict[str, float]
    histogram: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(to_json_safe(asdict(self)))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureDrift:
        return cls(
            feature=str(data["feature"]),
            ks_statistic=_float(data.get("ks_statistic")),
            p_value=_float(data.get("p_value")),
            psi=_float(data.get("psi")),
            js_distance=_float(data.get("js_distance")),
            drifted=bool(data.get("drifted", False)),
            reference_stats={
                k: _float(v) for k, v in dict(data.get("reference_stats") or {}).items()
            },
            current_stats={k: _float(v) for k, v in dict(data.get("current_stats") or {}).items()},
            histogram=dict(data.get("histogram") or {}),
        )


@dataclass
class DriftResult:
    """Outcome of :func:`compute_drift`."""

    dataset_drift: bool
    drift_share: float
    n_drifted: int
    n_features: int
    n_reference: int
    n_current: int
    features: list[FeatureDrift]
    prediction_drift: FeatureDrift | None = None
    thresholds: DriftThresholds = field(default_factory=DriftThresholds)

    @property
    def drifted_features(self) -> list[str]:
        return [f.feature for f in self.features if f.drifted]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict: ``NaN``/``inf`` become ``None``, numpy scalars become Python."""
        return {
            "dataset_drift": bool(self.dataset_drift),
            "drift_share": to_json_safe(self.drift_share),
            "n_drifted": int(self.n_drifted),
            "n_features": int(self.n_features),
            "n_reference": int(self.n_reference),
            "n_current": int(self.n_current),
            "drifted_features": self.drifted_features,
            "features": [f.to_dict() for f in self.features],
            "prediction_drift": self.prediction_drift.to_dict() if self.prediction_drift else None,
            "thresholds": self.thresholds.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DriftResult:
        """Rebuild a result stored with :meth:`to_dict` (``None`` reads back as ``NaN``)."""
        prediction = data.get("prediction_drift")
        thresholds = data.get("thresholds")
        return cls(
            dataset_drift=bool(data["dataset_drift"]),
            drift_share=_float(data["drift_share"]),
            n_drifted=int(data["n_drifted"]),
            n_features=int(data["n_features"]),
            n_reference=int(data["n_reference"]),
            n_current=int(data["n_current"]),
            features=[FeatureDrift.from_dict(f) for f in data.get("features", [])],
            prediction_drift=FeatureDrift.from_dict(prediction) if prediction else None,
            thresholds=DriftThresholds(**thresholds) if thresholds else DriftThresholds(),
        )


# ----------------------------------------------------------------------------- helpers
def _float(value: Any) -> float:
    return float("nan") if value is None else float(value)


def to_json_safe(value: Any) -> Any:
    """Recursively convert numpy types to Python and non-finite floats to ``None``."""
    if isinstance(value, Mapping):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [to_json_safe(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _clean(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).ravel()
    return array[np.isfinite(array)]


def _quantile_cuts(reference: np.ndarray, bins: int) -> np.ndarray:
    """Interior bin cut points from reference quantiles (outer bins are open-ended)."""
    if bins < 2:
        raise ValueError(f"bins must be >= 2, got {bins}")
    low, high = float(np.min(reference)), float(np.max(reference))
    if low == high:  # constant reference: isolate the constant in its own bin
        step = max(abs(low), 1.0) * 1e-9
        return np.array([low - step, low + step])
    quantiles = np.quantile(reference, np.linspace(0.0, 1.0, bins + 1))[1:-1]
    # Move each cut to the midpoint between neighbouring distinct reference values so
    # that tied (rounded/discrete) measurements never sit exactly on a bin edge.
    distinct = np.unique(reference)
    upper = np.searchsorted(distinct, quantiles, side="right")
    valid = upper < distinct.size
    cuts = (distinct[upper[valid] - 1] + distinct[upper[valid]]) / 2.0
    return np.unique(cuts)


def _bin_proportions(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(cuts, values, side="right"), minlength=cuts.size + 1)
    return counts.astype(np.float64) / max(values.size, 1)


def _psi_from_proportions(ref: np.ndarray, cur: np.ndarray, eps: float = PSI_EPSILON) -> float:
    ref = np.clip(ref, eps, None)
    cur = np.clip(cur, eps, None)
    return float(max(np.sum((cur - ref) * np.log(cur / ref)), 0.0))


def _js_from_proportions(ref: np.ndarray, cur: np.ndarray) -> float:
    """Jensen-Shannon distance with base-2 logs, in [0, 1].

    Equivalent to ``scipy.spatial.distance.jensenshannon(ref, cur, base=2)`` but
    clamps tiny negative rounding errors that would otherwise produce ``NaN``.
    """
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    mid = 0.5 * (ref + cur)
    divergence = 0.5 * (np.sum(rel_entr(ref, mid)) + np.sum(rel_entr(cur, mid))) / math.log(2)
    return float(min(math.sqrt(max(divergence, 0.0)), 1.0))


def psi(reference: Any, current: Any, bins: int = 10) -> float:
    """Population Stability Index of ``current`` against ``reference``.

    Bins are reference quantiles (so each holds ~1/``bins`` of the reference),
    empty bins are smoothed with :data:`PSI_EPSILON`. Always ``>= 0``; values
    above 0.2 are conventionally treated as a significant shift.
    """
    ref, cur = _clean(reference), _clean(current)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("psi needs at least one finite value in each sample")
    cuts = _quantile_cuts(ref, bins)
    return _psi_from_proportions(_bin_proportions(ref, cuts), _bin_proportions(cur, cuts))


def js_distance(reference: Any, current: Any, bins: int = 10) -> float:
    """Jensen-Shannon distance (base 2, in ``[0, 1]``) over reference-quantile bins."""
    ref, cur = _clean(reference), _clean(current)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("js_distance needs at least one finite value in each sample")
    cuts = _quantile_cuts(ref, bins)
    return _js_from_proportions(_bin_proportions(ref, cuts), _bin_proportions(cur, cuts))


def _stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return dict.fromkeys(("mean", "std", "min", "p25", "p50", "p75", "max"), float("nan"))
    q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
        "min": float(np.min(values)),
        "p25": float(q25),
        "p50": float(q50),
        "p75": float(q75),
        "max": float(np.max(values)),
    }


def _overlay_histogram(ref: np.ndarray, cur: np.ndarray, bins: int) -> dict[str, list[float]]:
    combined = np.concatenate([ref, cur])
    if combined.size == 0:
        return {"bin_edges": [], "reference": [], "current": []}
    edges = np.histogram_bin_edges(combined, bins=bins)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    return {
        "bin_edges": [float(e) for e in edges],
        "reference": [float(c) / max(ref.size, 1) for c in ref_counts],
        "current": [float(c) / max(cur.size, 1) for c in cur_counts],
    }


def _feature_drift(
    name: str, ref: np.ndarray, cur: np.ndarray, thresholds: DriftThresholds, bins: int
) -> FeatureDrift:
    if ref.size == 0 or cur.size == 0:
        ks_stat = p_value = psi_value = js_value = float("nan")
    else:
        ks = sp_stats.ks_2samp(ref, cur)
        ks_stat, p_value = float(ks.statistic), float(ks.pvalue)
        cuts = _quantile_cuts(ref, bins)
        ref_p, cur_p = _bin_proportions(ref, cuts), _bin_proportions(cur, cuts)
        psi_value = _psi_from_proportions(ref_p, cur_p)
        js_value = _js_from_proportions(ref_p, cur_p)
    return FeatureDrift(
        feature=name,
        ks_statistic=ks_stat,
        p_value=p_value,
        psi=psi_value,
        js_distance=js_value,
        drifted=thresholds.is_drifted(p_value=p_value, psi_value=psi_value),
        reference_stats=_stats(ref),
        current_stats=_stats(cur),
        histogram=_overlay_histogram(ref, cur, HISTOGRAM_BINS),
    )


def _prediction_drift(
    reference: Sequence[Any],
    current: Sequence[Any],
    schema: DatasetSchema,
    thresholds: DriftThresholds,
) -> FeatureDrift:
    """Drift of the predicted class distribution.

    ``ks_statistic`` holds the total variation distance between the two class
    distributions (the categorical analogue of the KS statistic) and ``p_value``
    the chi-square test of homogeneity.
    """
    n_classes = schema.n_classes
    ref_idx = schema.encode_labels(list(reference))
    cur_idx = schema.encode_labels(list(current))
    if ref_idx.size == 0 or cur_idx.size == 0:
        raise ValueError("prediction drift needs predictions in both samples")
    ref_counts = np.bincount(ref_idx, minlength=n_classes).astype(np.float64)
    cur_counts = np.bincount(cur_idx, minlength=n_classes).astype(np.float64)
    ref_p, cur_p = ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum()

    observed = np.vstack([ref_counts, cur_counts])
    observed = observed[:, observed.sum(axis=0) > 0]
    # With a single shared class the distributions are identical by definition.
    p_value = 1.0 if observed.shape[1] < 2 else float(sp_stats.chi2_contingency(observed).pvalue)

    psi_value = _psi_from_proportions(ref_p, cur_p)
    names = list(schema.class_names)
    return FeatureDrift(
        feature=PREDICTION_FEATURE,
        ks_statistic=float(0.5 * np.abs(ref_p - cur_p).sum()),
        p_value=p_value,
        psi=psi_value,
        js_distance=_js_from_proportions(ref_p, cur_p),
        drifted=thresholds.is_drifted(p_value=p_value, psi_value=psi_value),
        reference_stats={name: float(v) for name, v in zip(names, ref_p, strict=True)},
        current_stats={name: float(v) for name, v in zip(names, cur_p, strict=True)},
        histogram={
            "bin_edges": [i - 0.5 for i in range(n_classes + 1)],
            "labels": names,
            "reference": [float(v) for v in ref_p],
            "current": [float(v) for v in cur_p],
        },
    )


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    schema: DatasetSchema,
    thresholds: DriftThresholds | None = None,
    reference_predictions: Sequence[Any] | None = None,
    current_predictions: Sequence[Any] | None = None,
    *,
    bins: int = 10,
) -> DriftResult:
    """Compare ``current`` (e.g. recent production inputs) to ``reference``.

    Each schema feature gets a KS test, PSI, Jensen-Shannon distance, summary
    statistics and an overlay histogram (proportions over shared bin edges).
    When both prediction sequences are given (class indices or names), the
    predicted class distribution is compared as well; prediction drift is
    reported separately and does not count towards ``drift_share``.

    Raises ``ValueError`` when either frame has fewer than 2 rows.
    """
    thresholds = thresholds or DriftThresholds()
    if len(current) < 2:
        raise ValueError(f"current data needs at least 2 rows, got {len(current)}")
    if len(reference) < 2:
        raise ValueError(f"reference data needs at least 2 rows, got {len(reference)}")
    ref = schema.validate_frame(reference)
    cur = schema.validate_frame(current)

    features = [
        _feature_drift(name, _clean(ref[name]), _clean(cur[name]), thresholds, bins)
        for name in schema.feature_names
    ]
    n_drifted = sum(1 for f in features if f.drifted)
    share = n_drifted / len(features)

    prediction = None
    if reference_predictions is not None and current_predictions is not None:
        prediction = _prediction_drift(
            reference_predictions, current_predictions, schema, thresholds
        )

    return DriftResult(
        dataset_drift=share >= thresholds.drift_share,
        drift_share=share,
        n_drifted=n_drifted,
        n_features=len(features),
        n_reference=len(reference),
        n_current=len(current),
        features=features,
        prediction_drift=prediction,
        thresholds=thresholds,
    )


def export_evidently_html(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    schema: DatasetSchema,
    path: str | Path,
) -> Path:
    """Write an Evidently data-drift HTML report (optional ``[evidently]`` extra).

    Raises ``ImportError`` with an installation hint when Evidently is missing.
    The native :func:`compute_drift` remains the source of truth for decisions.
    """
    try:
        import evidently  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Evidently is not installed. Install the optional extra: "
            "pip install 'driftwise[evidently]'"
        ) from exc
    ref = schema.validate_frame(reference)[schema.feature_names]
    cur = schema.validate_frame(current)[schema.feature_names]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_evidently_report(ref, cur, out)
    return out


def _write_evidently_report(
    ref: pd.DataFrame, cur: pd.DataFrame, out: Path
) -> None:  # pragma: no cover - exercised only when the optional extra is installed
    try:  # Evidently >= 0.7
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
        snapshot.save_html(str(out))
    except ImportError:  # Evidently < 0.7
        from evidently.metric_preset import DataDriftPreset as LegacyPreset
        from evidently.report import Report as LegacyReport

        report = LegacyReport(metrics=[LegacyPreset()])
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(out))
