"""Metric metadata shared by the promotion gate, the services and the API.

Deliberately free of heavy imports (no scikit-learn), so the web layer can validate policies
without loading the ML stack. :mod:`driftwise.core.evaluation` computes these metrics.
"""

from __future__ import annotations

__all__ = ["METRICS", "METRIC_DIRECTIONS", "higher_is_better"]

#: ``True`` when a larger value is better, for every metric ``evaluate()`` reports. This is the
#: single source of metric direction: the gate, its guardrails, policy validation and the UI.
METRIC_DIRECTIONS: dict[str, bool] = {
    "accuracy": True,
    "f1_macro": True,
    "precision_macro": True,
    "recall_macro": True,
    "roc_auc_ovr": True,
    "log_loss": False,
}

#: Metric names in display order.
METRICS: tuple[str, ...] = tuple(METRIC_DIRECTIONS)


def higher_is_better(metric: str) -> bool:
    """Direction of ``metric`` (unknown metrics are treated as higher-is-better)."""
    return METRIC_DIRECTIONS.get(metric, True)
