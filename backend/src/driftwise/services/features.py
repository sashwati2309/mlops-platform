"""Feature switches: optional parts of Driftwise that an admin can turn on and off.

The core (models, jobs, monitoring, datasets, activity, sign-in) has no switch. A switch is
resolved in this order: ``DRIFTWISE_FEATURES`` (which also locks it), the value saved by an admin,
the default below. Routes of an optional part use ``Depends(require_feature("key"))``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import FeatureSwitch
from driftwise.errors import ConflictError, NotFoundError, PermissionDeniedError
from driftwise.services import events

if TYPE_CHECKING:
    from driftwise.config import Settings


@dataclass(frozen=True)
class Feature:
    key: str
    label: str
    description: str
    #: Parts that open a door or send data out of Driftwise start switched off.
    default: bool = True
    #: ``False`` until the part is built: it is not listed and counts as off.
    available: bool = True


FEATURES: dict[str, Feature] = {
    f.key: f
    for f in (
        Feature(
            "experiments",
            "Experiments page",
            "Browse and compare MLflow runs. Training keeps logging runs when the page is off.",
        ),
        Feature(
            "playground",
            "Playground",
            "Try a model by hand in the console. The prediction API stays on.",
        ),
        Feature(
            "system_map",
            "System map",
            "One picture of the whole loop, with the live state of every part.",
            available=False,
        ),
        Feature(
            "live",
            "Live page",
            "Traffic, latency, predictions and events as they happen.",
            available=False,
        ),
        Feature(
            "simulate_drift",
            "Simulate drift",
            "A button that sends made-up drifted traffic, to show the loop at work.",
            available=False,
        ),
        Feature(
            "connect",
            "Connect page",
            "Addresses, keys and ready-to-copy code for calling Driftwise from outside.",
            available=False,
        ),
        Feature(
            "mcp",
            "MCP server",
            "Lets AI tools such as Claude read this workspace with an API key.",
            default=False,
            available=False,
        ),
        Feature(
            "model_cards",
            "Model cards",
            "A one-page summary per version: purpose, data, scores, limits and approval.",
            available=False,
        ),
        Feature(
            "explanations",
            "Prediction explanations",
            "Shows how much each input mattered for a prediction.",
            available=False,
        ),
        Feature(
            "batch_scoring",
            "Batch predictions",
            "Upload a CSV and download it with predictions.",
            available=False,
        ),
        Feature(
            "lineage",
            "Lineage",
            "Traces a version from its data and run to its predictions and drift reports.",
            available=False,
        ),
        Feature(
            "data_checks",
            "Data checks",
            "Checks a dataset for missing values, wrong types and unusual ranges.",
            available=False,
        ),
        Feature(
            "tuning",
            "Try all algorithms",
            "One job that trains several algorithms and settings and compares them.",
            available=False,
        ),
        Feature(
            "accuracy_alerts",
            "Accuracy alerts",
            "Reacts when live accuracy falls, not only when the input data drifts.",
            available=False,
        ),
        Feature(
            "shadow",
            "Shadow testing",
            "A challenger scores live requests in the background before it is approved.",
            available=False,
        ),
        Feature(
            "notebooks",
            "Notebooks",
            "Links to a JupyterLab workspace. A notebook can run any code.",
            default=False,
            available=False,
        ),
        Feature(
            "ai_insights",
            "Insights",
            "Short explanations next to charts and tables.",
            available=False,
        ),
        Feature(
            "ai_assistant",
            "AI assistant",
            "Ask questions about this workspace. Sends data to the AI service you connect.",
            default=False,
            available=False,
        ),
    )
}


def parse_overrides(value: str) -> dict[str, bool]:
    """Parse ``"mcp=off,live=on"``. Raises ``ValueError`` on an unknown name or value."""
    out: dict[str, bool] = {}
    for item in filter(None, (part.strip() for part in value.split(","))):
        key, sep, state = (p.strip().lower() for p in item.partition("="))
        if key not in FEATURES:
            raise ValueError(f"unknown feature {key!r}; choose from {', '.join(FEATURES)}")
        if not sep or state not in ("on", "off"):
            raise ValueError(f"write {key}=on or {key}=off, not {item!r}")
        out[key] = state == "on"
    return out


def _resolve(feature: Feature, saved: FeatureSwitch | None, locks: dict[str, bool]) -> bool:
    if not feature.available:
        return False
    if feature.key in locks:
        return locks[feature.key]
    return saved.enabled if saved else feature.default


def list_features(session: Session, settings: Settings) -> list[dict[str, Any]]:
    """Every part that is built, with its current state."""
    locks = parse_overrides(settings.features)
    saved = {s.key: s for s in session.scalars(select(FeatureSwitch))}
    return [
        {
            "key": f.key,
            "label": f.label,
            "description": f.description,
            "enabled": _resolve(f, saved.get(f.key), locks),
            "default": f.default,
            "locked": f.key in locks,
            "updated_at": saved[f.key].updated_at if f.key in saved else None,
            "updated_by": saved[f.key].updated_by if f.key in saved else None,
        }
        for f in FEATURES.values()
        if f.available
    ]


def is_enabled(session: Session, settings: Settings, key: str) -> bool:
    return _resolve(
        FEATURES[key], session.get(FeatureSwitch, key), parse_overrides(settings.features)
    )


def ensure_enabled(session: Session, settings: Settings, key: str) -> None:
    """Raise ``403 feature_disabled`` when the part is switched off."""
    if not is_enabled(session, settings, key):
        raise PermissionDeniedError(
            f"{FEATURES[key].label} is switched off in this workspace",
            code="feature_disabled",
            details={"feature": key},
        )


def set_enabled(
    session: Session, settings: Settings, key: str, enabled: bool, *, actor: str
) -> dict[str, Any]:
    feature = FEATURES.get(key)
    if feature is None or not feature.available:
        raise NotFoundError(f"Feature {key!r} not found")
    if key in parse_overrides(settings.features):
        raise ConflictError(
            f"{feature.label} is fixed by the server setting DRIFTWISE_FEATURES",
            code="feature_locked",
            details={"feature": key},
        )
    if is_enabled(session, settings, key) != enabled:
        row = session.get(FeatureSwitch, key) or FeatureSwitch(key=key)
        row.enabled, row.updated_at, row.updated_by = enabled, utcnow(), actor
        session.add(row)
        events.emit(
            session,
            "feature.changed",
            f"{feature.label} switched {'on' if enabled else 'off'}",
            payload={"feature": key, "enabled": enabled},
            actor=actor,
        )
    return next(f for f in list_features(session, settings) if f["key"] == key)
