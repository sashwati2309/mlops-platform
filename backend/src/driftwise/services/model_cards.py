"""Model cards: one page of facts about a version, plus what editors wrote about the model.

Nothing on a card is guessed. Every fact is read from where it was recorded (the registry, the
training job, the prediction log, the drift reports) and is ``None`` when it was not.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Dataset, DriftReport, Job, MLModel, ModelCardText, Prediction
from driftwise.services import events
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

TEXT_FIELDS = ("purpose", "intended_use", "limitations")
#: Logged next to the hyperparameters, but shown elsewhere on the card (or not at all).
_NOT_HYPERPARAMS = frozenset(
    {"algorithm", "n_features", "n_classes", "n_train", "n_test"}
    | {"n_production_rows", "n_production_rows_test"}
)
_DATASET_PREFIX = "dataset."
NOT_RECORDED = "not recorded"


def get_text(session: Session, model: MLModel) -> dict[str, Any]:
    row = session.get(ModelCardText, model.name)
    if row is None:
        return {**dict.fromkeys(TEXT_FIELDS, ""), "updated_at": None, "updated_by": None}
    return {f: getattr(row, f) for f in (*TEXT_FIELDS, "updated_at", "updated_by")}


def set_text(
    session: Session, model: MLModel, texts: dict[str, str], *, actor: str
) -> dict[str, Any]:
    """Save the editors' part. Fields that are left out keep their text."""
    texts = {f: texts[f].strip() for f in TEXT_FIELDS if f in texts}
    current = get_text(session, model)
    changed = [f for f, value in texts.items() if value != current[f]]
    if changed:
        row = session.get(ModelCardText, model.name)
        if row is None:
            row = ModelCardText(model_name=model.name, **dict.fromkeys(TEXT_FIELDS, ""))
            session.add(row)
        for f in changed:
            setattr(row, f, texts[f])
        row.updated_at, row.updated_by = utcnow(), actor
        events.emit(
            session,
            "model.card_updated",
            f"Model card of {model.display_name} edited",
            model_name=model.name,
            payload={"fields": changed},
            actor=actor,
        )
    return get_text(session, model)


def build(ctx: AppContext, session: Session, model: MLModel, version: int) -> dict[str, Any]:
    """Everything on the card of one version."""
    info = model_service.version_dict(model_service.get_registry_version(ctx, model.name, version))
    params: dict[str, str] = info["params"]
    job = _training_job(session, model.name, version)
    result: dict[str, Any] = (job.result if job else None) or {}
    return {
        "model_name": model.name,
        "display_name": model.display_name,
        "description": model.description,
        "task": model.task,
        "version": version,
        "status": info["status"],
        "trained_at": info["created_at"],
        "generated_at": utcnow(),
        "text": get_text(session, model),
        "training": _training(session, model, info, job),
        "algorithm": info["algorithm"],
        "hyperparams": {
            k: v
            for k, v in params.items()
            if k not in _NOT_HYPERPARAMS and not k.startswith(_DATASET_PREFIX)
        },
        "metrics": info["metrics"],
        "champion": _champion(result),
        "gate": _gate(result),
        "approval": _approval(info),
        "drift": _drift(session, model.name, version),
        "live": _live(session, model.name, version),
    }


def _training_job(session: Session, name: str, version: int) -> Job | None:
    """The job that produced this version: it holds the comparison and the gate decision."""
    return session.scalar(
        select(Job)
        .where(
            Job.model_name == name,
            Job.type.in_(("train", "retrain_pipeline", "tune")),
            Job.status == "succeeded",
            Job.result["version"].as_integer() == version,
        )
        .order_by(Job.id.desc())
        .limit(1)
    )


def _training(
    session: Session, model: MLModel, info: dict[str, Any], job: Job | None
) -> dict[str, Any]:
    params, tags, schema = info["params"], info["tags"], model.schema or {}

    def rows(key: str) -> int | None:
        return model_service._int_or_none(params.get(key, tags.get(f"driftwise.{key}")))

    dataset_id = rows("dataset.reference_dataset_id")
    dataset = session.get(Dataset, dataset_id) if dataset_id is not None else None
    return {
        "source": params.get("dataset.source"),
        "reference_dataset_id": dataset_id,
        "reference_dataset_name": dataset.name if dataset else None,
        "n_reference_rows": rows("dataset.n_reference_rows"),
        "n_train": rows("n_train"),
        "n_test": rows("n_test"),
        "n_production_rows": rows("n_production_rows"),
        "target": schema.get("target"),
        "features": [f["name"] for f in schema.get("features", [])],
        "class_names": list(schema.get("class_names", [])),
        "trigger": info["trigger"],
        "started_by": job.created_by if job else tags.get("driftwise.actor"),
        "job_id": job.id if job else None,
    }


def _champion(result: dict[str, Any]) -> dict[str, Any] | None:
    if result.get("champion_version") is None or result.get("champion_metrics") is None:
        return None
    return {
        "version": result["champion_version"],
        "metrics": result["champion_metrics"],
        "same_data": result.get("champion_metrics_source") == "holdout",
    }


def _gate(result: dict[str, Any]) -> dict[str, Any] | None:
    decision = result.get("decision")
    if not decision:
        return None
    return {
        "passed": bool(decision.get("promote")),
        "reason": decision.get("reason"),
        "message": decision.get("message"),
    }


def _approval(info: dict[str, Any]) -> dict[str, Any] | None:
    """Who made this version champion (the last time it became one)."""
    if info["promoted_at"] is None:
        return None
    return {
        "approved_by": info["promoted_by"],
        "approved_at": info["promoted_at"],
        "automatic": (info["reason"] or "").startswith("auto:"),
        "reason": info["reason"],
    }


def _drift(session: Session, name: str, version: int) -> dict[str, Any] | None:
    report = session.scalar(
        select(DriftReport)
        .where(DriftReport.model_name == name, DriftReport.model_version == version)
        .order_by(DriftReport.id.desc())
        .limit(1)
    )
    if report is None:
        return None
    state = model_service.drift_state(report)
    return {
        "report_id": report.id,
        "status": state.status,
        "n_drifted": report.n_drifted,
        "n_features": report.n_features,
        "checked_at": report.created_at,
    }


def _live(session: Session, name: str, version: int) -> dict[str, Any] | None:
    days = model_service.LIVE_ACCURACY_DAYS
    correct = func.sum(case((Prediction.label == Prediction.prediction, 1), else_=0))
    total, right = session.execute(
        select(func.count(), correct).where(
            Prediction.model_name == name,
            Prediction.model_version == version,
            Prediction.label.is_not(None),
            Prediction.created_at >= utcnow() - timedelta(days=days),
        )
    ).one()
    if not total:
        return None
    return {"accuracy": round(int(right) / int(total), 4), "n_labeled": int(total), "days": days}


# ---------------------------------------------------------------------------- Markdown
def _md(value: Any) -> str:
    """Text from people and data as plain Markdown text: no markup, links, HTML or new lines."""
    text = re.sub(r"([\\`*_\[\]<>|#~&])", r"\\\1", str(value))
    return re.sub(r"\s+", " ", text).strip()


def _prose(value: str) -> str:
    """Several lines written by an editor: paragraphs and simple lists stay."""
    lines = [_md(line) for line in value.splitlines()]
    # "---" or "===" under a line would turn that line into a heading.
    return "\n".join(re.sub(r"^([-=])(?=[-=\s]*$)", r"\\\1", line) for line in lines).strip()


def _when(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC") if value else NOT_RECORDED


def _or_missing(value: Any) -> str:
    return NOT_RECORDED if value is None or value == "" else _md(value)


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
    ]


def to_markdown(card: dict[str, Any]) -> str:
    """The card as a Markdown document (``docs/user-guide.md``: Model cards)."""
    text, training = card["text"], card["training"]
    out = [f"# Model card: {_md(card['display_name'])} v{card['version']}", ""]
    out += _table(
        ("Model", _md(card["model_name"])),
        [
            ("Version", f"{card['version']} ({_md(card['status'])})"),
            ("Task", _md(card["task"])),
            ("Trained", _when(card["trained_at"])),
            ("Card created", _when(card["generated_at"])),
        ],
    )
    for title, value in (
        ("Purpose", text["purpose"] or card["description"]),
        ("Intended use", text["intended_use"]),
        ("Known limits", text["limitations"]),
    ):
        out += ["", f"## {title}", "", _prose(value) if value else NOT_RECORDED]
    if text["updated_at"]:
        out += [
            "",
            f"Texts edited {_when(text['updated_at'])} by {_or_missing(text['updated_by'])}.",
        ]

    out += ["", "## Training data", ""]
    out += _table(
        ("Fact", "Value"),
        [
            ("Source", _or_missing(training["source"])),
            ("Reference data", _or_missing(training["reference_dataset_name"])),
            ("Rows used for training", _or_missing(training["n_train"])),
            ("Rows held back for scoring", _or_missing(training["n_test"])),
            ("Labelled production rows used", _or_missing(training["n_production_rows"])),
            ("Target", _or_missing(training["target"])),
            ("Classes", _or_missing(", ".join(training["class_names"]))),
            (
                f"Inputs ({len(training['features'])})",
                _or_missing(", ".join(training["features"])),
            ),
            ("Training started by", _or_missing(training["started_by"])),
        ],
    )

    out += ["", "## Algorithm", "", _or_missing(card["algorithm"]), ""]
    out += _table(
        ("Parameter", "Value"), [(_md(k), _md(v)) for k, v in sorted(card["hyperparams"].items())]
    )

    champion, gate = card["champion"], card["gate"]
    out += ["", "## Scores on held-back data", ""]
    old = champion["metrics"] if champion else {}
    head = ["Metric", "This version"]
    rows = [[_md(k), f"{v:.4f}"] for k, v in sorted(card["metrics"].items())]
    if champion:
        head.append(f"Champion then (v{champion['version']})")
        for row, name in zip(rows, sorted(card["metrics"]), strict=True):
            row.append(f"{old[name]:.4f}" if name in old else NOT_RECORDED)
    out += _table(head, rows)
    if champion is None:
        first = gate is not None and gate["reason"] == "no_champion"
        out += [
            "",
            "There was no champion to compare with."
            if first
            else f"Comparison with the champion at that time: {NOT_RECORDED}.",
        ]
    elif not champion["same_data"]:
        out += ["", "The champion's scores are from its own training, not from the same rows."]

    approval = card["approval"]
    out += ["", "## Approval", ""]
    out += _table(
        ("Fact", "Value"),
        [
            (
                "Gate decision",
                f"{'passed' if gate['passed'] else 'rejected'}: {_or_missing(gate['message'])}"
                if gate
                else NOT_RECORDED,
            ),
            ("Approved", _approval_line(card)),
            ("Reason", _or_missing(approval["reason"] if approval else None)),
        ],
    )

    drift, live = card["drift"], card["live"]
    out += ["", "## In production", ""]
    out += _table(
        ("Fact", "Value"),
        [
            (
                "Drift",
                f"{drift['status']}, {drift['n_drifted']} of {drift['n_features']} inputs drifted "
                f"(checked {_when(drift['checked_at'])})"
                if drift
                else NOT_RECORDED,
            ),
            (
                "Live accuracy",
                f"{live['accuracy']:.1%} of {live['n_labeled']} labelled predictions, "
                f"last {live['days']} days"
                if live
                else NOT_RECORDED,
            ),
        ],
    )
    return "\n".join(out) + "\n"


def _approval_line(card: dict[str, Any]) -> str:
    approval = card["approval"]
    if approval is None:
        waiting = card["status"] in ("candidate", "rejected")
        return "never promoted" if waiting else NOT_RECORDED
    who = _or_missing(approval["approved_by"])
    by = f"automatically by the gate, in a job of {who}" if approval["automatic"] else f"by {who}"
    return f"{by}, {_when(approval['approved_at'])}"
