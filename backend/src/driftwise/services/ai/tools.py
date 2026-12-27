"""Read-only functions the assistant may call, with the same scope as the MCP server (X-04).

They run inside the API with the asking person's session and role: a tool is offered only when
the person's role, the feature switches and the AI settings allow it, and that is checked again
when the model calls it. Nothing here changes anything.

Every result reaches the model wrapped in ``<data source="...">`` and ``</data>``. Inside, ``<``
and ``>`` are written as JSON escapes, so text from the data (a model description, an event, a
job log) cannot close the wrapper and pose as an instruction.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from sqlalchemy.orm import Session

from driftwise.errors import DriftwiseError, ValidationFailedError
from driftwise.services import events as event_service
from driftwise.services import experiments as experiment_service
from driftwise.services import features, live, monitoring, security
from driftwise.services import jobs as job_service
from driftwise.services import models as model_service
from driftwise.services import overview as overview_service
from driftwise.services import predictions as prediction_service
from driftwise.services.ai.providers import ToolSpec

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

MAX_TEXT = 500
MAX_ITEMS = 50
MAX_RESULT_CHARS = 16_000


# ---------------------------------------------------------------------------- framework
@dataclass(frozen=True)
class Param:
    type: str  # string, integer, boolean or array (of integers)
    description: str
    required: bool = False
    default: Any = None
    minimum: int | None = None
    maximum: int | None = None
    enum: tuple[str, ...] = ()
    max_items: int | None = None

    def schema(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type, "description": self.description}
        if self.enum:
            out["enum"] = list(self.enum)
        if self.minimum is not None:
            out["minimum"] = self.minimum
        if self.maximum is not None:
            out["maximum"] = self.maximum
        if self.type == "array":
            out["items"] = {"type": "integer"}
        return out


@dataclass
class ToolContext:
    """Who asks, and what they may read."""

    ctx: AppContext
    session: Session
    role: str
    allow_raw_rows: bool = False


@dataclass
class ToolResult:
    data: Any
    links: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: dict[str, Param]
    run: Callable[[ToolContext, dict[str, Any]], ToolResult]
    #: The tool is offered while any of these optional parts is on (empty: always).
    features: tuple[str, ...] = ()
    #: The lowest role that may call it; the same as the matching ``GET`` route.
    min_role: str = "viewer"
    #: Returns single prediction rows: only when an admin allows sending them.
    raw_rows: bool = False

    def spec(self) -> ToolSpec:
        return ToolSpec(
            self.name,
            self.description,
            {
                "type": "object",
                "properties": {k: p.schema() for k, p in self.params.items()},
                "required": [k for k, p in self.params.items() if p.required],
            },
        )

    def check(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validated arguments with defaults. Raises ``ValidationFailedError``."""
        unknown = set(arguments) - set(self.params)
        if unknown:
            raise ValidationFailedError(f"Unknown argument(s): {', '.join(sorted(unknown))}")
        out: dict[str, Any] = {}
        for key, p in self.params.items():
            value = arguments.get(key)
            if value is None:
                if p.required:
                    raise ValidationFailedError(f"Argument {key!r} is required")
                out[key] = p.default
                continue
            out[key] = _coerce(key, p, value)
        return out


def _coerce(key: str, p: Param, value: Any) -> Any:
    def bad(kind: str) -> ValidationFailedError:
        return ValidationFailedError(f"Argument {key!r} must be {kind}")

    if p.type == "string":
        if not isinstance(value, str | int) or isinstance(value, bool):
            raise bad("a string")
        text = str(value)
        if len(text) > 300:
            raise bad("at most 300 characters")
        if p.enum and text not in p.enum:
            raise bad("one of " + ", ".join(p.enum))
        return text
    if p.type == "boolean":
        if not isinstance(value, bool):
            raise bad("true or false")
        return value
    if p.type == "integer":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int) or isinstance(value, bool):
            raise bad("a whole number")
        if p.minimum is not None and value < p.minimum:
            raise bad(f"at least {p.minimum}")
        if p.maximum is not None and value > p.maximum:
            raise bad(f"at most {p.maximum}")
        return value
    if p.type == "array":
        if not isinstance(value, list) or not value:
            raise bad("a non-empty list")
        if p.max_items and len(value) > p.max_items:
            raise bad(f"a list of at most {p.max_items}")
        return [_coerce(key, Param("integer", "", minimum=1), v) for v in value]
    raise bad("valid")  # pragma: no cover


# ---------------------------------------------------------------------------- shaping
def _clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT else f"{text[:MAX_TEXT]}… ({len(text)} characters)"


def slim(value: Any) -> Any:
    """Shorten long texts and lists, saying so, and round numbers to four significant digits."""
    if isinstance(value, str):
        return _clip(value)
    if isinstance(value, float):
        return float(f"{value:.4g}")
    if isinstance(value, list | tuple):
        rest = len(value) - MAX_ITEMS
        return [slim(v) for v in value[:MAX_ITEMS]] + ([f"… {rest} more"] if rest > 0 else [])
    if isinstance(value, dict):
        return {str(k): slim(v) for k, v in value.items() if v is not None}
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _without(row: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in keys}


def _page(rows: Sequence[Any], limit: int, offset: int) -> dict[str, Any]:
    items = [slim(r) for r in rows[offset : offset + limit]]
    end = offset + len(items)
    return {"items": items, "total": len(rows)} | (
        {"next_offset": end} if items and end < len(rows) else {}
    )


def _model_line(m: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "name",
        "display_name",
        "drift_status",
        "drift_share",
        "last_drift_check_at",
        "predictions_24h",
        "live_accuracy",
        "n_versions",
        "archived_at",
    ]
    versions = {
        role: {k: m[role][k] for k in ("version", "algorithm", "metrics")}
        for role in ("champion", "challenger")
        if m.get(role)
    }
    return {k: m.get(k) for k in keep} | versions


def _event(e: Any) -> dict[str, Any]:
    return {
        "id": e.id,
        "type": e.type,
        "severity": e.severity,
        "model": e.model_name,
        "title": e.title,
        "message": e.message,
        "actor": e.actor,
        "at": e.created_at,
    }


def _job(j: Any, *, with_params: bool = False) -> dict[str, Any]:
    out = {
        "id": j.id,
        "type": j.type,
        "model": j.model_name,
        "status": j.status,
        "trigger": j.trigger,
        "result": j.result,
        "error": j.error,
        "progress": j.progress,
        "created_by": j.created_by,
        "created_at": j.created_at,
        "finished_at": j.finished_at,
        "duration_s": job_service.duration_s(j),
    }
    if with_params:
        out["params"] = j.params
    return out


def model_href(name: str, tail: str = "") -> str:
    return f"/models/{quote(name, safe='')}{tail}"


def _link(label: str, href: str) -> dict[str, str]:
    return {"label": label[:120], "href": href}


# ---------------------------------------------------------------------------- the tools
def _overview(t: ToolContext, _: dict[str, Any]) -> ToolResult:
    found = overview_service.overview(t.ctx, t.session)
    return ToolResult(
        {
            "numbers": found["kpis"],
            "models": [_model_line(m) for m in found["models"][:MAX_ITEMS]],
            "n_models": len(found["models"]),
            "recent_events": [_event(e) for e in found["recent_events"][:10]],
        },
        [_link("Overview", "/")],
    )


def _monitoring(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    rows = monitoring.fleet_summary(t.session)
    return ToolResult(_page(rows, a["limit"], a["offset"]), [_link("Monitoring", "/monitoring")])


def _events(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    items, total = event_service.list_events(
        t.session, model=a["model"], severity=a["severity"], limit=a["limit"], offset=a["offset"]
    )
    return ToolResult(
        {"items": [_event(e) for e in items], "total": total}, [_link("Activity", "/activity")]
    )


def _models(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    rows = model_service.list_model_rows(t.session, archived=a["archived"])
    lines = [_model_line(m) for m in model_service.summarize_many(t.ctx, t.session, rows)]
    return ToolResult(_page(lines, a["limit"], a["offset"]), [_link("Models", "/models")])


def _model(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    model = model_service.get_model(t.session, a["model"])
    found = model_service.detail(t.ctx, t.session, model)
    data = _without(found, "schema") | {"inputs": found["schema"]["features"]}
    return ToolResult(data, [_link(model.display_name or model.name, model_href(model.name))])


def _versions(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    model = model_service.get_model(t.session, a["model"])
    rows = [
        _without(model_service.version_dict(v), "tags", "params")
        for v in model_service.registry_versions(t.ctx, model.name)
    ]
    rows.sort(key=lambda v: v["version"], reverse=True)
    return ToolResult(
        _page(rows, a["limit"], a["offset"]),
        [_link(f"Versions of {model.name}", model_href(model.name, "/versions"))],
    )


def _compare(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    model = model_service.get_model(t.session, a["model"])
    rows = model_service.compare(t.ctx, model, a["versions"])
    importance = "feature_importance"
    data = [
        _without(v, "tags", importance)
        | {
            "top_inputs": dict(
                sorted((v.get(importance) or {}).items(), key=lambda kv: -abs(kv[1]))[:10]
            )
        }
        for v in rows
    ]
    return ToolResult(
        {"versions": data},
        [_link(f"Compare {model.name}", model_href(model.name, "/compare"))],
    )


def _accuracy(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    model = model_service.get_model(t.session, a["model"])
    days = prediction_service.performance(t.session, model.name, days=a["days"])
    return ToolResult(
        {"model": model.name, "days": days},
        [_link(f"Monitoring of {model.name}", model_href(model.name, "/monitoring"))],
    )


def _reports(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    model = model_service.get_model(t.session, a["model"])
    rows = [
        monitoring.report_summary(r)
        for r in monitoring.list_reports(t.session, model.name, limit=a["limit"])
    ]
    return ToolResult(
        {"reports": rows},
        [_link(f"Monitoring of {model.name}", model_href(model.name, "/monitoring"))],
    )


def _report(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    found = monitoring.report_detail(monitoring.get_report(t.session, a["report_id"]))
    inputs = sorted(
        found["features"], key=lambda f: (bool(f.get("drifted")), f.get("psi") or 0), reverse=True
    )
    prediction = found["prediction_drift"]
    top = a["top"]
    data = _without(found, "features", "prediction_drift") | {
        "inputs": [_without(f, "histogram") for f in inputs[:top]],
        "inputs_not_shown": max(0, len(inputs) - top),
        "prediction_drift": prediction and _without(prediction, "histogram"),
    }
    return ToolResult(
        data, [_link(f"Drift report #{found['id']}", f"/monitoring/reports/{found['id']}")]
    )


def _jobs(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    items, total = job_service.list_jobs(
        t.session, model=a["model"], status=a["status"], limit=a["limit"], offset=a["offset"]
    )
    return ToolResult({"items": [_job(j) for j in items], "total": total}, [_link("Jobs", "/jobs")])


def _job_detail(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    job = job_service.get_job(t.session, a["job_id"])
    log = (job.logs or "").splitlines()
    lines = a["lines"]
    return ToolResult(
        _job(job, with_params=True)
        | {"log": log[-lines:], "log_lines_before": max(0, len(log) - lines)},
        [_link(f"Job #{job.id}", f"/jobs/{job.id}")],
    )


def _live(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    snap = dict(live.snapshot(t.ctx, t.session, a["model"]))
    if not t.allow_raw_rows:
        snap.pop("predictions", None)  # single answers stay in the workspace
    return ToolResult(snap, [_link("Live", "/live")])


def _experiments(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    rows = experiment_service.list_experiments(t.ctx)
    return ToolResult(_page(rows, a["limit"], a["offset"]), [_link("Experiments", "/experiments")])


def _runs(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    known = [m.name for m in model_service.list_model_rows(t.session, archived=None)]
    if a["model"]:
        model_service.get_model(t.session, a["model"])
    rows = experiment_service.list_runs(
        t.ctx,
        model=a["model"],
        experiment_id=a["experiment_id"],
        limit=a["limit"],
        known_models=known,
    )
    return ToolResult(
        {"runs": [_without(r, "tags") for r in rows]}, [_link("Experiments", "/experiments")]
    )


def _predictions(t: ToolContext, a: dict[str, Any]) -> ToolResult:
    model = model_service.get_model(t.session, a["model"])
    rows, total = prediction_service.list_predictions(
        t.session, model.name, labeled=a["labeled"], limit=a["limit"]
    )
    return ToolResult(
        {"items": [prediction_service.prediction_dict(r) for r in rows], "total": total},
        [_link(f"Predictions of {model.name}", model_href(model.name, "/predictions"))],
    )


MODEL = Param("string", "Model name as in list_models (not the display name).", required=True)
MODEL_FILTER = Param("string", "Only this model (its name).")
LIMIT = Param("integer", "How many to return.", default=20, minimum=1, maximum=50)
OFFSET = Param("integer", "How many to skip: use next_offset.", default=0, minimum=0)

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool(
            "workspace_overview",
            "Key numbers of the whole workspace (traffic, latency, drift alerts, live accuracy), "
            "one line per model and the ten latest events. The best first call for 'how are "
            "things?'.",
            {},
            _overview,
        ),
        Tool(
            "monitoring_summary",
            "Drift state of every model from its latest check: healthy, warning, drifting or "
            "unknown (never checked), with the number of drifted inputs.",
            {"limit": LIMIT, "offset": OFFSET},
            _monitoring,
        ),
        Tool(
            "list_events",
            "The activity log, newest first: trainings, promotions, drift alerts, setting changes "
            "and who did them.",
            {
                "model": MODEL_FILTER,
                "severity": Param(
                    "string", "Only this severity.", enum=("info", "success", "warning", "error")
                ),
                "limit": LIMIT,
                "offset": OFFSET,
            },
            _events,
        ),
        Tool(
            "list_models",
            "All models with champion, challenger, drift state, traffic of the last 24 hours and "
            "live accuracy.",
            {
                "archived": Param("boolean", "List archived models instead.", default=False),
                "limit": LIMIT,
                "offset": OFFSET,
            },
            _models,
        ),
        Tool(
            "get_model",
            "One model: description, inputs, classes, champion and challenger scores, and the "
            "policy that decides when it is checked, retrained and promoted.",
            {"model": MODEL},
            _model,
        ),
        Tool(
            "list_versions",
            "Versions of a model, newest first: algorithm, scores, what triggered the training "
            "and why each was or was not promoted.",
            {"model": MODEL, "limit": LIMIT, "offset": OFFSET},
            _versions,
        ),
        Tool(
            "compare_versions",
            "Scores, settings, confusion matrix (rows are the true class) and the ten most "
            "important inputs of up to four versions side by side.",
            {
                "model": MODEL,
                "versions": Param(
                    "array", "Version numbers, e.g. [3, 4].", required=True, max_items=4
                ),
            },
            _compare,
        ),
        Tool(
            "live_accuracy",
            "Accuracy per day on live predictions whose right answer is known. Days without "
            "feedback have no accuracy.",
            {
                "model": MODEL,
                "days": Param("integer", "Days to look back.", default=14, minimum=1, maximum=90),
            },
            _accuracy,
        ),
        Tool(
            "list_drift_reports",
            "Results of a model's latest drift checks, newest first. Use get_drift_report with an "
            "id to see which inputs changed.",
            {
                "model": MODEL,
                "limit": Param("integer", "How many.", default=10, minimum=1, maximum=50),
            },
            _reports,
        ),
        Tool(
            "get_drift_report",
            "Which inputs changed, most changed first: PSI, test results and statistics in the "
            "training data ('reference') against live data ('current').",
            {
                "report_id": Param("integer", "An id from list_drift_reports.", required=True),
                "top": Param(
                    "integer", "How many inputs to show.", default=10, minimum=1, maximum=50
                ),
            },
            _report,
        ),
        Tool(
            "list_jobs",
            "Trainings, drift checks and retrainings, newest first, with result or error.",
            {
                "model": MODEL_FILTER,
                "status": Param(
                    "string",
                    "Only this status.",
                    enum=("queued", "running", "succeeded", "failed", "cancelled"),
                ),
                "limit": LIMIT,
                "offset": OFFSET,
            },
            _jobs,
        ),
        Tool(
            "get_job",
            "One job with its settings, result, error and the end of its log.",
            {
                "job_id": Param("integer", "An id from list_jobs.", required=True),
                "lines": Param(
                    "integer", "Lines from the log's end.", default=40, minimum=1, maximum=200
                ),
            },
            _job_detail,
        ),
        Tool(
            "live_now",
            "What happens right now: traffic and latency of the last five minutes, checked "
            "answers, unfinished jobs and the newest events.",
            {"model": MODEL_FILTER},
            _live,
            features=("live", "system_map"),
        ),
        Tool(
            "list_experiments",
            "MLflow experiments with their number of runs.",
            {"limit": LIMIT, "offset": OFFSET},
            _experiments,
            features=("experiments",),
        ),
        Tool(
            "list_runs",
            "The latest MLflow training runs with settings and scores.",
            {
                "model": MODEL_FILTER,
                "experiment_id": Param("string", "An id from list_experiments."),
                "limit": Param("integer", "How many.", default=10, minimum=1, maximum=50),
            },
            _runs,
            features=("experiments",),
        ),
        Tool(
            "list_predictions",
            "Single logged predictions of a model, newest first, with their inputs, answer, "
            "confidence and the right answer when known.",
            {
                "model": MODEL,
                "labeled": Param("boolean", "Only with (true) or without (false) a right answer."),
                "limit": LIMIT,
            },
            _predictions,
            raw_rows=True,
        ),
    )
}


# ---------------------------------------------------------------------------- running
def available(t: ToolContext) -> list[Tool]:
    """The tools this person may use now."""
    settings = t.ctx.settings
    out = []
    for tool in TOOLS.values():
        if not security.role_at_least(t.role, tool.min_role):
            continue
        if tool.raw_rows and not t.allow_raw_rows:
            continue
        if tool.features and not any(
            features.is_enabled(t.session, settings, k) for k in tool.features
        ):
            continue
        out.append(tool)
    return out


def wrap(source: str, data: Any) -> str:
    """Data for the model, clearly delimited; nothing inside can close the delimiter."""
    body = json.dumps(slim(data), ensure_ascii=False, default=str)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    if len(body) > MAX_RESULT_CHARS:
        body = f"{body[:MAX_RESULT_CHARS]} …[cut: {len(body) - MAX_RESULT_CHARS} more characters]"
    return f'<data source="{source}">\n{body}\n</data>'


@dataclass
class Outcome:
    text: str
    links: list[dict[str, str]]
    ok: bool


def run(t: ToolContext, name: str, arguments: dict[str, Any]) -> Outcome:
    """Run one call of the model. Errors become a result the model can read, never a crash."""
    tool = next((x for x in available(t) if x.name == name), None)
    if tool is None:
        return Outcome(wrap(name, {"error": f"There is no tool called {name!r} here."}), [], False)
    try:
        result = tool.run(t, tool.check(arguments if isinstance(arguments, dict) else {}))
    except DriftwiseError as exc:
        return Outcome(wrap(name, {"error": exc.message}), [], False)
    except Exception:
        logger.exception("Assistant tool %s failed", name)
        return Outcome(
            wrap(name, {"error": "The tool failed; the server log has details."}), [], False
        )
    return Outcome(wrap(name, result.data), result.links, True)
