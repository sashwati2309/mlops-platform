"""MLflow experiments and runs, enriched with the Driftwise model/version they produced."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from driftwise.errors import NotFoundError
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

EXPERIMENT_PREFIX = "driftwise/"


def list_experiments(ctx: AppContext) -> list[dict[str, Any]]:
    return [
        {
            "id": str(e["id"]),
            "name": e["name"],
            "n_runs": int(e.get("n_runs", 0)),
            "last_run_at": e.get("last_run_at"),
        }
        for e in ctx.registry.list_experiments()
    ]


def _version_index(ctx: AppContext, model_names: list[str]) -> dict[str, tuple[str, int]]:
    index: dict[str, tuple[str, int]] = {}
    for name in model_names:
        for info in model_service.registry_versions(ctx, name):
            if info.run_id:
                index[info.run_id] = (name, int(info.version))
    return index


def run_dict(
    run: Any, experiment_names: dict[str, str], versions: dict[str, tuple[str, int]]
) -> dict[str, Any]:
    experiment_name = experiment_names.get(str(run.experiment_id))
    model_name: str | None = None
    model_version: int | None = None
    if run.run_id in versions:
        model_name, model_version = versions[run.run_id]
    elif experiment_name and experiment_name.startswith(EXPERIMENT_PREFIX):
        model_name = experiment_name[len(EXPERIMENT_PREFIX) :]
    duration = None
    if run.start_time and run.end_time:
        duration = round((run.end_time - run.start_time).total_seconds(), 3)
    return {
        "run_id": run.run_id,
        "run_name": run.run_name,
        "experiment_id": str(run.experiment_id),
        "experiment_name": experiment_name,
        "status": run.status,
        "start_time": run.start_time,
        "end_time": run.end_time,
        "duration_s": duration,
        "metrics": {k: float(v) for k, v in run.metrics.items()},
        "params": {k: str(v) for k, v in run.params.items()},
        "tags": {k: str(v) for k, v in run.tags.items() if not k.startswith("mlflow.log-model")},
        "model_name": model_name,
        "model_version": model_version,
    }


def list_runs(
    ctx: AppContext,
    *,
    model: str | None,
    experiment_id: str | None,
    limit: int,
    known_models: list[str],
) -> list[dict[str, Any]]:
    experiments = ctx.registry.list_experiments()
    names = {str(e["id"]): e["name"] for e in experiments}
    selected: list[str] | None = None
    if model:
        selected = [EXPERIMENT_PREFIX + model]
    if experiment_id:
        if experiment_id not in names:
            raise NotFoundError(f"Experiment {experiment_id} not found")
        selected = (
            [names[experiment_id]]
            if selected is None
            else [n for n in selected if n == names[experiment_id]]
        )
    if selected is not None:
        selected = [n for n in selected if n in names.values()]
        if not selected:
            return []
    runs = ctx.registry.list_runs(experiment_names=selected, max_results=limit)
    versions = _version_index(ctx, [model] if model else known_models)
    return [run_dict(r, names, versions) for r in runs]


def get_run(ctx: AppContext, run_id: str, *, known_models: list[str]) -> dict[str, Any]:
    try:
        run = ctx.registry.get_run(run_id)
    except Exception as exc:
        raise NotFoundError(f"Run {run_id} not found") from exc
    names = {str(e["id"]): e["name"] for e in ctx.registry.list_experiments()}
    data = run_dict(run, names, _version_index(ctx, known_models))
    history: dict[str, list[dict[str, Any]]] = {}
    for key in data["metrics"]:
        try:
            history[key] = list(ctx.registry.get_metric_history(run_id, key))
        except Exception:  # pragma: no cover - history is best-effort
            history[key] = []
    data["metric_history"] = history
    data["artifacts"] = list_artifacts(ctx, run_id)
    return data


def list_artifacts(ctx: AppContext, run_id: str) -> list[str]:
    """Artifact file paths of a run (recursive); empty when the store is unavailable."""
    try:
        return list(ctx.registry.list_run_artifacts(run_id))
    except Exception:  # pragma: no cover - artifact store unavailable
        return []
