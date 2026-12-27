"""Lineage (feature ``lineage``): where a version came from and what it did since.

A graph per model, or per version: the dataset (and the labelled production rows) a version was
trained on → the job that trained it → its MLflow run → the version → the predictions it served
→ the drift reports about those predictions → a retrain that such a report started. Every node
has a stable id (``<kind>:<key>``), a kind, a label, a timestamp, a status and a link to its page
in the console. Facts that were not recorded are left out, never guessed.

Sources: the run parameters logged with every version (``dataset.*``), the version's
``driftwise.job_id`` tag (versions before 1.1: the job whose result names the version), the
prediction log grouped by version, and drift reports with their ``model_version``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Dataset, DriftReport, Job, MLModel, Prediction
from driftwise.services import models as model_service

if TYPE_CHECKING:
    from driftwise.core.registry import ModelVersionInfo
    from driftwise.services.context import AppContext

#: Versions shown in a model's graph (newest first) and drift reports per version.
MAX_VERSIONS = 20
MAX_REPORTS_PER_VERSION = 10
MAX_REPORTS_IN_MODEL_GRAPH = 3
TRAINING_JOBS = ("train", "retrain_pipeline", "tune")
JOB_LABELS = {"train": "Training", "retrain_pipeline": "Retrain pipeline", "tune": "Tuning"}


@dataclass
class _Graph:
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    edges: list[dict[str, str]] = field(default_factory=list)

    def node(
        self,
        id: str,
        kind: str,
        label: str,
        *,
        timestamp: datetime | None = None,
        link: str | None = None,
        status: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> str:
        if id not in self.nodes:
            self.nodes[id] = {
                "id": id,
                "kind": kind,
                "label": label,
                "timestamp": timestamp,
                "link": link,
                "status": status,
                "details": details or {},
            }
        return id

    def edge(self, source: str, target: str, kind: str) -> None:
        item = {"source": source, "target": target, "kind": kind}
        if item not in self.edges:
            self.edges.append(item)


def _int(value: Any) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _jobs_by_version(session: Session, model: str, versions: Iterable[ModelVersionInfo]) -> dict:
    """The job that trained each version: its tag first, else the job whose result names it."""
    wanted = {v.version for v in versions}
    found: dict[int, Job] = {}
    for info in versions:
        job_id = _int(info.tags.get("driftwise.job_id"))
        job = session.get(Job, job_id) if job_id is not None else None
        if job is not None and job.model_name == model:
            found[info.version] = job
    missing = wanted - set(found)
    if missing:
        jobs = session.scalars(
            select(Job)
            .where(
                Job.model_name == model,
                Job.type.in_(TRAINING_JOBS),
                Job.status == "succeeded",
            )
            .order_by(Job.id.desc())
            .limit(2000)
        )
        for job in jobs:
            version = _int((job.result or {}).get("version"))
            if version in missing and version not in found:
                found[version] = job
    return found


def build(
    ctx: AppContext, session: Session, model: MLModel, version: int | None = None
) -> dict[str, Any]:
    """The lineage graph of ``model``, or of one of its versions."""
    if version is not None:
        versions = [model_service.get_registry_version(ctx, model.name, version)]
        truncated = False
    else:
        everything = model_service.registry_versions(ctx, model.name)
        versions = everything[:MAX_VERSIONS]
        truncated = len(everything) > len(versions)
    numbers = [v.version for v in versions]
    graph = _Graph()
    name = model.name
    jobs = _jobs_by_version(session, name, versions)

    served = {
        int(row.model_version): row
        for row in session.execute(
            select(
                Prediction.model_version,
                func.count(Prediction.id).label("n"),
                func.count(Prediction.label).label("n_labelled"),
                func.min(Prediction.created_at).label("first"),
                func.max(Prediction.created_at).label("last"),
            )
            .where(Prediction.model_name == name, Prediction.model_version.in_(numbers))
            .group_by(Prediction.model_version)
        )
    }
    reports: dict[int, list[DriftReport]] = {}
    per_version = MAX_REPORTS_PER_VERSION if version is not None else MAX_REPORTS_IN_MODEL_GRAPH
    for report in session.scalars(
        select(DriftReport)
        .where(DriftReport.model_name == name, DriftReport.model_version.in_(numbers))
        .order_by(DriftReport.created_at.desc(), DriftReport.id.desc())
    ):
        bucket = reports.setdefault(int(report.model_version or 0), [])
        if len(bucket) < per_version:
            bucket.append(report)
    n_reports = dict(
        session.execute(
            select(DriftReport.model_version, func.count(DriftReport.id))
            .where(DriftReport.model_name == name, DriftReport.model_version.in_(numbers))
            .group_by(DriftReport.model_version)
        ).all()
    )
    report_ids = {r.id for bucket in reports.values() for r in bucket}

    for info in sorted(versions, key=lambda v: v.version):
        v = info.version
        version_id = graph.node(
            f"version:{v}",
            "version",
            f"v{v}",
            timestamp=info.created_at,
            link=f"/models/{name}/versions/{v}",
            status="champion" if info.is_champion else info.status,
            details={
                "algorithm": info.algorithm,
                "trigger": info.trigger,
                "metrics": {k: round(float(x), 6) for k, x in info.metrics.items()},
            },
        )
        upstream: list[str] = []
        dataset_id = _int(info.params.get("dataset.reference_dataset_id"))
        if dataset_id is not None:
            dataset = session.get(Dataset, dataset_id)
            upstream.append(
                graph.node(
                    f"dataset:{dataset_id}",
                    "dataset",
                    dataset.name if dataset else f"Dataset #{dataset_id}",
                    timestamp=dataset.created_at if dataset else None,
                    link=f"/datasets/{dataset_id}" if dataset else None,
                    status=(dataset.checks or {}).get("status") if dataset else "deleted",
                    details={
                        "rows": dataset.n_rows
                        if dataset
                        else _int(info.params.get("dataset.n_reference_rows")),
                        "role": "reference",
                    },
                )
            )
        n_feedback = _int(info.params.get("dataset.n_production_rows")) or 0
        if n_feedback:
            upstream.append(
                graph.node(
                    f"feedback:{v}",
                    "feedback",
                    "Labelled predictions",
                    link=f"/models/{name}/predictions",
                    details={"rows": n_feedback},
                )
            )

        job = jobs.get(v)
        produced_by = version_id
        if info.run_id:
            run_id = graph.node(
                f"run:{info.run_id}",
                "run",
                f"MLflow run {info.run_id[:8]}",
                timestamp=info.created_at,
                link=f"/runs/{info.run_id}",
                details={"run_id": info.run_id},
            )
            graph.edge(run_id, version_id, "registered")
            produced_by = run_id
        if job is not None:
            job_node = graph.node(
                f"job:{job.id}",
                "job",
                f"{JOB_LABELS.get(job.type, job.type)} job #{job.id}",
                timestamp=job.started_at or job.created_at,
                link=f"/jobs/{job.id}",
                status=job.status,
                details={
                    "type": job.type,
                    "trigger": job.trigger,
                    "data_checks": (job.data_checks or {}).get("status"),
                },
            )
            graph.edge(job_node, produced_by, "logged" if produced_by != version_id else "produced")
            produced_by = job_node
            report_id = _int((job.params or {}).get("drift_report_id")) or _int(
                (job.result or {}).get("report_id") if job.type == "retrain_pipeline" else None
            )
            if report_id is not None:
                _add_report(graph, session, name, report_id, known=report_ids)
                graph.edge(f"drift_report:{report_id}", job_node, "triggered")
        for source in upstream:
            graph.edge(source, produced_by, "trained")

        row = served.get(v)
        if row is not None and row.n:
            predictions_id = graph.node(
                f"predictions:{v}",
                "predictions",
                f"{int(row.n):,} predictions",
                timestamp=row.last,
                link=f"/models/{name}/predictions",
                details={
                    "count": int(row.n),
                    "labelled": int(row.n_labelled),
                    "first": row.first,
                    "last": row.last,
                },
            )
            graph.edge(version_id, predictions_id, "served")
        else:
            predictions_id = version_id
        for report in reports.get(v, []):
            report_node = _report_node(graph, name, report)
            graph.edge(predictions_id, report_node, "checked")
        hidden = int(n_reports.get(v, 0)) - len(reports.get(v, []))
        if hidden > 0:
            more = graph.node(
                f"more_reports:{v}",
                "drift_report",
                f"{hidden} older drift report{'s' if hidden != 1 else ''}",
                link=f"/models/{name}/monitoring",
                details={"count": hidden},
            )
            graph.edge(predictions_id, more, "checked")

    return {
        "model_name": name,
        "version": version,
        "nodes": list(graph.nodes.values()),
        "edges": graph.edges,
        "truncated": truncated,
        "generated_at": utcnow(),
    }


def _report_node(graph: _Graph, model: str, report: DriftReport) -> str:
    return graph.node(
        f"drift_report:{report.id}",
        "drift_report",
        f"Drift report #{report.id}",
        timestamp=report.created_at,
        link=f"/monitoring/reports/{report.id}",
        status="drift" if report.dataset_drift else "no_drift",
        details={
            "drift_share": round(float(report.drift_share), 4),
            "n_drifted": report.n_drifted,
            "n_features": report.n_features,
            "version": report.model_version,
        },
    )


def _add_report(
    graph: _Graph, session: Session, model: str, report_id: int, *, known: set[int]
) -> None:
    """A report that started a retrain, also when it belongs to a version outside the graph."""
    if report_id in known or f"drift_report:{report_id}" in graph.nodes:
        return
    report = session.get(DriftReport, report_id)
    if report is not None and report.model_name == model:
        _report_node(graph, model, report)
    else:
        graph.node(f"drift_report:{report_id}", "drift_report", f"Drift report #{report_id}")
