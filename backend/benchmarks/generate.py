"""Seed the demo and grow the prediction log to a target size for benchmarking.

Uses the ``DRIFTWISE_*`` settings of the environment (``DATABASE_URL``, ``MLFLOW_TRACKING_URI``,
...). Runs ``seed_demo`` when the database has no models, then bulk-inserts synthetic predictions
(copies of real demo rows with jittered timestamps over the last 14 days, ~40 % labelled) until
the ``predictions`` table holds ``--predictions`` rows, plus extra events and drift reports so the
list endpoints page through realistic volumes.

    python -m benchmarks.generate --predictions 50000
"""

from __future__ import annotations

import argparse
import random
import time
import uuid
from datetime import timedelta

from sqlalchemy import func, insert, select

from driftwise.config import get_settings
from driftwise.db.base import utcnow
from driftwise.db.models import DriftReport, Event, MLModel, Prediction
from driftwise.services.context import AppContext


def _grow_predictions(ctx: AppContext, target: int, rng: random.Random) -> int:
    with ctx.db.session() as session:
        current = int(session.scalar(select(func.count()).select_from(Prediction)) or 0)
        templates = session.execute(
            select(
                Prediction.model_name,
                Prediction.model_version,
                Prediction.features,
                Prediction.prediction,
                Prediction.class_index,
                Prediction.probabilities,
            ).limit(2000)
        ).all()
    missing = max(0, target - current)
    if not missing:
        return 0
    now = utcnow()
    batch: list[dict[str, object]] = []
    for i in range(missing):
        name, version, features, prediction, class_index, probabilities = rng.choice(templates)
        created = now - timedelta(seconds=rng.uniform(0, 14 * 86400))
        labelled = rng.random() < 0.4
        batch.append(
            {
                "id": str(uuid.uuid4()),
                "model_name": name,
                "model_version": version,
                "features": features,
                "prediction": prediction,
                "class_index": class_index,
                "probabilities": probabilities,
                "latency_ms": round(rng.lognormvariate(1.2, 0.4), 4),
                "request_id": None,
                "source": "simulator",
                "created_at": created,
                "label": prediction if labelled and rng.random() < 0.9 else None,
                "label_at": created + timedelta(minutes=5) if labelled else None,
            }
        )
        if len(batch) == 5000 or i == missing - 1:
            with ctx.db.session() as session:
                session.execute(insert(Prediction), batch)
                session.commit()
            batch = []
    return missing


def _grow_events_and_reports(
    ctx: AppContext, events: int, reports: int, rng: random.Random
) -> None:
    now = utcnow()
    with ctx.db.session() as session:
        models = list(session.scalars(select(MLModel.name)))
        template = session.scalar(select(DriftReport).limit(1))
        have_events = int(session.scalar(select(func.count()).select_from(Event)) or 0)
        have_reports = int(session.scalar(select(func.count()).select_from(DriftReport)) or 0)
        rows = [
            {
                "type": rng.choice(
                    ["model.trained", "drift.detected", "job.failed", "model.promoted"]
                ),
                "severity": rng.choice(["info", "success", "warning", "error"]),
                "model_name": rng.choice(models),
                "title": "Synthetic benchmark event",
                "message": "",
                "payload": {},
                "actor": "bench",
                "created_at": now - timedelta(seconds=rng.uniform(0, 30 * 86400)),
            }
            for _ in range(max(0, events - have_events))
        ]
        if rows:
            session.execute(insert(Event), rows)
        if template is not None:
            copies = [
                {
                    "model_name": rng.choice(models),
                    "model_version": template.model_version,
                    "job_id": None,
                    "window_start": template.window_start,
                    "window_end": template.window_end,
                    "n_reference": template.n_reference,
                    "n_current": template.n_current,
                    "dataset_drift": template.dataset_drift,
                    "drift_share": template.drift_share,
                    "n_drifted": template.n_drifted,
                    "n_features": template.n_features,
                    "result": template.result,
                    "created_at": now - timedelta(seconds=rng.uniform(0, 30 * 86400)),
                }
                for _ in range(max(0, reports - have_reports))
            ]
            if copies:
                session.execute(insert(DriftReport), copies)
        session.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions", type=int, default=50_000)
    parser.add_argument("--events", type=int, default=5_000)
    parser.add_argument("--reports", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    ctx = AppContext(get_settings())
    ctx.migrate()
    started = time.perf_counter()
    with ctx.db.session() as session:
        has_models = session.scalar(select(func.count()).select_from(MLModel))
    if not has_models:
        from driftwise.services.seed import seed_demo

        seed_demo(ctx, log=lambda msg: print(f"  {msg}"))
    rng = random.Random(args.seed)
    added = _grow_predictions(ctx, args.predictions, rng)
    _grow_events_and_reports(ctx, args.events, args.reports, rng)
    print(f"added {added} predictions in {time.perf_counter() - started:.1f} s")
    ctx.close()


if __name__ == "__main__":
    main()
