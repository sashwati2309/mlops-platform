"""Policy scheduler: queues ``drift_check`` and ``accuracy_check`` jobs at each policy's interval.

Runs inside the worker every ``SCHEDULER_TICK_SECONDS``. Both kinds of check use the policy's
``drift_check_interval_minutes``. A model gets a new check when its latest job of that kind is
older than the interval (or it never had one) and no check of that kind or retrain is already
queued or running for it — so ticks never pile up duplicates, and nothing is checked while a
retrain is about to replace the champion.

* drift checks: while the policy's ``enabled`` is on;
* accuracy checks: while ``accuracy_enabled`` is on and the optional part ``accuracy_alerts`` is
  switched on.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Job, MLModel, Policy
from driftwise.services import features, jobs

if TYPE_CHECKING:
    from driftwise.config import Settings

logger = logging.getLogger(__name__)

BLOCKING_TYPES = ("drift_check", "retrain_pipeline")
ACCURACY_BLOCKING_TYPES = ("accuracy_check", "retrain_pipeline")


def _last_runs(session: Session, job_type: str) -> dict[str, datetime]:
    rows = session.execute(
        select(Job.model_name, func.max(Job.created_at))
        .where(Job.type == job_type)
        .group_by(Job.model_name)
    ).all()
    return {name: last for name, last in rows if name is not None}


def _accuracy_on(session: Session, settings: Settings | None) -> bool:
    if settings is None:
        from driftwise.config import get_settings

        settings = get_settings()
    return features.is_enabled(session, settings, "accuracy_alerts")


def tick(
    session: Session, *, now: datetime | None = None, settings: Settings | None = None
) -> list[int]:
    """Queue due checks; returns the ids of the jobs created."""
    now = now or utcnow()
    known_models = set(
        session.scalars(select(MLModel.name).where(MLModel.archived_at.is_(None))).all()
    )
    kinds: list[tuple[str, str, tuple[str, ...]]] = [("drift_check", "enabled", BLOCKING_TYPES)]
    if _accuracy_on(session, settings):
        kinds.append(("accuracy_check", "accuracy_enabled", ACCURACY_BLOCKING_TYPES))
    policies = [
        p
        for p in session.scalars(select(Policy).order_by(Policy.id))
        if p.model_name in known_models
    ]
    created: list[int] = []
    for job_type, switch, blocking in kinds:
        last_runs = _last_runs(session, job_type)
        for policy in policies:
            if not getattr(policy, switch):
                continue
            last = last_runs.get(policy.model_name)
            interval = timedelta(minutes=policy.drift_check_interval_minutes)
            if last is not None and now - last < interval:
                continue
            if jobs.find_active(session, policy.model_name, blocking) is not None:
                continue
            job = jobs.enqueue(
                session,
                job_type,
                model_name=policy.model_name,
                params={},
                trigger="schedule",
                created_by="scheduler",
            )
            created.append(job.id)
            logger.info("Scheduled %s for %s (job %s)", job_type, policy.model_name, job.id)
    return created
