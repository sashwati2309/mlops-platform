"""Policy scheduler: queues ``drift_check`` jobs at each enabled policy's interval.

Runs inside the worker every ``SCHEDULER_TICK_SECONDS``. A model gets a new check when its latest
``drift_check`` job is older than ``drift_check_interval_minutes`` (or it never had one) and no
drift check or retrain is already queued or running for it — so ticks never pile up duplicates.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import Job, MLModel
from driftwise.services import jobs, policies

logger = logging.getLogger(__name__)

BLOCKING_TYPES = ("drift_check", "retrain_pipeline")


def tick(session: Session, *, now: datetime | None = None) -> list[int]:
    """Queue due drift checks; returns the ids of the jobs created."""
    now = now or utcnow()
    known_models = set(
        session.scalars(select(MLModel.name).where(MLModel.archived_at.is_(None))).all()
    )
    last_checks = dict(
        session.execute(
            select(Job.model_name, func.max(Job.created_at))
            .where(Job.type == "drift_check")
            .group_by(Job.model_name)
        ).all()
    )
    created: list[int] = []
    for policy in policies.list_enabled(session):
        if policy.model_name not in known_models:
            continue
        last = last_checks.get(policy.model_name)
        due = last is None or now - last >= timedelta(minutes=policy.drift_check_interval_minutes)
        if not due:
            continue
        if jobs.find_active(session, policy.model_name, BLOCKING_TYPES) is not None:
            continue
        job = jobs.enqueue(
            session,
            "drift_check",
            model_name=policy.model_name,
            params={},
            trigger="schedule",
            created_by="scheduler",
        )
        created.append(job.id)
        logger.info("Scheduled drift check for %s (job %s)", policy.model_name, job.id)
    return created
