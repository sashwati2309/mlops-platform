"""Tokens used per calendar month (UTC), and the monthly limit.

The limit is checked before every call to the AI service. A call that is already running is
finished and counted, so the total can end slightly above the limit.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import AISettings, AIUsage
from driftwise.errors import RateLimitedError

FEATURES = ("insights", "assistant", "test")


def month_key(now: datetime | None = None) -> str:
    return (now or utcnow()).astimezone(UTC).strftime("%Y-%m")


def _next_month(now: datetime) -> datetime:
    now = now.astimezone(UTC)
    year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    return datetime(year, month, 1, tzinfo=UTC)


def used(session: Session, month: str | None = None) -> int:
    total = session.scalar(
        select(func.coalesce(func.sum(AIUsage.input_tokens + AIUsage.output_tokens), 0)).where(
            AIUsage.month == (month or month_key())
        )
    )
    return int(total or 0)


def check_limit(session: Session, row: AISettings | None, *, now: datetime | None = None) -> None:
    """``429 ai_limit_reached`` when this month's tokens reached the limit (0 = no limit)."""
    if row is None or not row.monthly_token_limit:
        return
    now = now or utcnow()
    if used(session, month_key(now)) >= row.monthly_token_limit:
        retry_after = max(1, int((_next_month(now) - now).total_seconds()))
        raise RateLimitedError(
            "This month's AI token limit is used up. An admin can raise it under Settings, AI.",
            retry_after=retry_after,
            code="ai_limit_reached",
        )


def record(
    session: Session, feature: str, input_tokens: int, output_tokens: int, *, requests: int = 1
) -> None:
    """Add to this month's count and commit at once, so a later failure cannot lose it."""
    if feature not in FEATURES:
        raise ValueError(f"unknown AI usage feature {feature!r}")
    month, now = month_key(), utcnow()
    values = {
        "input_tokens": AIUsage.input_tokens + int(input_tokens),
        "output_tokens": AIUsage.output_tokens + int(output_tokens),
        "requests": AIUsage.requests + requests,
        "updated_at": now,
    }
    where = (AIUsage.month == month, AIUsage.feature == feature)
    for _ in range(2):
        if session.execute(update(AIUsage).where(*where).values(**values)).rowcount:  # type: ignore[attr-defined]
            session.commit()
            return
        try:
            session.add(
                AIUsage(
                    month=month,
                    feature=feature,
                    input_tokens=int(input_tokens),
                    output_tokens=int(output_tokens),
                    requests=requests,
                    updated_at=now,
                )
            )
            session.commit()
            return
        except IntegrityError:  # another request created the row first: add to it
            session.rollback()
    raise RuntimeError("could not record AI usage")  # pragma: no cover


def summary(session: Session, row: AISettings | None, *, months: int = 6) -> dict[str, Any]:
    month = month_key()
    rows = session.scalars(select(AIUsage).where(AIUsage.month == month)).all()
    by_feature = {f: {"input_tokens": 0, "output_tokens": 0, "requests": 0} for f in FEATURES}
    for r in rows:
        by_feature[r.feature] = {
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "requests": r.requests,
        }
    history = [
        {"month": m, "tokens": int(t or 0)}
        for m, t in session.execute(
            select(AIUsage.month, func.sum(AIUsage.input_tokens + AIUsage.output_tokens))
            .group_by(AIUsage.month)
            .order_by(AIUsage.month.desc())
            .limit(months)
        ).all()
    ]
    total = sum(v["input_tokens"] + v["output_tokens"] for v in by_feature.values())
    limit = row.monthly_token_limit if row else 0
    return {
        "month": month,
        "used_tokens": total,
        "limit": limit,
        "remaining": max(0, limit - total) if limit else None,
        "limit_reached": bool(limit and total >= limit),
        "by_feature": [{"feature": f, **v} for f, v in by_feature.items()],
        "history": list(reversed(history)),
    }
