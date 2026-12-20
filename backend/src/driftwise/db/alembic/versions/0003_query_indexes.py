"""Indexes for the overview KPIs and the per-model activity feed (P6-02).

* ``predictions.label_at`` — "labelled in the last 24 h" scanned the whole table.
* ``events (model_name, created_at)`` — the model activity feed filters by model and orders by
  time; it replaces the single-column ``ix_events_model_name``.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-20 18:10:00
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("predictions", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_predictions_label_at"), ["label_at"], unique=False)
    with op.batch_alter_table("events", schema=None) as batch_op:
        batch_op.create_index("ix_events_model_created", ["model_name", "created_at"], unique=False)
        batch_op.drop_index(batch_op.f("ix_events_model_name"))


def downgrade() -> None:
    with op.batch_alter_table("events", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_events_model_name"), ["model_name"], unique=False)
        batch_op.drop_index("ix_events_model_created")
    with op.batch_alter_table("predictions", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_predictions_label_at"))
