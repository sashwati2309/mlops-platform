"""Live accuracy checks: policy fields and the table ``accuracy_checks`` (X-10b).

Existing policies get the defaults: checks on, no absolute floor, at most 5 accuracy points
below the champion's hold-out accuracy over 24 hours with at least 30 labels, and an alert (no
automatic retrain).

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-27 15:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("accuracy_enabled", sa.Boolean(), nullable=False, server_default=sa.true())
        )
        batch_op.add_column(sa.Column("accuracy_floor", sa.Float(), nullable=True))
        batch_op.add_column(
            sa.Column("accuracy_drop", sa.Float(), nullable=True, server_default=sa.text("0.05"))
        )
        batch_op.add_column(
            sa.Column(
                "accuracy_window_hours",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("24"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "accuracy_min_labels",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("30"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "accuracy_action",
                sa.String(length=20),
                nullable=False,
                server_default="alert",
            )
        )
    op.create_table(
        "accuracy_checks",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=False),
        sa.Column("model_version", sa.Integer(), nullable=True),
        sa.Column("job_id", sa.Integer(), nullable=True),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("n_labeled", sa.Integer(), nullable=False),
        sa.Column("n_correct", sa.Integer(), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=True),
        sa.Column("baseline", sa.Float(), nullable=True),
        sa.Column("threshold", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_accuracy_checks")),
    )
    with op.batch_alter_table("accuracy_checks", schema=None) as batch_op:
        batch_op.create_index(
            "ix_accuracy_checks_model_created", ["model_name", "created_at"], unique=False
        )


def downgrade() -> None:
    # The older code cannot list jobs of a type it does not know. Retrains with the trigger
    # ``accuracy`` stay: the trigger is free text there.
    op.execute("DELETE FROM jobs WHERE type = 'accuracy_check'")
    op.drop_table("accuracy_checks")
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.drop_column("accuracy_action")
        batch_op.drop_column("accuracy_min_labels")
        batch_op.drop_column("accuracy_window_hours")
        batch_op.drop_column("accuracy_drop")
        batch_op.drop_column("accuracy_floor")
        batch_op.drop_column("accuracy_enabled")
