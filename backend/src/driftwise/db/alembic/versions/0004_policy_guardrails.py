"""Add promotion-gate guardrails to ``policies`` (review R-09).

``guardrail_metrics`` lists secondary metrics a candidate may not regress on by more than
``guardrail_tolerance`` while it beats the champion on the primary metric. Existing policies get
the defaults (log loss and ROC AUC, tolerance 0.05).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-25 10:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "guardrail_metrics",
                sa.JSON(),
                nullable=False,
                server_default=sa.text('\'["log_loss", "roc_auc_ovr"]\''),
            )
        )
        batch_op.add_column(
            sa.Column(
                "guardrail_tolerance",
                sa.Float(),
                nullable=False,
                server_default=sa.text("0.05"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.drop_column("guardrail_tolerance")
        batch_op.drop_column("guardrail_metrics")
