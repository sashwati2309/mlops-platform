"""Data checks before training (X-08): results on jobs and datasets, and the policy's choice.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-27 15:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("data_checks", sa.JSON(), nullable=True))
    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.add_column(sa.Column("checks", sa.JSON(), nullable=True))
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "data_check_policy", sa.String(length=10), nullable=False, server_default="warn"
            )
        )


def downgrade() -> None:
    # The older version knows no tune jobs and would fail to list them. Each one ended with a
    # normal training of its winner (same result fields), so it lives on as a train job.
    op.execute("UPDATE jobs SET type = 'train' WHERE type = 'tune'")
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.drop_column("data_check_policy")
    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.drop_column("checks")
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.drop_column("data_checks")
