"""Shadow tests of a challenger before approval (X-09).

``shadow_tests`` holds one row per test (a candidate version, its sample rate, budget and end
time, counters and the frozen result). ``shadow_predictions`` holds the candidate's answer to each
sampled prediction of the champion, linked by the prediction id. Five policy fields let the
promotion gate require a passed shadow test; existing policies do not (``require_shadow`` false).

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-27 18:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("require_shadow", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(
            sa.Column(
                "shadow_min_samples", sa.Integer(), nullable=False, server_default=sa.text("200")
            )
        )
        batch_op.add_column(
            sa.Column(
                "shadow_min_agreement", sa.Float(), nullable=False, server_default=sa.text("0.9")
            )
        )
        batch_op.add_column(
            sa.Column(
                "shadow_min_labeled", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "shadow_min_accuracy_delta",
                sa.Float(),
                nullable=False,
                server_default=sa.text("0.0"),
            )
        )

    op.create_table(
        "shadow_tests",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("champion_version", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("sample_rate", sa.Float(), nullable=False),
        sa.Column("max_requests", sa.Integer(), nullable=True),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("origin", sa.String(length=20), nullable=False),
        sa.Column("auto_promote", sa.Boolean(), nullable=False),
        sa.Column("requests_sampled", sa.Integer(), nullable=False),
        sa.Column("rows_scored", sa.Integer(), nullable=False),
        sa.Column("dropped", sa.Integer(), nullable=False),
        sa.Column("errors", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("started_by", sa.String(length=320), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_by", sa.String(length=320), nullable=True),
        sa.Column("finish_reason", sa.String(length=30), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_shadow_tests")),
    )
    with op.batch_alter_table("shadow_tests", schema=None) as batch_op:
        batch_op.create_index(
            "ix_shadow_tests_model_status", ["model_name", "status"], unique=False
        )

    op.create_table(
        "shadow_predictions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("test_id", sa.Integer(), nullable=False),
        sa.Column("prediction_id", sa.String(length=36), nullable=False),
        sa.Column("champion_version", sa.Integer(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("prediction", sa.String(length=200), nullable=False),
        sa.Column("class_index", sa.Integer(), nullable=False),
        sa.Column("probabilities", sa.JSON(), nullable=True),
        sa.Column("agrees", sa.Boolean(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["prediction_id"],
            ["predictions.id"],
            name=op.f("fk_shadow_predictions_prediction_id_predictions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["test_id"],
            ["shadow_tests.id"],
            name=op.f("fk_shadow_predictions_test_id_shadow_tests"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_shadow_predictions")),
    )
    with op.batch_alter_table("shadow_predictions", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_shadow_predictions_prediction_id"), ["prediction_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_shadow_predictions_test_id"), ["test_id"], unique=False
        )


def downgrade() -> None:
    with op.batch_alter_table("shadow_predictions", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_shadow_predictions_test_id"))
        batch_op.drop_index(batch_op.f("ix_shadow_predictions_prediction_id"))
    op.drop_table("shadow_predictions")
    with op.batch_alter_table("shadow_tests", schema=None) as batch_op:
        batch_op.drop_index("ix_shadow_tests_model_status")
    op.drop_table("shadow_tests")
    with op.batch_alter_table("policies", schema=None) as batch_op:
        batch_op.drop_column("shadow_min_accuracy_delta")
        batch_op.drop_column("shadow_min_labeled")
        batch_op.drop_column("shadow_min_agreement")
        batch_op.drop_column("shadow_min_samples")
        batch_op.drop_column("require_shadow")
