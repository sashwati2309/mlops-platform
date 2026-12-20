"""Alembic environment for the Driftwise application database."""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import engine_from_config, pool

from driftwise.db.models import Base

config = context.config
target_metadata = Base.metadata

# The alembic CLI honours the same variable as the application.
if os.environ.get("DRIFTWISE_DATABASE_URL") and "connection" not in config.attributes:
    config.set_main_option(
        "sqlalchemy.url", os.environ["DRIFTWISE_DATABASE_URL"].replace("%", "%%")
    )


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it (``alembic upgrade head --sql``)."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run against a live connection (re-using one passed in by ``driftwise.db.migrate``)."""
    connection = config.attributes.get("connection")
    if connection is not None:
        context.configure(
            connection=connection, target_metadata=target_metadata, render_as_batch=True
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as conn:
        context.configure(connection=conn, target_metadata=target_metadata, render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
