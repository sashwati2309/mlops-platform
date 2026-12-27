"""Programmatic Alembic migrations.

The Alembic environment ships inside the package (``driftwise/db/alembic``) so migrations run the
same way from a source checkout, a wheel or a container image. ``backend/alembic.ini`` points at it
for the ``alembic`` CLI.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text

logger = logging.getLogger(__name__)

ALEMBIC_DIR = Path(__file__).with_name("alembic")

#: Arbitrary constant used for a Postgres advisory lock so concurrent starters (API + worker)
#: never race on the initial migration.
_PG_LOCK_ID = 7_203_311


def alembic_config(url: str) -> Config:
    """An Alembic ``Config`` targeting ``url`` with the packaged script location."""
    cfg = Config()
    cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def upgrade(engine: Engine, revision: str = "head") -> None:
    """Upgrade the database behind ``engine`` to ``revision`` (default ``head``)."""
    cfg = alembic_config(engine.url.render_as_string(hide_password=False))
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _PG_LOCK_ID})
        cfg.attributes["connection"] = connection
        command.upgrade(cfg, revision)
    logger.info("Database schema is at %s", revision)


def is_backwards(engine: Engine, revision: str) -> bool:
    """Whether ``revision`` is older than the database. ``ValueError`` when it does not exist."""
    script = ScriptDirectory(str(ALEMBIC_DIR))
    # Migrations form one line, oldest last in walk_revisions().
    order = [r.revision for r in script.walk_revisions()][::-1]
    if revision not in order:
        raise ValueError(f"unknown version {revision!r}; choose from {', '.join(order)}")
    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    return current is not None and order.index(revision) < order.index(current)


def downgrade(engine: Engine, revision: str) -> None:
    """Downgrade the database behind ``engine`` to ``revision``."""
    cfg = alembic_config(engine.url.render_as_string(hide_password=False))
    with engine.begin() as connection:
        cfg.attributes["connection"] = connection
        command.downgrade(cfg, revision)
