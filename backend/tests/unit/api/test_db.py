"""Database layer: UTC timestamps, sessions and Alembic migrations."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import inspect, select

from driftwise.db import migrate
from driftwise.db.base import Base, UTCDateTime, epoch_seconds
from driftwise.db.models import Event, User
from driftwise.db.session import Database
from tests.conftest import POSTGRES_URL, app_database


@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")
    yield database
    database.dispose()


def test_epoch_seconds_truncates_the_fraction(db: Database) -> None:
    """SQLite's strftime rounds to milliseconds; 11:59:59.9996 must still count as 11:59:59."""
    Base.metadata.create_all(db.engine)
    second = datetime(2026, 12, 20, 11, 59, 59, tzinfo=UTC)
    with db.session() as s:
        for micros in (0, 499_999, 999_499, 999_500, 999_999):
            stamp = second.replace(microsecond=micros)
            s.add(Event(type="t", title=str(micros), created_at=stamp))
        s.commit()
        found = {e.title: v for e, v in s.execute(select(Event, epoch_seconds(Event.created_at)))}
    assert len(found) == 5
    assert set(found.values()) == {int(second.timestamp())}


EXPECTED_TABLES = {
    "users",
    "api_keys",
    "ml_models",
    "model_card_texts",
    "shadow_tests",
    "shadow_predictions",
    "datasets",
    "predictions",
    "jobs",
    "drift_reports",
    "events",
    "policies",
    "accuracy_checks",
    "worker_heartbeats",
    "alembic_version",
}


def test_upgrade_head_creates_every_table(db: Database) -> None:
    migrate.upgrade(db.engine)
    assert set(inspect(db.engine).get_table_names()) >= EXPECTED_TABLES
    migrate.upgrade(db.engine)  # idempotent


def test_migration_matches_models(db: Database) -> None:
    """Autogenerate against the migrated DB must find nothing to change."""
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    migrate.upgrade(db.engine)
    with db.engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_downgrade_to_base_drops_tables(db: Database) -> None:
    migrate.upgrade(db.engine)
    migrate.downgrade(db.engine, "base")
    assert set(inspect(db.engine).get_table_names()) <= {"alembic_version"}


def test_api_key_limits_migration_keeps_existing_keys(tmp_path: Path) -> None:
    """0008: old keys stay full and unlimited; a downgrade must not turn a limited key into one."""
    from sqlalchemy import text

    with app_database(tmp_path) as url:
        database = Database(url)
        try:
            migrate.upgrade(database.engine, "0007")
            insert = (
                "INSERT INTO api_keys (id, name, prefix, hashed_key, user_id, created_at{}) "
                "VALUES ({}, 'k', 'dw_', '{}', 1, CURRENT_TIMESTAMP{})"
            )
            with database.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO users (id, email, name, hashed_password, role, is_active, "
                        "created_at) VALUES (1, 'a@b.co', 'a', 'x', 'admin', true, "
                        "CURRENT_TIMESTAMP)"
                    )
                )
                conn.execute(text(insert.format("", 1, "one", "")))
            migrate.upgrade(database.engine)
            with database.engine.begin() as conn:
                old = conn.execute(text("SELECT access, expires_at FROM api_keys")).one()
                assert tuple(old) == ("full", None)
                conn.execute(text(insert.format(", access", 2, "two", ", 'read'")))
            migrate.downgrade(database.engine, "0007")
            with database.engine.connect() as conn:
                rows = conn.execute(text("SELECT id, revoked_at FROM api_keys ORDER BY id")).all()
            assert [(i, revoked is None) for i, revoked in rows] == [(1, True), (2, False)]
        finally:
            database.dispose()


def test_accuracy_migration_gives_existing_policies_the_defaults(tmp_path: Path) -> None:
    """0011: old policies get the accuracy defaults; a downgrade removes the new job type only."""
    from sqlalchemy import text

    with app_database(tmp_path) as url:
        database = Database(url)
        try:
            migrate.upgrade(database.engine, "0010")
            with database.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO policies (id, model_name, enabled, "
                        "drift_check_interval_minutes, window_hours, min_samples, "
                        "drift_share_threshold, ks_pvalue_threshold, psi_threshold, auto_retrain, "
                        "auto_promote, promotion_metric, promotion_min_delta, include_feedback, "
                        "updated_at) VALUES (1, 'm', true, 60, 24, 50, 0.5, 0.05, 0.2, true, "
                        "true, 'accuracy', 0.005, true, CURRENT_TIMESTAMP)"
                    )
                )
            migrate.upgrade(database.engine)
            job = (
                "INSERT INTO jobs (id, type, model_name, status, trigger, params, logs, progress, "
                "created_at, cancel_requested) VALUES ({}, '{}', 'm', 'succeeded', '{}', '{{}}', "
                "'', 1, CURRENT_TIMESTAMP, false)"
            )
            with database.engine.begin() as conn:
                row = conn.execute(
                    text(
                        "SELECT accuracy_enabled, accuracy_floor, accuracy_drop, "
                        "accuracy_window_hours, accuracy_min_labels, accuracy_action "
                        "FROM policies"
                    )
                ).one()
                assert tuple(row) == (True, None, 0.05, 24, 30, "alert")
                conn.execute(text(job.format(1, "accuracy_check", "schedule")))
                conn.execute(text(job.format(2, "retrain_pipeline", "accuracy")))
            migrate.downgrade(database.engine, "0010")
            with database.engine.connect() as conn:
                jobs = conn.execute(text("SELECT id, trigger FROM jobs")).all()
                columns = {c["name"] for c in inspect(conn).get_columns("policies")}
            assert [tuple(j) for j in jobs] == [(2, "accuracy")]
            assert not any(c.startswith("accuracy_") for c in columns)
            assert "accuracy_checks" not in inspect(database.engine).get_table_names()
        finally:
            database.dispose()


def test_data_checks_migration_keeps_jobs_and_policies(tmp_path: Path) -> None:
    """0012: old policies warn; on the way down tune jobs live on as train jobs."""
    from sqlalchemy import text

    job = (
        "INSERT INTO jobs (id, type, status, trigger, params, logs, progress, created_at, "
        "cancel_requested) VALUES ({}, '{}', 'succeeded', 'manual', '{{}}', '', 1, "
        "CURRENT_TIMESTAMP, false)"
    )
    with app_database(tmp_path) as url:
        database = Database(url)
        try:
            migrate.upgrade(database.engine, "0011")
            with database.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO policies (model_name, enabled, drift_check_interval_minutes, "
                        "window_hours, min_samples, drift_share_threshold, ks_pvalue_threshold, "
                        "psi_threshold, auto_retrain, auto_promote, promotion_metric, "
                        "promotion_min_delta, guardrail_metrics, guardrail_tolerance, "
                        "include_feedback, updated_at) VALUES ('m', true, 60, 24, 50, 0.5, "
                        "0.05, 0.2, true, true, 'accuracy', 0.005, '[]', 0.05, true, "
                        "CURRENT_TIMESTAMP)"
                    )
                )
                conn.execute(text(job.format(1, "train")))
            migrate.upgrade(database.engine)
            with database.engine.begin() as conn:
                policy = conn.execute(text("SELECT data_check_policy FROM policies")).scalar()
                assert policy == "warn"
                assert conn.execute(text("SELECT data_checks FROM jobs")).scalar() is None
                conn.execute(text(job.format(2, "tune")))
            migrate.downgrade(database.engine, "0011")
            with database.engine.connect() as conn:
                types = conn.execute(text("SELECT id, type FROM jobs ORDER BY id")).all()
            assert [tuple(r) for r in types] == [(1, "train"), (2, "train")]
            columns = {c["name"] for c in inspect(database.engine).get_columns("jobs")}
            assert "data_checks" not in columns
        finally:
            database.dispose()


def test_shadow_migration_keeps_policies_and_steps_back(tmp_path: Path) -> None:
    """0013: old policies need no shadow test; a downgrade drops the tests and the fields."""
    from sqlalchemy import text

    with app_database(tmp_path) as url:
        database = Database(url)
        try:
            migrate.upgrade(database.engine, "0012")
            with database.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO policies (model_name, enabled, drift_check_interval_minutes, "
                        "window_hours, min_samples, drift_share_threshold, ks_pvalue_threshold, "
                        "psi_threshold, auto_retrain, auto_promote, promotion_metric, "
                        "promotion_min_delta, guardrail_metrics, guardrail_tolerance, "
                        "include_feedback, updated_at) VALUES ('m', true, 60, 24, 50, 0.5, "
                        "0.05, 0.2, true, true, 'accuracy', 0.005, '[]', 0.05, true, "
                        "CURRENT_TIMESTAMP)"
                    )
                )
            migrate.upgrade(database.engine)
            with database.engine.begin() as conn:
                row = conn.execute(
                    text(
                        "SELECT require_shadow, shadow_min_samples, shadow_min_agreement, "
                        "shadow_min_labeled, shadow_min_accuracy_delta FROM policies"
                    )
                ).one()
                assert tuple(row) == (False, 200, 0.9, 0, 0.0)
                conn.execute(
                    text(
                        "INSERT INTO shadow_tests (id, model_name, version, status, sample_rate, "
                        "origin, auto_promote, requests_sampled, rows_scored, dropped, errors, "
                        "started_at) VALUES (1, 'm', 2, 'running', 0.5, 'manual', false, 0, 0, "
                        "0, 0, CURRENT_TIMESTAMP)"
                    )
                )
            migrate.downgrade(database.engine, "0012")
            tables = inspect(database.engine).get_table_names()
            assert "shadow_tests" not in tables
            assert "shadow_predictions" not in tables
            columns = {c["name"] for c in inspect(database.engine).get_columns("policies")}
            assert not any(c.endswith("_shadow") or c.startswith("shadow_") for c in columns)
            assert "data_check_policy" in columns  # 0012 stays
        finally:
            database.dispose()


def test_offline_sql_renders_for_postgres(capsys: pytest.CaptureFixture[str]) -> None:
    from alembic import command

    cfg = migrate.alembic_config("postgresql+psycopg://u:p@localhost/driftwise")
    command.upgrade(cfg, "head", sql=True)
    sql = capsys.readouterr().out
    assert "CREATE TABLE users" in sql
    assert "TIMESTAMP WITH TIME ZONE" in sql
    assert "JSON" in sql


def test_utc_datetime_roundtrip_is_aware(db: Database) -> None:
    migrate.upgrade(db.engine)
    ist = timezone(timedelta(hours=5, minutes=30))
    with db.session() as s:
        s.add(Event(type="t", title="x", created_at=datetime(2026, 1, 1, 12, 0, tzinfo=ist)))
        s.add(Event(type="t", title="naive", created_at=datetime(2026, 1, 1, 12, 0)))
        s.commit()
    with db.session() as s:
        aware, naive = s.scalars(select(Event).order_by(Event.id)).all()
    assert aware.created_at == datetime(2026, 1, 1, 6, 30, tzinfo=UTC)
    assert aware.created_at.tzinfo is not None
    assert naive.created_at == datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def test_utc_type_handles_none() -> None:
    t = UTCDateTime()
    from sqlalchemy.dialects import postgresql, sqlite

    assert t.process_bind_param(None, sqlite.dialect()) is None
    assert t.process_result_value(None, sqlite.dialect()) is None
    value = datetime(2026, 1, 1, tzinfo=UTC)
    assert t.process_bind_param(value, postgresql.dialect()) == value
    assert t.process_result_value(value, postgresql.dialect()) == value


def test_session_rolls_back_on_error(db: Database) -> None:
    migrate.upgrade(db.engine)

    def failing_unit_of_work() -> None:
        with db.session() as s:
            s.add(User(email="a@b.co", name="a", hashed_password="x", role="viewer"))
            s.flush()
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        failing_unit_of_work()
    with db.session() as s:
        assert s.scalars(select(User)).all() == []


def test_ping_and_dialect(db: Database) -> None:
    assert db.ping() >= 0
    assert db.dialect == "sqlite"
    with db.engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
        assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1


@pytest.mark.skipif(not POSTGRES_URL, reason="set DRIFTWISE_TEST_POSTGRES_URL to run")
def test_postgres_upgrade_and_model_parity(tmp_path: Path) -> None:
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    with app_database(tmp_path) as url:
        database = Database(url)
        try:
            migrate.upgrade(database.engine)
            migrate.upgrade(database.engine)
            assert set(inspect(database.engine).get_table_names()) >= EXPECTED_TABLES
            with database.engine.connect() as conn:
                assert compare_metadata(MigrationContext.configure(conn), Base.metadata) == []
            migrate.downgrade(database.engine, "base")
        finally:
            database.dispose()


def test_registry_sets_fail_fast_mlflow_http_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.services.context import MLFLOW_HTTP_DEFAULTS, AppContext
    from tests.conftest import make_settings

    for key in MLFLOW_HTTP_DEFAULTS:
        monkeypatch.setenv(key, "placeholder")  # records the original value for teardown
        monkeypatch.delenv(key)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")  # an operator's choice wins
    store = {"tracking_uri": "http://127.0.0.1:9", "artifact_root": str(tmp_path / "a")}
    ctx = AppContext(make_settings(tmp_path, store))
    try:
        assert ctx.registry.is_remote
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "60"
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "2"
    finally:
        ctx.close()
