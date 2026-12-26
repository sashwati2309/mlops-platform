"""Shared fixtures for the Driftwise backend test suite.

Isolation model:
* every test gets a fresh SQLite application database and ``DATA_DIR`` (cheap: one migration);
* the MLflow store (SQLite + artifact folder) is shared per session because creating it is slow —
  tests therefore use unique model names (see ``model_name``).
"""

from __future__ import annotations

import itertools
import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

from driftwise.config import Settings

#: Set to a Postgres server URL (e.g. ``postgresql+psycopg://postgres:pw@localhost:5432/postgres``)
#: to run the suite against Postgres: every test then gets its own throw-away database.
POSTGRES_URL = os.environ.get("DRIFTWISE_TEST_POSTGRES_URL")
ADMIN_EMAIL = "admin@driftwise.dev"
PASSWORD = "driftwise-test"
_counter = itertools.count(1)


@pytest.fixture(autouse=True)
def _fast_bcrypt(monkeypatch: pytest.MonkeyPatch) -> None:
    """bcrypt cost 4 keeps auth-heavy tests fast (production uses 12)."""
    from driftwise.services import security

    monkeypatch.setattr(security, "BCRYPT_ROUNDS", 4)


@pytest.fixture(scope="session")
def mlflow_store(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("mlflow")
    return {
        "tracking_uri": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        "artifact_root": str(root / "artifacts"),
    }


@contextmanager
def app_database(tmp_path: Path) -> Iterator[str]:
    """A fresh application database URL: a SQLite file, or a new Postgres database."""
    if not POSTGRES_URL:
        yield f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
        return
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    name = f"dw_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine(POSTGRES_URL, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield make_url(POSTGRES_URL).set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def make_settings(tmp_path: Path, mlflow_store: dict[str, str], **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "environment": "test",
        "database_url": f"sqlite:///{(tmp_path / 'app.db').as_posix()}",
        "mlflow_tracking_uri": mlflow_store["tracking_uri"],
        "mlflow_artifact_root": mlflow_store["artifact_root"],
        "data_dir": tmp_path / "data",
        "secret_key": "test-secret-key-with-enough-entropy-0123456789",
        "admin_email": ADMIN_EMAIL,
        "admin_password": PASSWORD,
        "model_cache_ttl_seconds": 60.0,
        "worker_poll_seconds": 0.05,
        "scheduler_tick_seconds": 0.05,
        "log_level": "INFO",
        "run_worker_in_process": False,
        "demo_mode": False,
        "auto_migrate": True,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture
def settings(tmp_path: Path, mlflow_store: dict[str, str]) -> Iterator[Settings]:
    with app_database(tmp_path) as url:
        yield make_settings(tmp_path, mlflow_store, database_url=url)


@pytest.fixture
def ctx(settings: Settings) -> Iterator[Any]:
    from driftwise.services.context import AppContext
    from driftwise.services.users import ensure_bootstrap_admin

    context = AppContext(settings)
    context.migrate()
    with context.db.session() as session:
        ensure_bootstrap_admin(session, settings)
    yield context
    context.close()


@pytest.fixture
def session(ctx: Any) -> Iterator[Any]:
    with ctx.db.session() as s:
        yield s


@pytest.fixture
def app(ctx: Any) -> Any:
    from driftwise.api.app import create_app

    return create_app(ctx=ctx)


@pytest.fixture
def client(app: Any) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def model_name() -> str:
    """A model name unique within the shared MLflow store."""
    return f"m{next(_counter)}-{uuid.uuid4().hex[:6]}"


class Auth:
    """Creates users per role and hands out request headers."""

    def __init__(self, client: Any, ctx: Any) -> None:
        self.client = client
        self.ctx = ctx
        self._headers: dict[str, dict[str, str]] = {}

    def login(self, email: str, password: str = PASSWORD) -> dict[str, str]:
        response = self.client.post(
            "/api/v1/auth/login", json={"email": email, "password": password}
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def headers(self, role: str) -> dict[str, str]:
        if role not in self._headers:
            if role == "admin":
                self._headers[role] = self.login(ADMIN_EMAIL)
            else:
                from driftwise.services.users import create_user

                email = f"{role}@driftwise.dev"
                with self.ctx.db.session() as s:
                    create_user(s, email=email, name=role.title(), password=PASSWORD, role=role)
                self._headers[role] = self.login(email)
        return self._headers[role]

    @property
    def admin(self) -> dict[str, str]:
        return self.headers("admin")

    @property
    def editor(self) -> dict[str, str]:
        return self.headers("editor")

    @property
    def viewer(self) -> dict[str, str]:
        return self.headers("viewer")


@pytest.fixture
def auth(client: Any, ctx: Any) -> Auth:
    return Auth(client, ctx)


@pytest.fixture
def run_jobs(ctx: Any) -> Callable[[], int]:
    """Drain the job queue synchronously in the test thread."""
    from driftwise.worker.runner import Worker

    worker = Worker(ctx, worker_id="test-worker", run_scheduler=False, log_flush_interval=0.05)

    def _run() -> int:
        return worker.run_until_empty()

    return _run


# --------------------------------------------------------------------------- module-scoped env
class Env:
    """A running app with users and one trained, promoted model (shared by a test module)."""

    def __init__(self, ctx: Any, client: Any, auth: Auth, model: str) -> None:
        self.ctx = ctx
        self.client = client
        self.auth = auth
        self.model = model

    def run_jobs(self) -> int:
        from driftwise.worker.runner import Worker

        return Worker(
            self.ctx, worker_id="test-worker", run_scheduler=False, log_flush_interval=0.05
        ).run_until_empty()


def create_trained_model(
    client: Any,
    headers: dict[str, str],
    run: Callable[[], int],
    name: str,
    dataset: str = "iris",
    algorithm: str | None = None,
) -> str:
    body: dict[str, Any] = {"name": name, "display_name": name.title(), "dataset": dataset}
    if algorithm:
        body["algorithm"] = algorithm
    response = client.post("/api/v1/models", json=body, headers=headers)
    assert response.status_code == 201, response.text
    run()
    job = client.get(f"/api/v1/jobs/{response.json()['initial_job_id']}", headers=headers).json()
    assert job["status"] == "succeeded", job["logs"]
    return name


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory, mlflow_store: dict[str, str]) -> Iterator[Env]:
    from driftwise.services import security
    from driftwise.services.context import AppContext

    original_rounds = security.BCRYPT_ROUNDS
    security.BCRYPT_ROUNDS = 4
    tmp = tmp_path_factory.mktemp("env")
    with app_database(tmp) as url:
        context = AppContext(make_settings(tmp, mlflow_store, database_url=url))
        yield from _env(context)
    security.BCRYPT_ROUNDS = original_rounds


def _env(context: Any) -> Iterator[Env]:
    from fastapi.testclient import TestClient

    from driftwise.api.app import create_app

    with TestClient(create_app(ctx=context)) as test_client:
        auth = Auth(test_client, context)
        holder = Env(context, test_client, auth, "")
        holder.model = create_trained_model(
            test_client, auth.editor, holder.run_jobs, f"shared-{uuid.uuid4().hex[:8]}"
        )
        yield holder
    context.close()
