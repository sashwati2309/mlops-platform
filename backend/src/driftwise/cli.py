"""The ``driftwise`` command-line interface.

Server processes (``api``, ``worker``, ``dev``) plus operational commands that run jobs inline
(``train``, ``drift``, ``simulate``, ``seed``) so they work without a separate worker.
Every command reads the same ``DRIFTWISE_*`` settings as the API.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from driftwise import __version__

app = typer.Typer(
    name="driftwise",
    help="Driftwise — self-healing MLOps: train, ship, monitor and retrain models on autopilot.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)

DEV_DEFAULTS = {
    "DRIFTWISE_DATABASE_URL": "sqlite:///./.driftwise/app.db",
    "DRIFTWISE_MLFLOW_TRACKING_URI": "sqlite:///./.driftwise/mlflow.db",
    "DRIFTWISE_MLFLOW_ARTIFACT_ROOT": "./.driftwise/mlartifacts",
    "DRIFTWISE_RUN_WORKER_IN_PROCESS": "true",
}


# ----------------------------------------------------------------------------- helpers
def _context() -> Any:
    from driftwise.config import get_settings
    from driftwise.logging import configure_logging
    from driftwise.services.context import AppContext

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    ctx = AppContext(settings)
    if settings.auto_migrate:
        ctx.migrate()
    return ctx


def _echo_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _fail(message: str, code: int = 1) -> None:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


def _run_inline(ctx: Any, job_type: str, model_name: str | None, params: dict[str, Any]) -> Any:
    """Queue a job and execute it in this process; returns the finished job."""
    from driftwise.errors import DriftwiseError
    from driftwise.services import jobs
    from driftwise.services import models as model_service
    from driftwise.worker.runner import Worker

    with ctx.db.session() as session:
        try:
            if model_name:
                model_service.get_active_model(session, model_name)
            job = jobs.enqueue(
                session, job_type, model_name=model_name, params=params, created_by="cli"
            )
        except DriftwiseError as exc:
            _fail(exc.message)
        worker = Worker(ctx, worker_id=f"cli-{os.getpid()}", run_scheduler=False)
        if not jobs.claim(session, job.id, worker.worker_id):
            _fail(f"job {job.id} was claimed by another worker")
        job = jobs.get_job(session, job.id)
    status = worker.execute(job)
    with ctx.db.session() as session:
        finished = jobs.get_job(session, job.id)
    color = typer.colors.GREEN if status == "succeeded" else typer.colors.RED
    typer.secho(f"Job #{finished.id} ({job_type}) {status}", fg=color, err=True)
    if status != "succeeded":
        typer.echo(finished.logs[-4000:], err=True)
        raise typer.Exit(1)
    return finished


def _apply_dev_defaults() -> None:
    for key, value in DEV_DEFAULTS.items():
        os.environ.setdefault(key, value)
    from driftwise.config import get_settings

    get_settings.cache_clear()


# ----------------------------------------------------------------------------- servers
@app.command()
def api(
    host: Annotated[
        str, typer.Option(help="Interface to bind (containers pass --host 0.0.0.0).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Auto-reload on code changes (dev).")] = False,
    workers: Annotated[int, typer.Option(help="Uvicorn worker processes.")] = 1,
    forwarded_allow_ips: Annotated[
        str,
        typer.Option(
            envvar="FORWARDED_ALLOW_IPS",
            help=(
                "Comma-separated proxy addresses or CIDR networks whose X-Forwarded-For / "
                "X-Forwarded-Proto headers are trusted (the client IP then comes from the "
                "header, e.g. for login rate limiting). '*' trusts everyone; only use it when "
                "nothing but the proxy can reach the API."
            ),
        ),
    ] = "127.0.0.1",
) -> None:
    """Run the HTTP API (FastAPI + uvicorn)."""
    import uvicorn

    uvicorn.run(
        "driftwise.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        workers=workers,
        log_config=None,
        proxy_headers=True,
        forwarded_allow_ips=forwarded_allow_ips,
    )


@app.command()
def worker(
    scheduler: Annotated[
        bool, typer.Option(help="Also run the policy scheduler (enable in one worker only).")
    ] = True,
    once: Annotated[bool, typer.Option(help="Drain the queue once and exit.")] = False,
) -> None:
    """Run the background job worker (training, drift checks, retraining, simulation)."""
    from driftwise.worker.runner import Worker

    ctx = _context()
    runner = Worker(ctx, run_scheduler=scheduler)
    if once:
        runner.maybe_tick(force=True)
        count = runner.run_until_empty()
        typer.echo(f"Processed {count} job(s)")
        return

    def _stop(signum: int, _frame: Any) -> None:
        typer.echo(f"Received signal {signum}; finishing the current job…", err=True)
        runner.stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    runner.run_forever()


@app.command()
def dev(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    demo: Annotated[bool, typer.Option(help="Seed demo data before starting.")] = False,
) -> None:
    """Zero-config local mode: API + in-process worker on SQLite and a local MLflow store."""
    _apply_dev_defaults()
    if demo:
        os.environ.setdefault("DRIFTWISE_DEMO_MODE", "true")
        _apply_dev_defaults()
    from driftwise.config import get_settings

    settings = get_settings()
    if demo:
        from driftwise.services import seed as seed_service

        ctx = _context()
        seed_service.seed_demo(ctx, log=lambda msg: typer.echo(f"  {msg}", err=True))
        ctx.close()
    # Only builds the URL printed for humans; nothing binds here.
    local = host in ("127.0.0.1", "0.0.0.0")  # noqa: S104  # nosec B104
    base = f"http://{'localhost' if local else host}:{port}"
    typer.secho(f"\n  {settings.app_name} dev server", bold=True, err=True)
    typer.echo(f"  API          {base}/api/v1", err=True)
    typer.echo(f"  Swagger UI   {base}/api/docs", err=True)
    typer.echo(f"  ReDoc        {base}/api/redoc", err=True)
    typer.echo(f"  Health       {base}/healthz", err=True)
    typer.echo(f"  Database     {settings.database_url}", err=True)
    typer.echo(f"  MLflow store {settings.mlflow_tracking_uri}", err=True)
    typer.echo(f"  Admin login  {settings.admin_email} / {settings.bootstrap_password}\n", err=True)
    import uvicorn

    uvicorn.run("driftwise.api.app:create_app", factory=True, host=host, port=port, log_config=None)


# ----------------------------------------------------------------------------- operations
@app.command()
def migrate(
    to: Annotated[
        str | None,
        typer.Option(help="Go to this database version instead, also backwards, e.g. 0006."),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before going backwards.")] = False,
) -> None:
    """Apply database migrations (also done automatically on start-up when AUTO_MIGRATE=true).

    Before you return to an older Driftwise version, stop the API and the worker and use --to with
    this newer version: older code cannot open a newer database.
    """
    from driftwise.config import get_settings
    from driftwise.db import migrate as migrations
    from driftwise.services.context import AppContext

    ctx = AppContext(get_settings())
    if to is not None:
        try:
            backwards = migrations.is_backwards(ctx.db.engine, to)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--to") from exc
        if backwards:
            if not yes:
                typer.confirm(
                    f"Going back to {to} deletes data that only newer versions know. Continue?",
                    abort=True,
                )
            migrations.downgrade(ctx.db.engine, to)
        else:
            migrations.upgrade(ctx.db.engine, to)
        typer.echo(f"Database is at version {to}")
        return
    ctx.migrate()
    typer.echo("Database is up to date")


@app.command("rotate-secrets")
def rotate_secrets() -> None:
    """Re-encrypt stored secrets (AI provider keys) with the current encryption key.

    Set the new key in DRIFTWISE_ENCRYPTION_KEY and the old one in DRIFTWISE_ENCRYPTION_OLD_KEYS
    first; afterwards the old key can be removed.
    """
    from driftwise.services.ai import connection, crypto

    ctx = _context()
    with ctx.db.session() as session:
        row = connection.get_row(session)
        count = 0
        for name in ("api_key_encrypted", "service_account_encrypted"):
            token = getattr(row, name, None) if row is not None else None
            if not token:
                continue
            try:
                setattr(row, name, crypto.rotate(ctx.settings, token))
            except crypto.SecretUnreadableError:
                _fail(
                    "a stored secret cannot be decrypted with DRIFTWISE_ENCRYPTION_KEY or "
                    "DRIFTWISE_ENCRYPTION_OLD_KEYS; add the old key and run this again"
                )
            count += 1
        session.commit()
    typer.echo(f"Re-encrypted {count} secret(s) with the current key")


@app.command()
def seed(
    demo: Annotated[
        bool, typer.Option(help="Create demo users, models, history, drift and events.")
    ] = False,
) -> None:
    """Create the bootstrap admin (and, with --demo, a rich demo dataset). Idempotent."""
    from driftwise.services import users

    ctx = _context()
    with ctx.db.session() as session:
        admin = users.ensure_bootstrap_admin(session, ctx.settings)
    typer.echo(
        f"Bootstrap admin {'created' if admin else 'already present'}: {ctx.settings.admin_email}"
    )
    if demo:
        from driftwise.services import seed as seed_service

        started = time.perf_counter()
        result = seed_service.seed_demo(ctx, log=lambda msg: typer.echo(f"  {msg}", err=True))
        _echo_json(result)
        typer.echo(f"Demo seed finished in {time.perf_counter() - started:.1f}s", err=True)


@app.command()
def train(
    model: Annotated[str, typer.Argument(help="Model name, e.g. iris-classifier.")],
    algorithm: Annotated[
        str | None,
        typer.Option(help="random_forest | gradient_boosting | logistic_regression"),
    ] = None,
    promote: Annotated[
        bool | None,
        typer.Option("--promote/--no-promote", help="Override the policy's auto_promote."),
    ] = None,
    feedback: Annotated[
        bool | None,
        typer.Option("--feedback/--no-feedback", help="Override include_feedback."),
    ] = None,
) -> None:
    """Train a new version now (reference + labelled feedback) and apply the promotion gate."""
    params: dict[str, Any] = {}
    if algorithm:
        params["algorithm"] = algorithm
    if promote is not None:
        params["auto_promote"] = promote
    if feedback is not None:
        params["include_feedback"] = feedback
    job = _run_inline(_context(), "train", model, params)
    _echo_json(job.result)


@app.command()
def promote(
    model: Annotated[str, typer.Argument(help="Model name.")],
    version: Annotated[int, typer.Argument(help="Version to make champion.")],
    reason: Annotated[str, typer.Option(help="Why (recorded on the version).")] = "manual (cli)",
) -> None:
    """Point the champion alias at VERSION."""
    from driftwise.errors import DriftwiseError
    from driftwise.services import models as model_service

    ctx = _context()
    with ctx.db.session() as session:
        try:
            row = model_service.get_model(session, model)
            data = model_service.promote(ctx, session, row, version, actor="cli", reason=reason)
        except DriftwiseError as exc:
            _fail(exc.message)
    typer.echo(f"{model} v{data['version']} is now champion")


@app.command()
def drift(
    model: Annotated[str, typer.Argument(help="Model name.")],
    window_hours: Annotated[int | None, typer.Option(help="Override the policy window.")] = None,
    min_samples: Annotated[int | None, typer.Option(help="Override min_samples.")] = None,
) -> None:
    """Run a drift check now and print the summary."""
    params: dict[str, Any] = {}
    if window_hours:
        params["window_hours"] = window_hours
    if min_samples:
        params["min_samples"] = min_samples
    job = _run_inline(_context(), "drift_check", model, params)
    _echo_json(job.result)


@app.command()
def simulate(
    model: Annotated[str, typer.Argument(help="Model name.")],
    n: Annotated[int, typer.Option("--n", help="Requests per batch.")] = 200,
    drift: Annotated[float, typer.Option(help="Drift strength 0..1.")] = 0.0,
    features: Annotated[
        str | None, typer.Option(help="Comma-separated features to drift (default: all).")
    ] = None,
    label_fraction: Annotated[float, typer.Option(help="Share of rows labelled.")] = 0.5,
    forever: Annotated[bool, typer.Option(help="Keep sending batches until interrupted.")] = False,
    interval: Annotated[float, typer.Option(help="Seconds between batches with --forever.")] = 10.0,
) -> None:
    """Send synthetic traffic (optionally drifted) through the serving path, with feedback."""
    from driftwise.errors import DriftwiseError
    from driftwise.services import models as model_service
    from driftwise.services import simulation

    ctx = _context()
    drift_features = [f.strip() for f in features.split(",") if f.strip()] if features else None
    if not forever:
        job = _run_inline(
            ctx,
            "simulate_traffic",
            model,
            {
                "n": n,
                "drift": drift,
                "drift_features": drift_features or [],
                "label_fraction": label_fraction,
            },
        )
        _echo_json(job.result)
        return
    batches = 0
    try:
        while True:
            with ctx.db.session() as session:
                try:
                    row = model_service.get_active_model(session, model)
                    result = simulation.simulate(
                        ctx,
                        session,
                        row,
                        n=n,
                        drift=drift,
                        drift_features=drift_features,
                        label_fraction=label_fraction,
                    )
                except DriftwiseError as exc:
                    typer.secho(f"batch skipped: {exc.message}", fg=typer.colors.YELLOW, err=True)
                    result = None
            batches += 1
            if result:
                typer.echo(
                    f"batch {batches}: {result['n']} predictions, {result['labeled']} labelled"
                )
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.echo(f"Stopped after {batches} batch(es)", err=True)


@app.command("create-user")
def create_user(
    email: Annotated[str, typer.Argument(help="Login email.")],
    role: Annotated[str, typer.Option(help="viewer | editor | admin")] = "viewer",
    name: Annotated[str, typer.Option(help="Display name.")] = "",
    password: Annotated[
        str,
        typer.Option(
            prompt=True,
            hide_input=True,
            confirmation_prompt=True,
            help="Password (prompted when omitted).",
        ),
        # The empty default is a placeholder: typer prompts whenever the option is omitted.
    ] = "",  # nosec B107
) -> None:
    """Create a console user."""
    from driftwise.errors import DriftwiseError
    from driftwise.services import users

    ctx = _context()
    with ctx.db.session() as session:
        try:
            user = users.create_user(
                session, email=email, name=name, password=password, role=role, actor="cli"
            )
        except DriftwiseError as exc:
            _fail(exc.message)
    typer.echo(f"Created {user.role} {user.email} (id {user.id})")


@app.command("reset-password")
def reset_password(
    email: Annotated[str, typer.Argument(help="Login email of the account.")],
    password: Annotated[
        str,
        typer.Option(
            prompt="New password",
            hide_input=True,
            confirmation_prompt=True,
            help="New password, at least 8 characters (prompted when omitted).",
        ),
        # The empty default is a placeholder: typer prompts whenever the option is omitted.
    ] = "",  # nosec B107
) -> None:
    """Set a new password for a user (for example a forgotten admin password).

    Signs that user out of every existing session; their API keys keep working.
    """
    from driftwise.errors import DriftwiseError
    from driftwise.services import users

    ctx = _context()
    with ctx.db.session() as session:
        try:
            user = users.reset_password(session, email, password, actor="cli")
        except DriftwiseError as exc:
            _fail(exc.message)
    typer.echo(f"Password reset for {user.email}; existing sessions were signed out")


@app.command("export-openapi")
def export_openapi(
    path: Annotated[Path, typer.Argument(help="Output file, e.g. docs/api/openapi.json.")],
) -> None:
    """Write the OpenAPI document (no database or MLflow connection needed)."""
    import tempfile

    from driftwise.api.app import create_app
    from driftwise.config import Settings, sqlite_url

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            database_url="sqlite://",
            mlflow_tracking_uri=sqlite_url(Path(tmp, "mlflow.db")),
            mlflow_artifact_root=str(Path(tmp, "artifacts")),
            data_dir=Path(tmp, "data"),
            auto_migrate=False,
            environment="development",
        )
        schema = create_app(settings).openapi()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit LF: the committed document must not change when exported on Windows.
    path.write_text(
        json.dumps(schema, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n"
    )
    typer.echo(f"Wrote OpenAPI {schema['openapi']} with {len(schema['paths'])} paths to {path}")


@app.command()
def version() -> None:
    """Print the Driftwise version."""
    typer.echo(f"driftwise {__version__} (python {sys.version.split()[0]})")


if __name__ == "__main__":  # pragma: no cover
    app()
