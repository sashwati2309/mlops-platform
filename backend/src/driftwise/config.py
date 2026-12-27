"""Runtime configuration for Driftwise.

Every setting can be supplied as an environment variable with the ``DRIFTWISE_`` prefix
(``DRIFTWISE_DATABASE_URL``, ``DRIFTWISE_SECRET_KEY`` ...) or in a ``.env`` file in the working
directory. Defaults target a zero-config local development setup (SQLite + a local MLflow store
under ``./.driftwise``); production deployments must set ``SECRET_KEY`` and ``ADMIN_PASSWORD``.
"""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path, PurePath
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "production", "test"]

#: Bootstrap admin (and demo users) password when none is configured outside production.
#: Documented development default; ``ENVIRONMENT=production`` refuses it.
DEV_ADMIN_PASSWORD = "driftwise"  # noqa: S105  # nosec B105


#: Minimum length of ``SECRET_KEY`` in production (HS256 wants at least 256 bits of key material).
MIN_SECRET_KEY_LENGTH = 32
#: Fragments of placeholder keys from examples and compose files; never valid in production.
_PLACEHOLDER_MARKERS = ("change-me", "changeme", "change_me", "insecure", "dev-only", "example")


def secret_key_problem(key: str) -> str | None:
    """Why ``key`` is unfit to sign production tokens, or ``None`` when it looks strong."""
    if len(key) < MIN_SECRET_KEY_LENGTH:
        return f"must be at least {MIN_SECRET_KEY_LENGTH} characters"
    lowered = key.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return "looks like a placeholder from an example file"
    if len(set(key)) < 10:
        return "is too repetitive to be random"
    return None


class ConfigurationError(RuntimeError):
    """The configuration is unsafe or inconsistent (e.g. missing secrets in production)."""


class Settings(BaseSettings):
    """Typed application settings (see ``docs/design/SPEC.md`` §4)."""

    model_config = SettingsConfigDict(
        env_prefix="DRIFTWISE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        # Fields with an env alias (object_store_console_url) stay settable by name in code.
        validate_by_name=True,
    )

    app_name: str = "Driftwise"
    environment: Environment = "development"

    database_url: str = "sqlite:///./.driftwise/app.db"
    auto_migrate: bool = Field(
        default=True,
        description="Run Alembic migrations on API/worker start-up (spec addition).",
    )

    mlflow_tracking_uri: str = "sqlite:///./.driftwise/mlflow.db"
    mlflow_registry_uri: str | None = None
    mlflow_artifact_root: str = "./.driftwise/mlartifacts"
    mlflow_ui_url: str = "http://localhost:5000"
    object_store_console_url: str = Field(
        default="http://localhost:9001/rustfs/console/",
        # ``DRIFTWISE_MINIO_CONSOLE_URL`` is the pre-1.0 name, still read as a deprecated alias.
        validation_alias=AliasChoices(
            "DRIFTWISE_OBJECT_STORE_CONSOLE_URL", "DRIFTWISE_MINIO_CONSOLE_URL"
        ),
        description="Object storage (S3) web console link shown in the console's System page.",
    )

    public_url: str = Field(
        default="",
        description="Address of the web console, used for links in alerts (empty = no links).",
    )

    features: str = Field(
        default="",
        description="Fixes optional parts on or off, e.g. ``mcp=off,live=on``. The rest is "
        "chosen by an admin in the console.",
    )

    notebook_url: str = Field(
        default="",
        description="Address of the optional JupyterLab workspace (compose profile "
        "``notebooks``). The console links to it while the feature ``notebooks`` is on; empty = "
        "no link. Without a token: everyone who can sign in would see it.",
    )

    data_dir: Path = Path("./.driftwise/data")

    secret_key: str | None = None
    access_token_expire_minutes: int = Field(default=720, ge=1)

    admin_email: str = "admin@driftwise.dev"
    admin_password: str | None = None

    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    run_worker_in_process: bool = False
    worker_poll_seconds: float = Field(default=2.0, gt=0)
    scheduler_tick_seconds: float = Field(default=30.0, gt=0)
    model_cache_ttl_seconds: float = Field(default=15.0, ge=0)
    model_refresh_wait_seconds: float = Field(
        default=1.0,
        ge=0,
        description="How long a request waits for a champion re-check before serving the "
        "cached model (the check continues in the background; spec addition, P6-02).",
    )

    demo_mode: bool = False
    log_level: str = "INFO"
    log_json: bool = False

    max_upload_mb: int = Field(default=50, ge=1, description="Largest accepted CSV upload.")
    max_request_mb: int = Field(
        default=10, ge=1, description="Largest accepted request body (uploads use MAX_UPLOAD_MB)."
    )

    shadow_workers: int = Field(
        default=2,
        ge=1,
        le=16,
        description="Background threads per API process that score shadow tests.",
    )
    shadow_queue_size: int = Field(
        default=200,
        ge=1,
        description="Sampled requests waiting for a shadow scorer; more are dropped and counted.",
    )
    shadow_refresh_seconds: float = Field(
        default=5.0,
        gt=0,
        description="How often a process re-reads which shadow tests run (started elsewhere).",
    )

    batch_retention_days: int = Field(
        default=7, ge=1, description="Days until the files of batch predictions are deleted."
    )

    encryption_key: str | None = Field(
        default=None,
        description="Key that encrypts stored secrets such as AI provider keys (any long random "
        "string). Without it they are encrypted with a key derived from SECRET_KEY.",
    )
    encryption_old_keys: str = Field(
        default="",
        description="Comma-separated earlier encryption keys, still accepted for reading while "
        "`driftwise rotate-secrets` re-encrypts with the current one.",
    )
    ai_timeout_seconds: float = Field(
        default=60.0, gt=0, le=600, description="Longest wait for one answer of the AI provider."
    )

    demo_story_cooldown_seconds: int = Field(
        default=300,
        ge=0,
        description="Seconds between two demo stories (Simulate drift) for the same model. "
        "0 disables the wait.",
    )

    login_max_attempts: int = Field(
        default=5,
        ge=0,
        description="Failed logins per e-mail and client IP within the window before a "
        "temporary lock-out (429). 0 disables the limit.",
    )
    login_window_seconds: int = Field(
        default=300, ge=1, description="Sliding window (and lock-out length) for failed logins."
    )

    @field_validator("features")
    @classmethod
    def _known_features(cls, value: str) -> str:
        from driftwise.services.features import parse_overrides  # avoids an import cycle

        parse_overrides(value)
        return value

    @field_validator("notebook_url")
    @classmethod
    def _plain_notebook_url(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        from urllib.parse import urlsplit

        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("DRIFTWISE_NOTEBOOK_URL must be an http:// or https:// address")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError(
                "DRIFTWISE_NOTEBOOK_URL must not contain a token, password, query or fragment: "
                "everyone who can sign in to the console would see it"
            )
        return value.rstrip("/")

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        return value.upper()

    @field_validator(
        "mlflow_registry_uri", "secret_key", "admin_password", "encryption_key", mode="before"
    )
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def _resolve_defaults(self) -> Settings:
        if self.environment == "production":
            missing = [
                name
                for name, value in (
                    ("DRIFTWISE_SECRET_KEY", self.secret_key),
                    ("DRIFTWISE_ADMIN_PASSWORD", self.admin_password),
                )
                if not value
            ]
            if missing:
                raise ConfigurationError(
                    "Refusing to start in production without " + " and ".join(missing)
                )
            if self.admin_password == DEV_ADMIN_PASSWORD:
                raise ConfigurationError(
                    "DRIFTWISE_ADMIN_PASSWORD must not be the development default in production"
                )
            if len(self.admin_password or "") < 8:
                raise ConfigurationError(
                    "DRIFTWISE_ADMIN_PASSWORD must be at least 8 characters in production"
                )
            problem = secret_key_problem(self.secret_key or "")
            if problem:
                raise ConfigurationError(
                    f"DRIFTWISE_SECRET_KEY {problem}. Generate one with: "
                    'python -c "import secrets; print(secrets.token_urlsafe(48))"'
                )
            if self.encryption_key and (problem := secret_key_problem(self.encryption_key)):
                raise ConfigurationError(f"DRIFTWISE_ENCRYPTION_KEY {problem}")
            if "*" in self.cors_origin_list:
                raise ConfigurationError(
                    "DRIFTWISE_CORS_ORIGINS must list explicit origins in production, not '*'"
                )
        if not self.secret_key:
            # Random per process: tokens do not survive a restart, which is fine for dev.
            self.secret_key = secrets.token_urlsafe(48)
        if not self.admin_password:
            self.admin_password = DEV_ADMIN_PASSWORD
        return self

    # ------------------------------------------------------------------ derived values
    @property
    def registry_uri(self) -> str:
        """MLflow model registry URI (defaults to the tracking URI)."""
        return self.mlflow_registry_uri or self.mlflow_tracking_uri

    @property
    def cors_origin_list(self) -> list[str]:
        """``CORS_ORIGINS`` split into a list, blanks removed."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def jwt_secret(self) -> str:
        """The signing key (always set after validation)."""
        if self.secret_key is None:  # pragma: no cover - the model validator always fills it
            raise ConfigurationError("SECRET_KEY is not set")
        return self.secret_key

    @property
    def bootstrap_password(self) -> str:
        """Password for the bootstrap admin (always set after validation)."""
        if self.admin_password is None:  # pragma: no cover - the model validator always fills it
            raise ConfigurationError("ADMIN_PASSWORD is not set")
        return self.admin_password

    def ensure_local_dirs(self) -> None:
        """Create the local directories implied by SQLite / file-store URLs and ``DATA_DIR``."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for url in (self.database_url, self.mlflow_tracking_uri, self.registry_uri):
            path = sqlite_path(url)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        if is_local_store(self.mlflow_tracking_uri):
            Path(self.mlflow_artifact_root).mkdir(parents=True, exist_ok=True)


def sqlite_url(path: PurePath | str) -> str:
    """A SQLAlchemy ``sqlite:///`` URL for ``path`` on any OS.

    Uses forward slashes (``as_posix``), which SQLAlchemy and SQLite accept everywhere:
    ``C:\\Users\\me\\app.db`` becomes ``sqlite:///C:/Users/me/app.db`` and ``/var/app.db``
    becomes ``sqlite:////var/app.db``. UNC paths (``\\\\server\\share``) are not supported.
    """
    pure = path if isinstance(path, PurePath) else Path(path)
    return "sqlite:///" + pure.as_posix()


def sqlite_path(url: str) -> Path | None:
    """Return the file path of a ``sqlite:///`` URL, or ``None`` for in-memory/non-SQLite URLs.

    Windows URLs keep their drive letter (``sqlite:///C:/x/app.db`` and the backslash form
    ``sqlite:///C:\\x\\app.db`` both give ``C:\\x\\app.db`` on Windows).
    """
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return None
    raw = url[len(prefix) :].split("?", 1)[0]
    if not raw or raw == ":memory:":
        return None
    return Path(raw)


def is_local_store(uri: str) -> bool:
    """True when an MLflow URI points at a local SQLite database or file store."""
    return uri.startswith(("sqlite:", "file:")) or "://" not in uri


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton (tests pass explicit ``Settings`` objects instead)."""
    return Settings()
