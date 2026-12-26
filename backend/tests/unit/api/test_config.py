"""Settings: defaults, env parsing and production safety checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from driftwise.config import (
    DEV_ADMIN_PASSWORD,
    ConfigurationError,
    Settings,
    get_settings,
    is_local_store,
    sqlite_path,
)


def make(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]


def test_defaults_target_local_development(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(__import__("os").environ):
        if key.startswith("DRIFTWISE_"):
            monkeypatch.delenv(key)
    s = make()
    assert s.app_name == "Driftwise"
    assert s.environment == "development"
    assert s.database_url == "sqlite:///./.driftwise/app.db"
    assert s.registry_uri == s.mlflow_tracking_uri
    assert s.access_token_expire_minutes == 720
    assert s.admin_password == DEV_ADMIN_PASSWORD
    assert s.secret_key
    assert len(s.secret_key) >= 32
    assert s.cors_origin_list == ["http://localhost:5173", "http://localhost:3000"]
    assert not s.is_production


def test_random_secret_is_per_process_instance() -> None:
    assert make().secret_key != make().secret_key


def test_env_prefix_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRIFTWISE_APP_NAME", "Acme ML")
    monkeypatch.setenv("DRIFTWISE_LOG_LEVEL", "debug")
    monkeypatch.setenv("DRIFTWISE_CORS_ORIGINS", "https://a.example, ,https://b.example")
    monkeypatch.setenv("DRIFTWISE_MLFLOW_REGISTRY_URI", "")
    s = make()
    assert s.app_name == "Acme ML"
    assert s.log_level == "DEBUG"
    assert s.cors_origin_list == ["https://a.example", "https://b.example"]
    assert s.mlflow_registry_uri is None


def test_object_store_console_url_reads_new_and_deprecated_env_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DRIFTWISE_OBJECT_STORE_CONSOLE_URL", raising=False)
    monkeypatch.delenv("DRIFTWISE_MINIO_CONSOLE_URL", raising=False)
    assert make().object_store_console_url == "http://localhost:9001/rustfs/console/"
    # Pre-1.0 name: still honoured so existing .env files keep working.
    monkeypatch.setenv("DRIFTWISE_MINIO_CONSOLE_URL", "https://old.example/console")
    assert make().object_store_console_url == "https://old.example/console"
    # The new name wins when both are set.
    monkeypatch.setenv("DRIFTWISE_OBJECT_STORE_CONSOLE_URL", "https://s3.example/console")
    assert make().object_store_console_url == "https://s3.example/console"
    # Unprefixed names are not read, and the field stays settable by name in code.
    monkeypatch.delenv("DRIFTWISE_OBJECT_STORE_CONSOLE_URL")
    monkeypatch.delenv("DRIFTWISE_MINIO_CONSOLE_URL")
    monkeypatch.setenv("OBJECT_STORE_CONSOLE_URL", "https://wrong.example")
    assert make().object_store_console_url == "http://localhost:9001/rustfs/console/"
    assert make(object_store_console_url="https://kw.example").object_store_console_url == (
        "https://kw.example"
    )


def test_production_requires_secrets() -> None:
    with pytest.raises(ConfigurationError, match="DRIFTWISE_SECRET_KEY and DRIFTWISE_ADMIN"):
        make(environment="production")
    with pytest.raises(ConfigurationError, match="ADMIN_PASSWORD"):
        make(environment="production", secret_key=STRONG_KEY)


def test_production_rejects_dev_password() -> None:
    with pytest.raises(ConfigurationError, match="development default"):
        make(environment="production", secret_key=STRONG_KEY, admin_password=DEV_ADMIN_PASSWORD)


STRONG_KEY = "q3VhQ8w-Z0pX_7mLr2TzN9bKcYf4Ej1uGsHd6oWa"


def test_production_with_secrets_is_accepted() -> None:
    s = make(environment="production", secret_key=STRONG_KEY, admin_password="a-strong-one")
    assert s.is_production
    assert s.jwt_secret == STRONG_KEY
    assert s.bootstrap_password == "a-strong-one"


@pytest.mark.parametrize(
    ("secret", "reason"),
    [
        ("tooShort-9f8e7d6c5b4a", "at least 32"),
        ("s" * 40, "too repetitive"),
        ("dev-only-insecure-secret-key-change-me-0123456789abcdef", "placeholder"),
        ("please-CHANGEME-0123456789abcdefghijklmnop", "placeholder"),
    ],
)
def test_production_rejects_weak_secret_keys(secret: str, reason: str) -> None:
    with pytest.raises(ConfigurationError, match=reason):
        make(environment="production", secret_key=secret, admin_password="a-strong-one")


def test_weak_secret_keys_are_fine_outside_production() -> None:
    assert make(secret_key="short").jwt_secret == "short"


def test_production_rejects_short_admin_password() -> None:
    with pytest.raises(ConfigurationError, match="at least 8"):
        make(environment="production", secret_key=STRONG_KEY, admin_password="short")


@pytest.mark.parametrize("origins", ["*", "https://app.example,*"])
def test_production_rejects_wildcard_cors(origins: str) -> None:
    with pytest.raises(ConfigurationError, match="CORS"):
        make(
            environment="production",
            secret_key=STRONG_KEY,
            admin_password="a-strong-one",
            cors_origins=origins,
        )


def test_ensure_local_dirs(tmp_path: Path) -> None:
    s = make(
        database_url=f"sqlite:///{(tmp_path / 'a' / 'app.db').as_posix()}",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'b' / 'mlflow.db').as_posix()}",
        mlflow_artifact_root=str(tmp_path / "art"),
        data_dir=tmp_path / "data",
    )
    s.ensure_local_dirs()
    for name in ("a", "b", "art", "data"):
        assert (tmp_path / name).is_dir()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("sqlite:///./x/app.db", Path("./x/app.db")),
        ("sqlite:////abs/app.db?mode=rw", Path("/abs/app.db")),
        ("sqlite://", None),
        ("sqlite:///:memory:", None),
        ("postgresql+psycopg://u:p@h/db", None),
    ],
)
def test_sqlite_path(url: str, expected: Path | None) -> None:
    assert sqlite_path(url) == expected


def test_is_local_store() -> None:
    assert is_local_store("sqlite:///x.db")
    assert is_local_store("file:///tmp/mlruns")
    assert is_local_store("./mlruns")
    assert not is_local_store("http://mlflow:5000")


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()
