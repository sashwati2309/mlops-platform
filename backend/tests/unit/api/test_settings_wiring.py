"""Every backend setting must reach the containers and the configuration reference.

A setting that ``docker-compose.yml`` does not pass on is silently ignored when it is set in
``.env``, which is how most people run Driftwise.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from driftwise.config import Settings

REPO = Path(__file__).resolve().parents[4]

#: Settings compose leaves out on purpose, with the reason.
NOT_IN_COMPOSE = {
    "auto_migrate": "the containers always migrate on start-up",
    "mlflow_artifact_root": "only used with a local SQLite tracking store",
}


def _env_name(field: str) -> str:
    return f"DRIFTWISE_{field.upper()}"


@pytest.fixture(scope="module")
def backend_env() -> dict[str, str]:
    """The ``x-backend-env`` block of docker-compose.yml: variable name to raw value."""
    text = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
    block = re.search(r"^x-backend-env:.*?\n(.*?)(?=^\S)", text, flags=re.M | re.S)
    assert block, "x-backend-env not found in docker-compose.yml"
    return dict(re.findall(r"^  (\w+): *(.*)$", block.group(1), flags=re.M))


@pytest.mark.parametrize("field", sorted(set(Settings.model_fields) - set(NOT_IN_COMPOSE)))
def test_compose_passes_the_setting(field: str, backend_env: dict[str, str]) -> None:
    assert _env_name(field) in backend_env, f"{_env_name(field)} set in .env would be ignored"


@pytest.mark.parametrize(
    "field",
    [
        "batch_retention_days",
        "demo_story_cooldown_seconds",
        "login_max_attempts",
        "login_window_seconds",
        "max_request_mb",
        "max_upload_mb",
        "model_cache_ttl_seconds",
        "model_refresh_wait_seconds",
        "scheduler_tick_seconds",
        "shadow_queue_size",
        "shadow_refresh_seconds",
        "shadow_workers",
        "worker_poll_seconds",
    ],
)
def test_compose_default_matches_the_code(field: str, backend_env: dict[str, str]) -> None:
    name = _env_name(field)
    value = re.fullmatch(rf"\$\{{{name}:-(.+)\}}", backend_env[name])
    assert value, f"{name} should be ${{{name}:-<default>}}, got {backend_env[name]}"
    assert float(value.group(1)) == float(Settings.model_fields[field].default)


@pytest.mark.parametrize("field", sorted(Settings.model_fields))
def test_the_setting_is_documented(field: str) -> None:
    reference = (REPO / "docs" / "configuration.md").read_text(encoding="utf-8")
    assert f"| `{_env_name(field)}` |" in reference
