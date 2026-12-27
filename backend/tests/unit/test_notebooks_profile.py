"""The optional JupyterLab workspace (X-06): example notebooks, image start script, compose profile.

The image itself is built by the end-to-end run; these checks need no Docker build.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))
COMPOSE = REPO / "docker-compose.yml"


def test_there_are_three_examples() -> None:
    assert [p.name for p in NOTEBOOKS] == [
        "01-explore-a-drift-report.ipynb",
        "02-try-a-model-and-log-it.ipynb",
        "03-call-the-api.ipynb",
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_a_notebook_is_valid_and_carries_no_outputs(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert (nb["nbformat"], nb["nbformat_minor"]) == (4, 5)
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids)), "cell ids must be unique"
    assert nb["cells"][0]["cell_type"] == "markdown"
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code")
        assert isinstance(c["source"], list)
        if c["cell_type"] == "code":
            # Outputs could hold data or keys of whoever ran it last.
            assert c["outputs"] == [], c["id"]
            assert c["execution_count"] is None, c["id"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_code_cell_compiles(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            source = "".join(c["source"])
            assert not source.lstrip().startswith(("%", "!")), "no IPython magics: plain Python"
            compile(source, f"{path.name}#{c['id']}", "exec")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_key_or_token_is_written_into_a_notebook(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"dw_[A-Za-z0-9]{8,}", text), "an API key in a notebook"
    assert "token=" not in text


def test_the_examples_only_use_what_the_image_installs() -> None:
    allowed = {
        "driftwise_client",
        "getpass",
        "matplotlib",
        "mlflow",
        "numpy",
        "os",
        "pandas",
        "sklearn",
    }
    used: set[str] = set()
    for path in NOTEBOOKS:
        nb = json.loads(path.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse("".join(c["source"]))):
                if isinstance(node, ast.Import):
                    used |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    used.add(node.module.split(".")[0])
    assert used <= allowed, used - allowed
    wanted = (REPO / "docker" / "notebooks" / "requirements.in").read_text(encoding="utf-8")
    for package in ("jupyterlab", "mlflow", "scikit-learn", "pandas", "matplotlib"):
        assert re.search(rf"^{package}\b", wanted, flags=re.M), package


# ---------------------------------------------------------------------------------- lock file
def _pins(path: Path) -> dict[str, set[str]]:
    """``name -> versions`` of a uv lock (a universal lock may pin one name per marker)."""
    pins: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if found := re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", line):
            pins.setdefault(found[1].lower(), set()).add(found[2])
    return pins


def test_the_image_installs_from_its_own_lock() -> None:
    lock = REPO / "docker" / "notebooks" / "requirements.lock"
    header = lock.read_text(encoding="utf-8").splitlines()[1]
    # The command that refreshes it is in the file itself (and in backend/README.md).
    assert "uv pip compile docker/notebooks/requirements.in clients/python/pyproject.toml" in header
    assert "-c backend/requirements.lock" in header
    pins = _pins(lock)
    for package in ("jupyterlab", "mlflow", "scikit-learn", "pandas", "matplotlib", "httpx"):
        assert len(pins.get(package, ())) == 1, package
    # Everything the platform also runs gets the platform's version.
    platform = _pins(REPO / "backend" / "requirements.lock")
    differ = {n: v for n, v in pins.items() if n in platform and not v <= platform[n]}
    assert not differ, differ
    dockerfile = (REPO / "docker" / "notebooks.Dockerfile").read_text(encoding="utf-8")
    copied = [line for line in dockerfile.splitlines() if line.startswith("COPY")]
    assert "COPY docker/notebooks/requirements.in docker/notebooks/requirements.lock ./" in copied
    assert "--constraint requirements.lock" in dockerfile
    assert not any("backend/requirements.lock" in line for line in copied), copied


# ------------------------------------------------------------------------------- start script
def _start_module() -> ModuleType:
    path = REPO / "docker" / "notebooks" / "start.py"
    spec = importlib.util.spec_from_file_location("notebooks_start", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _token(args: list[str]) -> str:
    found = [a.split("=", 1)[1] for a in args if a.startswith("--IdentityProvider.token=")]
    assert len(found) == 1, args
    return found[0]


def test_it_never_starts_without_a_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    start = _start_module()
    monkeypatch.delenv("DRIFTWISE_NOTEBOOK_PASSWORD", raising=False)
    monkeypatch.setenv("DRIFTWISE_NOTEBOOK_TOKEN", "  ")
    first, second = _token(start.arguments()), _token(start.arguments())
    assert len(first) >= 32
    assert first != second
    assert f"lab?token={second}" in capsys.readouterr().out

    monkeypatch.setenv("DRIFTWISE_NOTEBOOK_TOKEN", "chosen-token")
    args = start.arguments()
    assert _token(args) == "chosen-token"
    assert "--ip=0.0.0.0" in args
    assert "--port=8888" in args
    assert not any("allow_remote_access" in a or "disable_check_xsrf" in a for a in args)


def test_extra_host_names_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    start = _start_module()
    monkeypatch.setenv("DRIFTWISE_NOTEBOOK_TOKEN", "t")
    monkeypatch.setenv("DRIFTWISE_NOTEBOOK_HOSTNAMES", "notebooks.example.com, ,lab.example.com")
    args = start.arguments()
    assert (
        "--ServerApp.local_hostnames=['localhost', 'notebooks.example.com', 'lab.example.com']"
        in args
    )


def test_a_password_replaces_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jupyter_server", reason="needs jupyter_server (only in the image)")
    start = _start_module()
    monkeypatch.setenv("DRIFTWISE_NOTEBOOK_PASSWORD", "a long password")
    monkeypatch.delenv("DRIFTWISE_NOTEBOOK_TOKEN", raising=False)
    args = start.arguments()
    hashed = [a for a in args if a.startswith("--PasswordIdentityProvider.hashed_password=")]
    assert hashed
    assert "a long password" not in " ".join(args)
    assert _token(args) == ""


def test_the_examples_are_copied_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = _start_module()
    examples = tmp_path / "examples-in-image"
    examples.mkdir()
    (examples / "a.ipynb").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(start, "EXAMPLES", examples)
    monkeypatch.setattr(start, "WORK", tmp_path / "work")
    (tmp_path / "work").mkdir()
    start.copy_examples()
    copied = tmp_path / "work" / "examples" / "a.ipynb"
    copied.write_text('{"mine": true}', encoding="utf-8")
    start.copy_examples()  # a later start keeps the user's changes
    assert copied.read_text(encoding="utf-8") == '{"mine": true}'


# ----------------------------------------------------------------------------- compose profile
def _service(text: str, name: str) -> str:
    block = re.search(rf"^  {name}:\n(.*?)(?=^  \S|^\S)", text, flags=re.M | re.S)
    assert block, f"service {name} not found"
    return block.group(1)


def test_the_profile_is_optional_private_and_holds_no_platform_secret() -> None:
    text = _service(COMPOSE.read_text(encoding="utf-8"), "notebooks")
    service = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert 'profiles: ["notebooks"]' in service
    assert "${DRIFTWISE_NOTEBOOK_BIND_ADDRESS:-127.0.0.1}:" in service
    assert "DRIFTWISE_BIND_ADDRESS" not in service.replace("DRIFTWISE_NOTEBOOK_BIND_ADDRESS", "")
    assert 'cap_drop: ["ALL"]' in service
    for secret in ("DATABASE_URL", "POSTGRES", "AWS_SECRET", "SECRET_KEY", "ADMIN_PASSWORD"):
        assert secret not in service, secret
    assert "*backend" not in service


def _compose(*args: str) -> Any:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker CLI not installed")
    result = subprocess.run(
        [docker, "compose", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0 and "is not a docker command" in result.stderr:
        pytest.skip("docker compose v2 not installed")
    assert result.returncode == 0, result.stderr
    return result


def test_compose_accepts_the_profile() -> None:
    """``docker compose config`` reads the file only: it pulls and builds nothing."""
    out = _compose("--profile", "notebooks", "config", "--format", "json").stdout
    config = json.loads(out)
    notebooks = config["services"]["notebooks"]
    assert notebooks["ports"][0]["host_ip"] == "127.0.0.1"
    assert notebooks["ports"][0]["published"] == "8888"
    assert "notebooks" not in json.loads(_compose("config", "--format", "json").stdout)["services"]
