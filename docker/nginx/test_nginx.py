"""Tests for the web container's nginx configuration. They need Docker.

``docker/nginx/`` is rendered by the real nginx image, exactly as in the web container. A second
nginx container stands in for the API and echoes the request it receives, so the tests see what
the API would see. Everything runs in a private Docker network without published ports.

    pytest -q docker/nginx
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

NGINX_DIR = Path(__file__).resolve().parent
DOCKERFILE = NGINX_DIR.parent / "frontend.Dockerfile"
PREFIX = "driftwise-nginx-test"
#: TEST-NET-3 (RFC 5737): clients get documentation addresses that count as public.
SUBNET = "203.0.113.0/24"
CLIENT = "203.0.113.50"

ECHO = ",".join(
    [
        '"echo":true',
        '"uri":"$request_uri"',
        '"forwarded_for":"$http_x_forwarded_for"',
        '"proto":"$http_x_forwarded_proto"',
    ]
)
ECHO_CONF = f"""
server {{
    listen 8000;
    client_max_body_size 0;
    location / {{
        default_type application/json;
        return 200 '{{{ECHO}}}';
    }}
}}
"""


def _image() -> str:
    version = re.search(r"^ARG NGINX_VERSION=(\S+)$", DOCKERFILE.read_text("utf-8"), re.MULTILINE)
    assert version, "NGINX_VERSION not found in frontend.Dockerfile"
    return f"nginxinc/nginx-unprivileged:{version.group(1)}-alpine"


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(  # noqa: S603
        ["docker", *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise AssertionError(f"docker {' '.join(args)}\n{result.stdout}{result.stderr}")
    return result


class Stack:
    """An echo upstream, a client and any number of web containers in one network."""

    def __init__(self, tmp: Path) -> None:
        self.id = f"{PREFIX}-{uuid.uuid4().hex[:8]}"
        self.image = _image()
        self.containers: list[str] = []
        docker("network", "create", "--subnet", SUBNET, self.id)
        echo_conf = tmp / "echo.conf"
        echo_conf.write_text(ECHO_CONF, encoding="utf-8")
        self.run("api", "-v", f"{echo_conf}:/etc/nginx/conf.d/default.conf:ro")
        self.run("client", "--ip", CLIENT, "--entrypoint", "sleep", command=["infinity"])

    def run(self, name: str, *options: str, command: list[str] | None = None) -> str:
        container = f"{self.id}-{name}"
        self.containers.append(container)
        network = ["--network", self.id, "--network-alias", name]
        docker("run", "-d", "--name", container, *network, *options, self.image, *(command or []))
        return container

    def web(self, name: str, **env: str) -> str:
        """Start a web container; returns its host name."""
        container = self.run(name, *web_options(**env))
        for _ in range(50):
            if self.curl(f"http://{name}:8080/web-healthz").status == 200:
                return name
            time.sleep(0.2)
        raise AssertionError(f"{name} did not start:\n{docker('logs', container).stderr}")

    def curl(self, url: str, *args: str) -> Response:
        fmt = "\n%{http_code} %{content_type}"
        curl = ["curl", "-s", "--path-as-is", "--max-time", "20", "-w", fmt, *args, url]
        out = docker("exec", f"{self.id}-client", *curl, check=False).stdout
        body, _, trailer = out.rpartition("\n")
        status, _, content_type = trailer.partition(" ")
        return Response(int(status or 0), content_type, body)

    def close(self) -> None:
        docker("rm", "-f", "-v", *self.containers, check=False)
        docker("network", "rm", self.id, check=False)


def web_options(**env: str) -> list[str]:
    """``docker run`` options that configure the nginx image like docker/frontend.Dockerfile."""
    settings = {
        "DRIFTWISE_API_UPSTREAM": "api:8000",
        "DRIFTWISE_MAX_UPLOAD_MB": "50",
        "DRIFTWISE_CSP": "default-src 'self'",
        "NGINX_ENTRYPOINT_LOCAL_RESOLVERS": "1",
        **env,
    }
    options = [f"-v={NGINX_DIR / 'templates'}:/etc/nginx/templates:ro"]
    for script in sorted((NGINX_DIR / "entrypoint.d").iterdir()):
        options.append(f"-v={script}:/docker-entrypoint.d/{script.name}:ro")
    return options + [f"-e={key}={value}" for key, value in settings.items()]


class Response:
    def __init__(self, status: int, content_type: str, body: str) -> None:
        self.status, self.content_type, self.body = status, content_type, body

    def json(self) -> Any:
        return json.loads(self.body)

    @property
    def from_api(self) -> bool:
        return self.body.startswith('{"echo":true')


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    if shutil.which("docker") is None or docker("info", check=False).returncode != 0:
        pytest.skip("Docker is not available")
    stack = Stack(tmp_path_factory.mktemp("nginx"))
    try:
        yield stack
    finally:
        stack.close()


@pytest.fixture(scope="module")
def web(stack: Stack) -> str:
    """The web container with its default settings."""
    return stack.web("web")


@pytest.fixture(scope="module")
def small(stack: Stack) -> str:
    """A web container that takes uploads of up to 2 MB."""
    return stack.web("small-uploads", DRIFTWISE_MAX_UPLOAD_MB="2")


# ------------------------------------------------------------------------------- routing
@pytest.mark.parametrize("path", ["/api/v1/models?limit=5", "/api/docs", "/healthz"])
def test_api_paths_are_proxied_unchanged(stack: Stack, web: str, path: str) -> None:
    response = stack.curl(f"http://{web}:8080{path}")
    assert response.status == 200
    assert response.json()["uri"] == path


@pytest.mark.parametrize(
    "path",
    [
        "/metrics",
        "/metrics?format=text",
        "//metrics",
        "/%6detrics",
        "/api/../metrics",
        "/api/%2e%2e/metrics",
        "/healthz/../metrics",
        "/readyz",
        "/api/../readyz",
    ],
)
def test_operational_endpoints_are_not_public(stack: Stack, web: str, path: str) -> None:
    response = stack.curl(f"http://{web}:8080{path}")
    assert response.status == 404
    assert not response.from_api


@pytest.mark.parametrize("path", ["/metrics/", "/readyz/", "/healthz/", "/apis/x"])
def test_lookalike_paths_do_not_reach_the_api(stack: Stack, web: str, path: str) -> None:
    assert not stack.curl(f"http://{web}:8080{path}").from_api


def test_other_paths_get_the_single_page_app(stack: Stack, web: str) -> None:
    response = stack.curl(f"http://{web}:8080/models/iris-classifier")
    assert response.status == 200
    assert response.content_type == "text/html"


# ---------------------------------------------------------------------- client addresses
BROWSER = "198.51.100.7"


def forwarded(address: str, proto: str = "https") -> list[str]:
    return ["-H", f"X-Forwarded-For: {address}", "-H", f"X-Forwarded-Proto: {proto}"]


def test_clients_cannot_forge_their_address(stack: Stack, web: str) -> None:
    seen = stack.curl(f"http://{web}:8080/api/x", *forwarded(BROWSER)).json()
    assert seen["forwarded_for"] == CLIENT


def test_a_trusted_proxy_reports_the_browser(stack: Stack) -> None:
    # The client container plays the reverse proxy here.
    web = stack.web("proxied", DRIFTWISE_TRUSTED_PROXIES=f"10.0.0.0/8, {CLIENT}")
    url = f"http://{web}:8080/api/x"
    seen = stack.curl(url, *forwarded(BROWSER)).json()
    assert (seen["forwarded_for"], seen["proto"]) == (BROWSER, "https")

    # A proxy that appends to a header forged by the browser: only its own entry counts.
    assert stack.curl(url, *forwarded(f"192.0.2.1, {BROWSER}")).json()["forwarded_for"] == BROWSER
    assert stack.curl(url).json()["forwarded_for"] == CLIENT


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("other-proxy", "10.0.0.0/8,fc00::/7"),
        ("any", "*"),
        ("host-name", "caddy"),
        ("injection", "10.0.0.0/8; include /etc/passwd"),
    ],
)
def test_only_listed_proxies_are_believed(stack: Stack, name: str, value: str) -> None:
    """Invalid entries are reported and ignored: they never widen the trust."""
    web = stack.web(name, DRIFTWISE_TRUSTED_PROXIES=value)
    seen = stack.curl(f"http://{web}:8080/api/x", *forwarded(BROWSER)).json()
    assert seen["forwarded_for"] == CLIENT


# --------------------------------------------------------------------------- body limits
def post(stack: Stack, web: str, size: int, *args: str) -> Response:
    """Send ``size`` zero bytes from the client container."""
    path = f"/tmp/{size}.bin"  # noqa: S108 - inside the container
    docker("exec", f"{stack.id}-client", "truncate", "-s", str(size), path)
    return stack.curl(f"http://{web}:8080/api/v1/datasets", "--data-binary", f"@{path}", *args)


@pytest.mark.parametrize("args", [[], ["-H", "Transfer-Encoding: chunked"]])
def test_body_limit_follows_the_upload_limit(stack: Stack, small: str, args: list[str]) -> None:
    mib = 1024 * 1024
    assert post(stack, small, 3 * mib, *args).from_api
    refused = post(stack, small, 3 * mib + 1, *args)
    assert refused.status == 413
    assert not refused.from_api


@pytest.mark.parametrize("value", ["", "50m", "-1"])
def test_default_body_limit_fits_the_largest_default_upload(stack: Stack, value: str) -> None:
    """An invalid limit falls back to the default instead of breaking uploads."""
    web = stack.web(f"limit{value}", DRIFTWISE_MAX_UPLOAD_MB=value)
    assert post(stack, web, 51 * 1024 * 1024).from_api


# ------------------------------------------------------------------------------- headers
def test_pages_carry_the_security_headers(stack: Stack, web: str) -> None:
    page = stack.curl(f"http://{web}:8080/", "-I").body.lower()
    assert "content-security-policy: default-src 'self'" in page
    assert "x-content-type-options: nosniff" in page
    assert "\nserver: nginx\n" in page  # no version
