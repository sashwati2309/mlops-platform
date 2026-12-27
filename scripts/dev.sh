#!/usr/bin/env bash
# Driftwise developer commands for macOS and Linux (Windows: scripts/dev.ps1).
#
# Usage: scripts/dev.sh <command> [options]
#
# Docker stack
#   up              Build and start the full stack, wait until healthy
#   demo            Same as up, plus demo data and live simulated traffic
#   mcp             Add the MCP server for AI tools to the running stack
#   notebooks       Add the JupyterLab workspace to the running stack
#   down            Stop the stack (data is kept)
#   clean [--yes]   Stop the stack and DELETE all data volumes
#   logs [service]  Follow logs (all services, or one)
#   ps              Show service status
#   build           Build the Docker images
#   smoke [args]    Run the smoke test against the running stack
#
# Local development (no Docker)
#   setup           Create backend/.venv and install backend + frontend deps
#   dev             API with in-process worker (SQLite) + Vite dev server
#   dev-demo        Same as dev, with demo models, history and drift seeded
#   dev-mock        Frontend only, with the mock API (no backend needed)
#
# Quality
#   test            Backend, client and frontend test suites
#   test-backend    pytest with coverage
#   test-client     pytest of the Python client against the real API
#   test-frontend   vitest with coverage
#   test-infra      Validate compose files, lint scripts, test the bucket init
#   lint            ruff, ruff format --check, mypy, eslint, tsc, prettier --check
#   format          Auto-format backend and frontend code
#   doctor          Check prerequisites (docker, python, node)
#
# Environment: COMPOSE_PROJECT_NAME / COMPOSE_FILE are honoured by every
# docker command; NO_COLOR disables colours.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; CYAN=$'\033[36m'; RESET=$'\033[0m'
else
  BOLD=""; DIM=""; RED=""; GREEN=""; YELLOW=""; CYAN=""; RESET=""
fi

info()  { echo "${CYAN}▸${RESET} $*"; }
ok()    { echo "${GREEN}✔${RESET} $*"; }
warn()  { echo "${YELLOW}!${RESET} $*" >&2; }
die()   { echo "${RED}✘ $*${RESET}" >&2; exit 1; }
run()   { echo "${DIM}\$ $*${RESET}"; "$@"; }

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

# --- prerequisites ----------------------------------------------------------

PYTHON="$(command -v python3 || command -v python || true)"
VENV="$ROOT/backend/.venv"
VENV_PY="$VENV/bin/python"

need() {
  case "$1" in
    docker)
      command -v docker >/dev/null || die "Docker is not installed — https://docs.docker.com/get-docker/"
      docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is required ('docker compose', not 'docker-compose')"
      docker info >/dev/null 2>&1 || die "Docker is installed but not running — start Docker Desktop or the docker service" ;;
    python)
      [[ -n "$PYTHON" ]] || die "Python 3.11+ is required — https://www.python.org/downloads/"
      "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
        || die "Python 3.11+ is required (found $("$PYTHON" --version 2>&1))" ;;
    node)
      command -v node >/dev/null || die "Node.js 22 is required — https://nodejs.org/"
      command -v npm >/dev/null || die "npm is required (it ships with Node.js)"
      local major; major="$(node -p 'process.versions.node.split(".")[0]')"
      (( major >= 20 )) || die "Node.js 20.19+ is required (22 recommended), found $(node --version)" ;;
    venv)
      [[ -x "$VENV_PY" ]] || die "backend/.venv not found — run: scripts/dev.sh setup" ;;
    node_modules)
      [[ -d "$ROOT/frontend/node_modules" ]] || die "frontend/node_modules not found — run: scripts/dev.sh setup" ;;
  esac
}

# Value of a variable for display: shell env, then .env, then the default.
env_value() {
  local name="$1" default="$2" value="${!1:-}"
  if [[ -z "$value" && -f "$ROOT/.env" ]]; then
    value="$(grep -E "^${name}=" "$ROOT/.env" | tail -n 1 | cut -d= -f2- | tr -d '"'"'"'\r' || true)"
  fi
  echo "${value:-$default}"
}

print_urls() {
  local web api mlflow objectstore
  web="$(env_value DRIFTWISE_WEB_PORT 3000)"; api="$(env_value DRIFTWISE_API_PORT 8000)"
  mlflow="$(env_value DRIFTWISE_MLFLOW_PORT 5000)"; objectstore="$(env_value DRIFTWISE_OBJECT_STORE_CONSOLE_PORT 9001)"
  objectstore="$(env_value DRIFTWISE_OBJECT_STORE_CONSOLE_URL "http://localhost:${objectstore}/rustfs/console/")"
  echo
  echo "  ${BOLD}Console${RESET}      http://localhost:${web}"
  echo "  ${BOLD}API docs${RESET}     http://localhost:${api}/api/docs"
  echo "  ${BOLD}MLflow${RESET}       http://localhost:${mlflow}"
  echo "  ${BOLD}Storage${RESET}      ${objectstore}"
  echo "  ${BOLD}Sign in${RESET}      $(env_value DRIFTWISE_ADMIN_EMAIL admin@driftwise.dev) / $(env_value DRIFTWISE_ADMIN_PASSWORD driftwise)"
  echo
}

compose() { run docker compose "$@"; }

# --- commands ---------------------------------------------------------------

cmd_doctor() {
  local failed=0
  check() {
    if (need "$1") 2>/dev/null; then ok "$2"; else warn "$2 — missing or too old"; failed=1; fi
  }
  check docker "Docker + Compose v2 (running)"
  check python "Python 3.11+ ${PYTHON:+($("$PYTHON" --version 2>&1))}"
  check node "Node.js 20.19+ $(command -v node >/dev/null && node --version)"
  if [[ -x "$VENV_PY" ]]; then ok "backend/.venv present"; else info "backend/.venv not created yet (scripts/dev.sh setup)"; fi
  if [[ -d frontend/node_modules ]]; then ok "frontend/node_modules present"; else info "frontend dependencies not installed yet (scripts/dev.sh setup)"; fi
  if [[ -f .env ]]; then ok ".env present"; else info "no .env — development defaults apply (cp .env.example .env to customise)"; fi
  return "$failed"
}

cmd_up() {
  need docker
  [[ -f .env ]] || warn "No .env file: using development defaults (insecure passwords). See docs/configuration.md."
  compose up -d --build --wait "$@"
  ok "Driftwise is up"
  print_urls
}

cmd_demo() {
  need docker
  export DRIFTWISE_DEMO_MODE=true
  compose --profile demo up -d --build --wait "$@"
  ok "Driftwise demo is up — seeding finished, the simulator keeps sending traffic"
  print_urls
}

cmd_mcp() {
  need docker
  # Only this service: the running stack may be the demo, which other settings would restart.
  [[ -n "$(docker compose ps -q api 2>/dev/null)" ]] || die "Start the stack first: scripts/dev.sh up (or demo)"
  compose --profile mcp up -d --build --wait --no-deps mcp
  ok "MCP server on http://localhost:$(env_value DRIFTWISE_MCP_PORT 8090)/mcp"
  info "Switch on 'MCP server' in Settings → Features, then see docs/user-guide.md, 'Asking an AI tool'"
}

cmd_notebooks() {
  need docker
  # Only this service, like mcp: the running stack may be the demo.
  [[ -n "$(docker compose ps -q api 2>/dev/null)" ]] || die "Start the stack first: scripts/dev.sh up (or demo)"
  compose --profile notebooks up -d --build --wait --no-deps notebooks
  local port bind token address
  port="$(env_value DRIFTWISE_NOTEBOOK_PORT 8888)"
  bind="$(env_value DRIFTWISE_NOTEBOOK_BIND_ADDRESS 127.0.0.1)"
  [[ "$bind" == "0.0.0.0" ]] && bind="127.0.0.1"
  address="http://${bind}:${port}"
  token="$(env_value DRIFTWISE_NOTEBOOK_TOKEN "")"
  if [[ -n "$(env_value DRIFTWISE_NOTEBOOK_PASSWORD "")" && -z "$token" ]]; then
    ok "JupyterLab on ${address}/lab (sign in with DRIFTWISE_NOTEBOOK_PASSWORD)"
  else
    if [[ -z "$token" ]]; then
      # start.py prints the random token; JupyterLab's own lines show it as "token=...", which
      # must not match (one or more token characters, like dev.ps1).
      token="$(docker compose logs --no-log-prefix notebooks 2>/dev/null | grep -oE 'lab\?token=[A-Za-z0-9_-]+' | tail -n 1 | cut -d= -f2 || true)"
    fi
    ok "JupyterLab on ${address}/lab${token:+?token=${token}}"
  fi
  info "Examples are in the folder 'examples'. For a link in the console, set DRIFTWISE_NOTEBOOK_URL=${address} in .env,"
  info "run 'scripts/dev.sh up' (or demo) again and switch on 'Notebooks' in Settings → Features."
}

cmd_down() { need docker; compose --profile demo --profile mcp --profile notebooks down "$@"; }

cmd_clean() {
  need docker
  local yes=0
  for arg in "$@"; do [[ "$arg" == "--yes" || "$arg" == "-y" ]] && yes=1; done
  if (( ! yes )); then
    if [[ -t 0 ]]; then
      read -r -p "${YELLOW}This deletes ALL Driftwise data (database, artifacts, datasets). Type 'yes' to continue: ${RESET}" answer
      [[ "$answer" == "yes" ]] || die "Aborted — nothing was deleted"
    else
      die "Refusing to delete volumes without confirmation: run 'scripts/dev.sh clean --yes'"
    fi
  fi
  compose --profile demo --profile mcp --profile notebooks down -v --remove-orphans
  ok "Stack stopped and all volumes deleted"
}

cmd_logs()  { need docker; compose logs -f --tail=200 "$@"; }
cmd_ps()    { need docker; compose --profile demo --profile mcp --profile notebooks ps -a "$@"; }
cmd_build() { need docker; compose build "$@"; }
cmd_smoke() { "$ROOT/scripts/smoke.sh" "$@"; }

cmd_setup() {
  need python; need node
  if [[ ! -x "$VENV_PY" ]]; then
    if command -v uv >/dev/null; then run uv venv "$VENV"; else run "$PYTHON" -m venv "$VENV"; fi
  fi
  if command -v uv >/dev/null; then
    run uv pip install --python "$VENV_PY" -c backend/requirements-dev.lock -e "backend[dev]" -e "clients/python[mcp]"
  else
    run "$VENV_PY" -m pip install --upgrade pip
    run "$VENV_PY" -m pip install -c backend/requirements-dev.lock -e "backend[dev]" -e "clients/python[mcp]"
  fi
  (cd frontend && run npm ci)
  ok "Setup complete — next: scripts/dev.sh dev"
}

# cmd_dev [--demo] — `driftwise dev` (API + in-process worker) plus the Vite dev server.
cmd_dev() {
  need venv; need node_modules
  mkdir -p "$ROOT/.driftwise"
  local api_args=(dev)
  if [[ "${1:-}" == "--demo" ]]; then
    api_args+=(--demo)
    info "Seeding demo data first (≈ 15 s the first time, skipped once seeded)"
  fi
  info "API + in-process worker on http://localhost:8000 (SQLite under .driftwise/)"
  info "Console with hot reload on http://localhost:5173 — Ctrl+C stops both"
  "$VENV/bin/driftwise" "${api_args[@]}" &
  local api_pid=$!
  # shellcheck disable=SC2064  # expand api_pid now
  trap "kill $api_pid 2>/dev/null || true; wait $api_pid 2>/dev/null || true" EXIT INT TERM
  (cd frontend && npm run dev)
}

cmd_dev_mock() {
  need node_modules
  info "Console with the mock API on http://localhost:5173 (no backend needed)"
  cd frontend && exec npm run dev:mock
}

cmd_test_backend() {
  need venv
  (cd backend && run "$VENV_PY" -m pytest --cov --cov-report=term-missing --cov-report=xml "$@")
}

cmd_test_client() {
  need venv
  "$VENV_PY" -c 'import driftwise_client, mcp' 2>/dev/null \
    || die "The Python client is not installed in backend/.venv — run: scripts/dev.sh setup"
  (cd clients/python && run "$VENV_PY" -m pytest "$@")
}

cmd_test_frontend() {
  need node_modules
  (cd frontend && run npm run test:coverage -- "$@")
}

cmd_test() { cmd_test_backend; cmd_test_client; cmd_test_frontend; ok "All test suites passed"; }

cmd_test_infra() {
  need docker
  run docker compose config -q
  run docker compose --profile demo config -q
  run docker compose --profile mcp config -q
  run docker compose --profile notebooks config -q
  run docker compose -f docker-compose.yml -f docker-compose.override.example.yml config -q
  ok "compose files valid"
  local f
  for f in scripts/*.sh; do bash -n "$f"; done
  ok "shell syntax ok"
  if command -v shellcheck >/dev/null; then run shellcheck scripts/*.sh && ok "shellcheck clean"; else warn "shellcheck not installed — skipped (pip install shellcheck-py)"; fi
  if command -v pwsh >/dev/null; then
    run pwsh -NoProfile -File scripts/check-powershell.ps1 && ok "PowerShell scripts parse"
  else
    warn "pwsh not installed — PowerShell syntax check skipped"
  fi
  local py="$PYTHON"
  [[ -x "$VENV_PY" ]] && py="$VENV_PY"
  if "$py" -c 'import boto3, moto, pytest' 2>/dev/null; then
    run "$py" -m pytest -q -p no:cacheprovider docker/mlflow && ok "bucket init tests passed"
  else
    warn "boto3/moto/pytest not installed — bucket init tests skipped (pip install boto3 'moto[s3]' pytest)"
  fi
  if "$py" -c 'import pytest' 2>/dev/null; then
    run "$py" -m pytest -q -p no:cacheprovider docker/nginx && ok "nginx tests passed"
  fi
}

cmd_lint() {
  need venv; need node_modules
  local dir
  for dir in backend clients/python; do
    (cd "$dir" && run "$VENV_PY" -m ruff check . && run "$VENV_PY" -m ruff format --check . && run "$VENV_PY" -m mypy)
  done
  (cd frontend && run npm run lint && run npm run typecheck && run npm run format:check)
  ok "Lint passed"
}

cmd_format() {
  need venv; need node_modules
  local dir
  for dir in backend clients/python; do
    (cd "$dir" && run "$VENV_PY" -m ruff check --fix . && run "$VENV_PY" -m ruff format .)
  done
  (cd frontend && run npm run format)
  ok "Formatted"
}

# --- dispatch -----------------------------------------------------------------

command="${1:-help}"
[[ $# -gt 0 ]] && shift
case "$command" in
  up) cmd_up "$@" ;;
  demo) cmd_demo "$@" ;;
  mcp) cmd_mcp ;;
  notebooks) cmd_notebooks ;;
  down) cmd_down "$@" ;;
  clean) cmd_clean "$@" ;;
  logs) cmd_logs "$@" ;;
  ps) cmd_ps "$@" ;;
  build) cmd_build "$@" ;;
  smoke) cmd_smoke "$@" ;;
  setup) cmd_setup ;;
  dev) cmd_dev ;;
  dev-demo) cmd_dev --demo ;;
  dev-mock) cmd_dev_mock ;;
  test) cmd_test ;;
  test-backend) cmd_test_backend "$@" ;;
  test-client) cmd_test_client "$@" ;;
  test-frontend) cmd_test_frontend "$@" ;;
  test-infra) cmd_test_infra ;;
  lint) cmd_lint ;;
  format) cmd_format ;;
  doctor) cmd_doctor ;;
  help|-h|--help) usage ;;
  *) usage >&2; die "Unknown command: $command" ;;
esac
