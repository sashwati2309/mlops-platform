#!/usr/bin/env bash
# Driftwise full-stack smoke test.
#
# Waits for the stack to become healthy, logs in as the admin, waits until the
# database and MLflow are reachable, lists models and (when a model with a
# champion exists) makes a prediction. Exit code 0 means every step passed.
#
# Only public routes of the web port are used: /healthz and /api/v1/... The
# operator-only /readyz and /metrics are not proxied there (see
# docs/deployment.md), so readiness is read from the authenticated
# GET /api/v1/system/health instead.
#
# Usage: scripts/smoke.sh [--base-url URL] [--email EMAIL] [--password PASS]
#                         [--model NAME] [--timeout SECONDS] [--insecure]
#
# Defaults come from the environment (DRIFTWISE_SMOKE_URL, DRIFTWISE_ADMIN_EMAIL,
# DRIFTWISE_ADMIN_PASSWORD) and fall back to the docker compose dev defaults.
# Requires: bash, curl, python3 (or python).
set -euo pipefail

BASE_URL="${DRIFTWISE_SMOKE_URL:-http://localhost:${DRIFTWISE_WEB_PORT:-3000}}"
EMAIL="${DRIFTWISE_ADMIN_EMAIL:-admin@driftwise.dev}"
PASSWORD="${DRIFTWISE_ADMIN_PASSWORD:-driftwise}"
MODEL="${DRIFTWISE_SMOKE_MODEL:-}"
TIMEOUT="${DRIFTWISE_SMOKE_TIMEOUT:-180}"
INSECURE="${DRIFTWISE_SMOKE_INSECURE:-0}"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --email) EMAIL="$2"; shift 2 ;;
    --password) PASSWORD="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    -k|--insecure) INSECURE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
BASE_URL="${BASE_URL%/}"

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  GREEN=$'\033[32m'; RED=$'\033[31m'; YELLOW=$'\033[33m'; BOLD=$'\033[1m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
  GREEN=""; RED=""; YELLOW=""; BOLD=""; DIM=""; RESET=""
fi

PY="$(command -v python3 || command -v python || true)"
[[ -n "$PY" ]] || { echo "${RED}python3 is required for JSON parsing${RESET}" >&2; exit 2; }
command -v curl >/dev/null || { echo "${RED}curl is required${RESET}" >&2; exit 2; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
STEPS=()

ok()   { STEPS+=("${GREEN}✔${RESET} $1"); echo "${GREEN}✔${RESET} $1"; }
skip() { STEPS+=("${YELLOW}↷${RESET} $1"); echo "${YELLOW}↷${RESET} $1"; }
fail() { echo "${RED}✘ $1${RESET}" >&2; [[ -s "$TMP/body" ]] && echo "${DIM}$(head -c 600 "$TMP/body")${RESET}" >&2; exit 1; }

# json FILE EXPR — evaluate a Python expression against the parsed JSON as `d`.
json() { "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }

# request METHOD PATH [JSON_BODY] — writes the body to $TMP/body, echoes the status.
request() {
  local method="$1" path="$2" body="${3:-}"
  local args=(-sS -o "$TMP/body" -w '%{http_code}' -X "$method" --max-time 30 -H 'Accept: application/json')
  [[ "$INSECURE" == "1" ]] && args+=(--insecure)
  [[ -n "${TOKEN:-}" ]] && args+=(-H "Authorization: Bearer $TOKEN")
  [[ -n "$body" ]] && args+=(-H 'Content-Type: application/json' --data "$body")
  local code
  code="$(curl "${args[@]}" "$BASE_URL$path" 2>/dev/null)" || true
  echo "${code:-000}"
}

wait_for() {
  local path="$1" label="$2" deadline=$((SECONDS + TIMEOUT)) status tty=0
  [[ -t 1 ]] && tty=1
  if (( tty )); then printf '%s' "${DIM}… waiting for $label ($BASE_URL$path, up to ${TIMEOUT}s)${RESET}"; fi
  while true; do
    status="$(request GET "$path")"
    if [[ "$status" == "200" ]]; then
      if (( tty )); then printf '\r\033[K'; fi
      return 0
    fi
    if (( SECONDS >= deadline )); then
      if (( tty )); then printf '\n'; fi
      fail "$label not ready after ${TIMEOUT}s (last HTTP status $status)"
    fi
    if (( tty )); then printf '.'; fi
    sleep 3
  done
}

echo "${BOLD}Driftwise smoke test${RESET} → $BASE_URL"

wait_for /healthz "API liveness"
ok "liveness   GET /healthz → 200"

status="$(request GET /api/v1/system/info)"
[[ "$status" == "200" ]] || fail "GET /api/v1/system/info → $status"
ok "system     $(json "$TMP/body" '"%s %s (%s)" % (d.get("app_name"), d.get("version"), d.get("environment"))')"

login_body="$("$PY" -c 'import json,sys; print(json.dumps({"email": sys.argv[1], "password": sys.argv[2]}))' "$EMAIL" "$PASSWORD")"
status="$(request POST /api/v1/auth/login "$login_body")"
[[ "$status" == "200" ]] || fail "login as $EMAIL → HTTP $status"
TOKEN="$(json "$TMP/body" 'd["access_token"]')"
ok "login      $EMAIL ($(json "$TMP/body" 'd.get("user", {}).get("role", "?")'))"

# Readiness: the same components /readyz checks (database, MLflow), read through
# the authenticated component-health endpoint. The worker is reported, not required.
deadline=$((SECONDS + TIMEOUT))
while true; do
  status="$(request GET /api/v1/system/health)"
  if [[ "$status" == "200" ]] && [[ "$(json "$TMP/body" 'all(d["components"][c]["status"] == "up" for c in ("database", "mlflow"))')" == "True" ]]; then
    break
  fi
  if (( SECONDS >= deadline )); then
    fail "database/MLflow not ready after ${TIMEOUT}s (GET /api/v1/system/health → $status)"
  fi
  sleep 3
done
ok "readiness  database and MLflow up (worker: $(json "$TMP/body" 'd["components"]["worker"]["status"]'))"

status="$(request GET /api/v1/models)"
[[ "$status" == "200" ]] || fail "GET /api/v1/models → $status"
cp "$TMP/body" "$TMP/models.json"
n_models="$(json "$TMP/models.json" 'len(d["items"] if isinstance(d, dict) else d)')"
ok "models     $n_models registered$( [[ "$n_models" != "0" ]] && printf ': %s' "$(json "$TMP/models.json" '", ".join(m["name"] for m in (d["items"] if isinstance(d, dict) else d))')")"

# Pick the model to predict with: --model, else iris-classifier, else the first with a champion.
target="$("$PY" - "$TMP/models.json" "$MODEL" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
models = d["items"] if isinstance(d, dict) else d
wanted = sys.argv[2]
with_champion = [m for m in models if m.get("champion")]
names = [m["name"] for m in with_champion]
if wanted:
    print(wanted)
elif "iris-classifier" in names:
    print("iris-classifier")
elif names:
    print(names[0])
PYEOF
)"

if [[ -z "$target" ]]; then
  skip "predict    no model with a champion yet (run \`make demo\` or \`scripts/dev.ps1 demo\` to seed one)"
else
  status="$(request GET "/api/v1/models/$target")"
  [[ "$status" == "200" ]] || fail "GET /api/v1/models/$target → $status"
  payload="$("$PY" - "$TMP/body" <<'PYEOF'
import json, sys
detail = json.load(open(sys.argv[1]))
iris = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
features = [f["name"] for f in detail["schema"]["features"]]
instance = {name: iris.get(name, 1.0) for name in features}
print(json.dumps({"instances": [instance], "return_probabilities": True}))
PYEOF
)"
  status="$(request POST "/api/v1/models/$target/predict" "$payload")"
  [[ "$status" == "200" ]] || fail "POST /api/v1/models/$target/predict → $status"
  ok "predict    $(json "$TMP/body" '"%s v%s → %s in %.1f ms" % (d["model_name"], d["model_version"], d["predictions"][0]["prediction"], d["latency_ms"])')"
fi

echo
echo "${GREEN}${BOLD}Smoke test passed${RESET} — ${#STEPS[@]} checks against $BASE_URL"
