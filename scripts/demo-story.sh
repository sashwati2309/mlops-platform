#!/usr/bin/env bash
# Driftwise demo story: simulated drift, followed from detection to the approval gate.
#
# Starts the demo story for one model (the same as "Simulate drift" in the console)
# and prints its four steps as they happen: simulated traffic, drift check, retrain
# and approval gate. Open the system map next to it to show the loop at work.
# Everything the story sends is made up and marked as simulated.
#
# Usage: scripts/demo-story.sh [MODEL] [--base-url URL] [--api-key KEY]
#                              [--email EMAIL] [--password PASS] [--drift 0.1-1]
#                              [--n REQUESTS] [--features a,b] [--no-retrain]
#                              [--timeout SECONDS] [--insecure]
#
# MODEL defaults to iris-classifier (the demo model). Sign in with an API key with
# full access (DRIFTWISE_API_KEY) or, by default, with the admin of the local stack
# (DRIFTWISE_ADMIN_EMAIL, DRIFTWISE_ADMIN_PASSWORD). The base URL comes from
# DRIFTWISE_URL and falls back to http://localhost:3000. Needs an editor or admin,
# and "Simulate drift" switched on under Settings -> Features.
# Exit code 0 when the story finished, 1 when a step failed or it timed out.
# Requires: bash, curl, python3 (or python).
set -euo pipefail

BASE_URL="${DRIFTWISE_URL:-http://localhost:${DRIFTWISE_WEB_PORT:-3000}}"
API_KEY="${DRIFTWISE_API_KEY:-}"
EMAIL="${DRIFTWISE_ADMIN_EMAIL:-admin@driftwise.dev}"
PASSWORD="${DRIFTWISE_ADMIN_PASSWORD:-driftwise}"
MODEL="iris-classifier"
DRIFT=""
N=""
FEATURES=""
RETRAIN="true"
TIMEOUT=600
INSECURE=0

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --email) EMAIL="$2"; shift 2 ;;
    --password) PASSWORD="$2"; shift 2 ;;
    --drift) DRIFT="$2"; shift 2 ;;
    --n) N="$2"; shift 2 ;;
    --features) FEATURES="$2"; shift 2 ;;
    --no-retrain) RETRAIN="false"; shift ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    -k|--insecure) INSECURE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) MODEL="$1"; shift ;;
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

fail() {
  echo "${RED}✘ $1${RESET}" >&2
  if [[ -s "$TMP/body" ]]; then
    "$PY" -c 'import json,sys
try:
    e = json.load(open(sys.argv[1]))["error"]; print("  %s: %s" % (e["code"], e["message"]))
except Exception:
    print(open(sys.argv[1]).read()[:400])' "$TMP/body" >&2
  fi
  exit 1
}

# json EXPR: evaluate a Python expression against the last response body as `d`.
json() { "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$TMP/body" "$1"; }

# request METHOD PATH [JSON_BODY]: writes the body to $TMP/body, echoes the HTTP status.
request() {
  local method="$1" path="$2" body="${3:-}"
  local args=(-sS -o "$TMP/body" -w '%{http_code}' -X "$method" --max-time 30 -H 'Accept: application/json')
  [[ "$INSECURE" == "1" ]] && args+=(--insecure)
  if [[ -n "$API_KEY" ]]; then
    args+=(-H "X-API-Key: $API_KEY")
  elif [[ -n "${TOKEN:-}" ]]; then
    args+=(-H "Authorization: Bearer $TOKEN")
  fi
  [[ -n "$body" ]] && args+=(-H 'Content-Type: application/json' --data "$body")
  local code
  code="$(curl "${args[@]}" "$BASE_URL$path" 2>/dev/null)" || true
  echo "${code:-000}"
}

model_path="$("$PY" -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$MODEL")"

echo "${BOLD}Driftwise demo story${RESET} → $MODEL on $BASE_URL"
echo "${YELLOW}Simulated:${RESET} the traffic is made up for a demonstration. The retrain is real."
echo

if [[ -z "$API_KEY" ]]; then
  login="$("$PY" -c 'import json,sys; print(json.dumps({"email": sys.argv[1], "password": sys.argv[2]}))' "$EMAIL" "$PASSWORD")"
  status="$(request POST /api/v1/auth/login "$login")"
  [[ "$status" == "200" ]] || fail "sign-in as $EMAIL → HTTP $status"
  TOKEN="$(json 'd["access_token"]')"
fi

body="$("$PY" - "$DRIFT" "$N" "$FEATURES" "$RETRAIN" <<'PYEOF'
import json, sys
drift, n, features, retrain = sys.argv[1:5]
out = {"retrain": retrain == "true"}
if drift:
    out["drift"] = float(drift)
if n:
    out["n"] = int(n)
if features:
    out["drift_features"] = [f.strip() for f in features.split(",") if f.strip()]
print(json.dumps(out))
PYEOF
)"
status="$(request POST "/api/v1/models/$model_path/demo-story" "$body")"
case "$status" in
  202) ;;
  429) fail "a story ran for $MODEL a moment ago; try again in $(json 'd["error"]["details"]["retry_after"]') s" ;;
  *) fail "could not start the story (HTTP $status)" ;;
esac
echo "Story started as job #$(json 'd["job_id"]'). Follow it on the system map: $BASE_URL/map?model=$model_path"
echo

# Print each step once when it starts and once when it ends. A plain string, not an associative
# array: macOS still ships bash 3.2.
SHOWN=" "
deadline=$((SECONDS + TIMEOUT))
while true; do
  lines="$("$PY" - "$TMP/body" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
for i, s in enumerate(d["steps"], 1):
    print("%s\t%d\t%s\t%s\t%s" % (s["key"], i, s["state"], s["label"], s.get("detail") or ""))
print("status\t0\t%s\t\t" % d["status"])
PYEOF
)"
  final=""
  while IFS=$'\t' read -r key index state label detail; do
    if [[ "$key" == "status" ]]; then final="$state"; continue; fi
    [[ "$SHOWN" == *" $key:$state "* ]] && continue
    case "$state" in
      running) echo "${DIM}… $index/4 $label${RESET}" ;;
      done)    echo "${GREEN}✔${RESET} $index/4 $label${detail:+ — $detail}" ;;
      skipped) echo "${YELLOW}↷${RESET} $index/4 $label${detail:+ — $detail}" ;;
      failed)  echo "${RED}✘${RESET} $index/4 $label${detail:+ — $detail}" ;;
      *) continue ;;
    esac
    SHOWN="$SHOWN$key:$state "
  done <<< "$lines"
  case "$final" in
    finished) echo; echo "${GREEN}${BOLD}Story finished.${RESET} Open $BASE_URL/models/$model_path to see the result."; exit 0 ;;
    failed|cancelled) echo; fail "the story $final" ;;
  esac
  (( SECONDS < deadline )) || fail "the story did not finish within ${TIMEOUT}s"
  sleep 2
  status="$(request GET "/api/v1/models/$model_path/demo-story")"
  [[ "$status" == "200" ]] || fail "GET /api/v1/models/$MODEL/demo-story → HTTP $status"
done
