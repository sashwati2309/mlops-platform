# Handoff log — workstream `fix-platform` (wave 3: platform follow-up fixes)

Branch `wip/fix-platform`. Scope: the follow-up fixes from `docs/RESUME.md` §4 step 2 (on branch
`wip/resume`) that fall in backend/, docker/, compose, scripts/, CI and the operator docs. One
entry per task, newest at the bottom. Docker work used the compose project `fixplat` and
`DRIFTWISE_IMAGE_TAG=fixplat` only. Baseline before any change: `pytest -q` → 526 passed,
2 skipped.

---

### FP-03 — Keep the event loop free during large dataset uploads  (2026-12-25)
**What:** `POST /api/v1/datasets` (`api/routers/datasets.py`) still awaits the multipart body but
now runs `dataset_service.create_from_upload` (CSV parse, profile, schema check, file write, DB
insert) through `fastapi.concurrency.run_in_threadpool`. The streaming body-size limit
(`BodySizeLimitMiddleware`, `MAX_UPLOAD_MB` + 1 MB) and the in-service size check are unchanged.
Audit of every other route: it was the only `async def` handler; all others (predict, training
enqueue, MLflow-backed reads, `/metrics`) are sync `def` and already run in the threadpool.
**Why:** review finding — the handler parsed the CSV on the event loop, so a large upload stalled
every other request, `/healthz` included (an orchestrator could restart a healthy API).
**Reproduction (before/after):** `driftwise api` on SQLite, 48 MB / 950,000-row CSV, `/healthz`
polled every 50 ms during the upload, 3 runs each (scripts kept outside the repo):
before — worst gap **3,933 / 3,937 / 3,972 ms** (p50 2.3 ms); after — worst **65 / 48 / 50 ms**
(p50 14 ms, p95 37 ms). Upload time 4.2 s → 4.7 s.
**Tests:** new `tests/integration/test_api_concurrency.py`:
`test_healthz_answers_while_a_large_upload_is_processed` (real uvicorn server in a thread; the
CSV processing is slowed by 1.5 s; every `/healthz` probe issued while the upload is processing
must answer in < 750 ms — fails on the old code with no probe answering before the upload
finished) and `test_only_reviewed_handlers_are_async` (walks all API routes, also inside
FastAPI's nested included routers, and fails when an unreviewed `async def` handler appears).
`ruff check`, `ruff format --check`, `mypy` (77 files) clean; `pytest --cov` → **528 passed,
2 skipped, 97 %** (baseline 526 + 2 new).
**Docs updated:** `docs/performance.md` (new "Large uploads and the event loop" section).
**Next / caveats:** CHANGELOG line for fix-docs: "Fixed: a large dataset upload no longer blocks
the API's event loop (health probes and predictions kept answering; worst `/healthz` gap 3.9 s →
65 ms)."

### FP-04 — `integration` marker on every integration module  (2026-12-25)
**What:** `tests/integration/conftest.py` gains a `pytest_collection_modifyitems` hook that adds
`pytest.mark.integration` to every item whose path is under `tests/integration` (the hook sees
all items, so it filters by path). The three per-module `pytestmark` lines it replaces were
removed (`test_registry.py`, `test_registry_trust.py`, `test_closed_loop.py`). New guard
`tests/unit/test_markers.py` asserts, for every collected item, marked ⇔ under
`tests/integration`.
**Why:** `pytest -m integration` selected only 3 of the (now 23) integration modules.
**Tests:** collection — all 531; `-m integration` 229; `-m "not integration"` 302
(229 + 302 = 531). Runs — `pytest -q -m integration` → 229 passed (130 s);
`pytest -q -m "not integration"` → 300 passed, 2 skipped (11 s); sum = 531 = full suite.
`ruff`, `ruff format --check`, `mypy` clean.
**Docs updated:** `backend/README.md` (test commands).
**Next / caveats:** `docs/testing.md` (fix-docs) may want the same two commands.

### FP-01 — Keep `/readyz` and `/metrics` off the public web port; derive the body limit  (2026-12-25)
**What:**
- `docker/nginx/templates/default.conf.template`: the API location is now `^/(api/|healthz$)`;
  `location = /readyz` and `location = /metrics` answer `404` (explicit, so they do not fall
  through to the SPA shell with `200`).
- `client_max_body_size` is derived at container start from `DRIFTWISE_MAX_UPLOAD_MB` (default 50,
  the backend default) + 1 MB = `51m`, by the new sourced entrypoint hook
  `docker/nginx/entrypoint.d/15-driftwise-env.envsh` (runs before the image's envsubst step;
  invalid values fall back to 50 with a warning). `DRIFTWISE_MAX_UPLOAD_SIZE` remains an explicit
  override. The Dockerfile copies the hook (`COPY --chmod=0755`) and drops its old
  `DRIFTWISE_MAX_UPLOAD_SIZE=100m` default.
- Compose: `DRIFTWISE_MAX_UPLOAD_MB` added to the shared backend env and to `web` (one variable
  drives both); `DRIFTWISE_MAX_UPLOAD_SIZE` defaults to empty (= derived). `.env.example` updated
  (the CI "`.env.example` = defaults" diff still passes).
- `scripts/smoke.sh` / `smoke.ps1`: still 6 checks, but readiness is read from the authenticated
  `GET /api/v1/system/health` (database + MLflow `up`, worker reported) after login instead of
  `/readyz`, so smoke uses only public routes and works against a remote deployment.
  Compose health checks already probed `127.0.0.1:8000/healthz` inside the `api` container.
- CI infra job: `shellcheck -s sh docker/nginx/entrypoint.d/*.envsh`.
- Caddyfile: comment updated; the commented "hide /metrics" block removed (nginx does it now).
**Why:** `/readyz` tells outsiders which dependency is down and `/metrics` leaks model names and
traffic without auth (hardening review). The nginx body limit (100m) was not tied to the API's.
**Tests / dry run:** images built with `-p fixplat`, `DRIFTWISE_IMAGE_TAG=fixplat` (CA via a
build-secret overlay outside the repo), host ports 13000/18000/15000/19000/19001;
`docker compose --profile demo up -d --no-build --wait` → all healthy in 77 s.
`scripts/smoke.sh` **6/6**, `pwsh scripts/smoke.ps1` **6/6**. Through :13000 — `/healthz` 200
JSON, `/api/v1/system/info` 200, `/` 200 SPA, **`/readyz` 404, `/metrics` 404**
(also `/metrics?x=1` and `--path-as-is /api/../metrics` → 404); directly on :18000 — `/readyz`
200, `/metrics` 200. Web log: `driftwise-env: client_max_body_size 51m (MAX_UPLOAD_MB 50)`;
rendered config has `client_max_body_size 51m;`. Uploads through nginx: 48.5 MB → 201;
53.0 MB → API JSON `422 file_too_large`; 60 MB → nginx `413`. Hook unit-checked with `sh`
(unset → 51m, 100 → 101m, `abc` → warning + 51m, explicit `7m` wins); shellcheck clean.
Compose: `config -q` (default, demo, dev override, Caddy overlay) and the `.env.example`
diff → OK; actionlint 0; `bash -n` + shellcheck `scripts/*.sh`; `check-powershell.ps1` OK.
`docker compose -p fixplat down -v` afterwards.
**Docs updated:** `docs/deployment.md` (diagram, "What is public", how to scrape `/metrics`:
compose network `api:8000` with a sample `prometheus.yml`, host `127.0.0.1:8000`, tunnel/agent
for remote; checklist; 413 troubleshooting), `docs/configuration.md` (§4 table:
`DRIFTWISE_MAX_UPLOAD_MB`, derived `DRIFTWISE_MAX_UPLOAD_SIZE`), `backend/README.md` (security
notes).
**For fix-docs:** `SECURITY.md` line 57 still says uploads are limited by
`DRIFTWISE_MAX_UPLOAD_SIZE` → "by `DRIFTWISE_MAX_UPLOAD_MB` (API, streaming) and the web
container (that + 1 MB)"; `docs/setup-guide.md` troubleshooting row for 413 → "raise
`DRIFTWISE_MAX_UPLOAD_MB` (nginx follows it)". CHANGELOG: "Changed: the web container no longer
proxies `/readyz` and `/metrics` (404 on the public port; scrape `api:8000`). nginx's body limit
now follows `DRIFTWISE_MAX_UPLOAD_MB` + 1 MB (was a fixed 100m). `smoke.sh`/`smoke.ps1` check
readiness via `/api/v1/system/health`."

### FP-02 — Real client IPs behind nginx for the login rate limiter  (2026-12-25)
**What:**
- `driftwise api` gains `--forwarded-allow-ips` (env `FORWARDED_ALLOW_IPS`, default
  `127.0.0.1`) passed to `uvicorn.run(..., proxy_headers=True, forwarded_allow_ips=...)`
  (`--proxy-headers` was already on; it trusted only loopback, so behind nginx every login came
  from the web container's address: all clients shared one budget per e-mail, and five wrong
  guesses by anyone locked that account out for everyone).
- Compose `api`: `FORWARDED_ALLOW_IPS: ${DRIFTWISE_FORWARDED_ALLOW_IPS:-172.16.0.0/12,192.168.0.0/16,10.0.0.0/8}`.
  Justification (also in `docs/deployment.md`): the web container's address is assigned by
  Docker from those private pools and changes between runs; public clients reaching the API port
  directly are never trusted; `*` would let anyone who reaches `:8000` choose their address. With
  the default `127.0.0.1` bind only host processes could spoof; narrowing to the network subnet is
  documented for LAN exposure.
- nginx now **overwrites** `X-Forwarded-For` (and `X-Real-IP`) with `$remote_addr` instead of
  appending (`$proxy_add_x_forwarded_for`), so clients cannot inject entries the API would
  trust. For proxies in front of nginx, new `DRIFTWISE_TRUSTED_PROXIES` (comma-separated
  IPs/CIDRs, default empty) is rendered by the entrypoint hook into `set_real_ip_from …;
  real_ip_header X-Forwarded-For; real_ip_recursive on;` (invalid entries ignored with a
  warning). The Caddy overlay sets it to the private ranges for `web` (Caddy replaces XFF with
  its TCP peer by default). `X-Forwarded-Proto` handling unchanged.
- `.env.example`: `DRIFTWISE_FORWARDED_ALLOW_IPS`, `DRIFTWISE_TRUSTED_PROXIES`.
- Tests share a new helper `tests/live_server.py` (uvicorn in a thread); the FP-03 test uses it.
**Tests:**
- `tests/integration/test_security_proxy.py` (real uvicorn, test client plays the proxy from
  127.0.0.1): trusted proxy → limiter keys on the forwarded client (attacker locked out after 5,
  neighbour still 200, prepending a fake hop `192.0.2.1, <attacker>` still 429); untrusted
  peer → header ignored, changing XFF does not reset the budget.
- `test_cli.py::test_api_and_dev_launch_uvicorn`: `proxy_headers=True`, default
  `forwarded_allow_ips == "127.0.0.1"`, env `FORWARDED_ALLOW_IPS` and the flag are passed through.
- `ruff`, `ruff format --check`, `mypy` clean; `pytest --cov` → **531 passed, 2 skipped, 97 %**.
- Live stack (`-p fixplat`, images rebuilt, demo profile healthy in 53 s, smoke 6/6), with a
  fresh viewer user per check (`/tmp` scripts outside the repo):
  - default: 5 wrong logins from the host via :13000 with forged XFF `1.1.1.1–5` → 401×5; right
    password with forged XFF `2.2.2.2` → **429** (forging does not reset the budget); right
    password from another container on the compose network via `web:8080` → **200** (own budget).
  - same with the API recreated with `DRIFTWISE_FORWARDED_ALLOW_IPS=127.0.0.1` (old behaviour):
    the other container gets **429** — every client shared the web container's key.
  - `DRIFTWISE_TRUSTED_PROXIES` set on `web`: rendered `set_real_ip_from` ×3; client `3.3.3.3`
    locked out after 5, `4.4.4.4` → 200, `9.9.9.9, 3.3.3.3` → 429.
  - Caddy overlay (`DRIFTWISE_DOMAIN=localhost`, ports 18080/18443): `/healthz` 200, `/readyz`
    404, `/metrics` 404 over HTTPS; forged XFF through Caddy → still keyed on the real peer (429).
  - `docker compose -p fixplat --profile demo down -v` (incl. Caddy volumes) → nothing left.
- Compose `config -q` (default, demo, dev override, Caddy) + `.env.example` diff OK;
  shellcheck of the hook OK.
**Docs updated:** `docs/deployment.md` (new "Client IP addresses behind proxies" section with the
trust chain table and the private-range justification; "Other proxies" paragraph),
`docs/configuration.md` (`DRIFTWISE_FORWARDED_ALLOW_IPS`, `DRIFTWISE_TRUSTED_PROXIES`),
`backend/README.md` (CLI table, login security note).
**For fix-docs:** SECURITY.md — replace "Behind a reverse proxy set `FORWARDED_ALLOW_IPS` to the
proxy's address…" (hardening proposal) with: "The bundled nginx overwrites `X-Forwarded-For`
with the client address and the API trusts it only from private-network peers
(`DRIFTWISE_FORWARDED_ALLOW_IPS`); proxies in front of nginx must be listed in
`DRIFTWISE_TRUSTED_PROXIES`. Do not set either to `*` when those ports are reachable by
others." CHANGELOG: "Fixed: login rate limiting behind the bundled nginx keyed every client on
the web container's address; it now sees the real client IP (`DRIFTWISE_FORWARDED_ALLOW_IPS`,
`DRIFTWISE_TRUSTED_PROXIES`, `driftwise api --forwarded-allow-ips`). nginx no longer forwards
client-supplied `X-Forwarded-For` entries."

### FP-05 — `make dev-demo`: no-Docker dev mode with demo data  (2026-12-25)
**What:** new command in all three front doors — `make dev-demo`, `scripts/dev.sh dev-demo`,
`.\scripts\dev.ps1 dev-demo` (added to the `ValidateSet`, the help text and the dispatch). It is
`dev` with the backend started as `driftwise dev --demo` (the flag already existed: it seeds demo
users, both models with 14 days of history, drift and events into the SQLite store under
`.driftwise/`, then serves the API with the in-process worker) plus the Vite dev server.
`cmd_dev` / `Invoke-Dev` take an optional demo switch, so `dev` is unchanged. Seeding is
idempotent (second start: "already exists — skipped").
**Why:** RESUME §4.2 — `make dev` started with an empty database; the docs told people to run
`seed --demo` by hand.
**Tests / dry run (real runs, stopped after the checks):**
- `make dev-demo` (fresh `.driftwise/`): API and Vite answering after 18 s (seed ≈ 12 s);
  `/api/v1/models` → `iris-classifier` champion v3, `breast-cancer-screening` v2;
  `/api/v1/system/info` through the Vite proxy (:5173) → `demo_mode: true`.
- `scripts/dev.sh dev-demo` (already seeded): up in 4 s, both models "already exists — skipped".
- `pwsh scripts/dev.ps1 dev-demo` (fresh `.driftwise/`): up in 18 s, login + models through the
  Vite proxy → both champions; processes stop with the group.
- `make help`, `dev.sh help`, `dev.ps1 help` list `dev-demo`; `dev.ps1 bogus` → ValidateSet
  error listing `dev-demo`; `check-powershell.ps1` OK; shellcheck `scripts/*.sh` OK.
  (`backend/.venv` was a temporary symlink to this workstream's venv; removed afterwards.)
**Docs updated:** Makefile/script help texts.
**For fix-docs:** README / `docs/setup-guide.md` / `docs/user-guide.md` can now say
"`make dev-demo` (Windows `.\scripts\dev.ps1 dev-demo`) — no-Docker dev mode with the demo data"
instead of "run `driftwise seed --demo` after `make dev`". CHANGELOG: "Added: `make dev-demo` /
`dev.ps1 dev-demo`."

### FP-06 — CI `security` job: pip-audit, bandit, npm audit  (2026-12-25)
**What:** new job `security` in `.github/workflows/ci.yml` (Python 3.12, uv, Node 22):
installs `backend[dev,postgres]` into the runner's Python, then
- `pip-audit` run through `uvx` (own environment) against that Python via
  `PIPAPI_PYTHON_LOCATION`, `--skip-editable --desc`, one documented ignore:
  **CVE-2026-137940** (Pillow 13.0.0 `ImageMath` INT32_MIN / -1 crash; no fixed release exists;
  Pillow is only a matplotlib dependency used to render training charts from our own data;
  Driftwise never opens images or calls `ImageMath`) — remove the ignore when Pillow ships a fix;
- `bandit -r backend/src -q` via `uvx` (no config: the hardening triage annotated the three
  justified findings inline with `# nosec`, so nothing else needs excluding);
- `npm audit --omit=dev --audit-level=high` in `frontend/` (lockfile only, no install).
**Why:** RESUME §4.2 optional item / hardening recommendation; both were clean locally but
unenforced.
**Tests (each command run locally exactly as in CI, against a seeded uv venv with
`backend[dev,postgres]`, 129 packages):** pip-audit → "No known vulnerabilities found,
1 ignored", exit 0 (without the ignore: exit 1 on the Pillow CVE — new since the hardening
run on 2026-12-20); bandit → 0 issues, exit 0 (one informational "nosec encountered (B104), but
no failed test" warning for `cli.py:187` — bandit 1.9 no longer flags that line; the annotation
is kept for older bandit); npm audit → 0 vulnerabilities, exit 0. `actionlint` → 0 findings.
**Docs updated:** `backend/README.md` (commands + CI note).
**For fix-docs:** CONTRIBUTING.md's CI job list should gain "security — pip-audit, bandit, npm
audit". SECURITY.md: "Dependencies are audited in CI (`pip-audit`, `npm audit --omit=dev`,
`bandit`); accepted advisories are listed with their reason in the workflow." CHANGELOG:
"Added: CI security job (pip-audit, bandit, npm audit)."

### FP-07 — ADR 0005 retitled and made coherent  (2026-12-25)
**What:** `docs/adr/0005-postgres-and-minio.md` is now "ADR 0005: Postgres for state,
S3-compatible object storage, SQLite for dev". Context/Decision/Consequences rewritten
vendor-neutrally (Postgres 16 with `driftwise` + `mlflow` databases; artifacts via the plain S3
API with a bundled `objectstore` service — MinIO originally, RustFS since the update; SQLite +
local artifacts for `driftwise dev`), so the dated "Update (2026-12-20): RustFS replaces MinIO"
section reads as an amendment instead of contradicting the body. The update section and its
anchor are unchanged. The file name keeps its slug (comment in the file) because
`docs/deployment.md`, `docs/configuration.md`, `docs/architecture.md` and `docs/README.md` link
to it.
**Tests:** throwaway link/anchor checker over the ADR, `docs/deployment.md`,
`docs/configuration.md`, `docs/performance.md`, `backend/README.md`, `docs/architecture.md`,
`docs/README.md` → 0 broken links/anchors (including `#update-2026-12-20-rustfs-replaces-minio`
and `../configuration.md#object-storage`).
**For fix-docs:** `docs/README.md` labels it "0005 Postgres + S3 storage" — already consistent.

### FP-08 — Hardening settings reach the containers; configuration reference complete  (2026-12-25)
**What:** RESUME §4.2 leftovers inside this workstream's files. The hardening settings
`DRIFTWISE_MAX_REQUEST_MB`, `DRIFTWISE_LOGIN_MAX_ATTEMPTS`, `DRIFTWISE_LOGIN_WINDOW_SECONDS` and
`DRIFTWISE_MODEL_REFRESH_WAIT_SECONDS` were documented in `backend/README.md` but not passed
through compose, so setting them in `.env` had no effect on the containers. They are now in the
shared backend env (defaults = backend defaults) and in `.env.example`.
`docs/configuration.md` §2 gains rows for them plus `DRIFTWISE_MAX_UPLOAD_MB` and
`DRIFTWISE_AUTO_MIGRATE`; a script comparing every `Settings` field with the reference now finds
none missing. Other RESUME §4.2 items are outside this workstream (frontend flaky test,
screenshots, upload `accept`, error toasts, mobile tabs → fix-web; `demo.gif` references and
SECURITY.md → fix-docs; none of the `demo.gif` mentions are in files owned here).
**Tests:** `.env.example` = compose defaults diff → identical; compose `config -q` (default,
demo, dev override, Caddy). Real stack (`-p fixplat`, images rebuilt, demo profile healthy in
57 s) started with `DRIFTWISE_LOGIN_MAX_ATTEMPTS=3`: the api container's env shows all five
variables; 4 wrong logins → `401 401 401 429` (passthrough works); `smoke.sh` 6/6,
`smoke.ps1` 6/6; via :13000 `/healthz` 200, `/api/v1/system/info` 200, `/readyz` 404,
`/metrics` 404; `down -v` → no `fixplat` containers or volumes. Backend `ruff`,
`ruff format --check`, `mypy` clean; `pytest -q` → 531 passed, 2 skipped. Link check of
`docs/configuration.md` → 0 broken.
**Docs updated:** `docs/configuration.md`.
**For fix-docs:** CHANGELOG: "Fixed: `DRIFTWISE_LOGIN_MAX_ATTEMPTS`, `DRIFTWISE_LOGIN_WINDOW_SECONDS`,
`DRIFTWISE_MAX_REQUEST_MB` and `DRIFTWISE_MODEL_REFRESH_WAIT_SECONDS` set in `.env` now reach
the containers."

---

## Summary for the coordinator

| # | Commit | Subject |
|---|---|---|
| FP-03 | `314032d` | fix(api): parse dataset uploads off the event loop |
| FP-04 | `f901bc8` | test(backend): mark every integration module as integration |
| FP-01 | `7a3e7fa` | fix(web): stop proxying /readyz and /metrics on the public port |
| FP-02 | `7aef316` | fix(security): rate-limit logins by the real client IP behind nginx |
| FP-05 | `9fd7e4e` | feat(scripts): add dev-demo, the no-Docker dev mode with demo data |
| FP-06 | `617fdb8` | ci: add a security job running pip-audit, bandit and npm audit |
| FP-07 | `5535954` | docs(adr): retitle ADR 0005 to Postgres, S3 storage and SQLite |
| FP-08 | `44a278b` | fix(compose): pass the hardening settings through to the backend |

Backend suite: 526 passed / 2 skipped before → **531 passed / 2 skipped, 97 %** after
(+2 concurrency, +2 proxy, +1 marker guard; CLI test extended). `-m integration` 229 +
`-m "not integration"` 302 = 531 collected.

### Proposed CHANGELOG lines (Unreleased)
* **Added** — `make dev-demo` / `scripts/dev.sh dev-demo` / `.\scripts\dev.ps1 dev-demo`: the
  no-Docker dev mode with demo data seeded. CI `security` job (pip-audit, bandit, npm audit).
  `driftwise api --forwarded-allow-ips`.
* **Changed** — The web container no longer proxies `/readyz` and `/metrics` (404 on the public
  port; scrape `api:8000` on the compose network or `127.0.0.1:8000`). nginx's request-body
  limit follows `DRIFTWISE_MAX_UPLOAD_MB` + 1 MB (was a fixed `100m`;
  `DRIFTWISE_MAX_UPLOAD_SIZE` is now an optional override). nginx overwrites `X-Forwarded-For`
  instead of appending. `smoke.sh` / `smoke.ps1` read readiness from
  `/api/v1/system/health`. ADR 0005 retitled.
* **Fixed** — A large dataset upload blocked the API's event loop (worst `/healthz` gap
  3.9 s → 65 ms). Login rate limiting behind nginx keyed every client on the web container's
  address; it now uses the real client IP (`DRIFTWISE_FORWARDED_ALLOW_IPS`,
  `DRIFTWISE_TRUSTED_PROXIES`). Hardening settings (`DRIFTWISE_LOGIN_*`,
  `DRIFTWISE_MAX_REQUEST_MB`, `DRIFTWISE_MODEL_REFRESH_WAIT_SECONDS`) set in `.env` now reach
  the containers. `pytest -m integration` selects every integration test.

### Proposed SECURITY.md wording (replaces the matching hardening bullets)
> * `/readyz` and `/metrics` are not exposed on the public web port (they answer `404` there);
>   probe and scrape the API container on the internal network.
> * The bundled nginx overwrites `X-Forwarded-For` with the client address, and the API trusts
>   that header only from private-network peers (`DRIFTWISE_FORWARDED_ALLOW_IPS`), so login
>   rate limiting sees real client IPs. List proxies in front of nginx in
>   `DRIFTWISE_TRUSTED_PROXIES`; never set either to `*` while those ports are reachable by
>   others.
> * Uploads are limited by `DRIFTWISE_MAX_UPLOAD_MB` (enforced by the API while the body streams;
>   the web container accepts that + 1 MB).
> * Dependencies are audited in CI (`pip-audit`, `npm audit --omit=dev`, `bandit`); accepted
>   advisories are listed with their reason in `.github/workflows/ci.yml`.

### Other docs to align (owned by fix-docs)
* `SECURITY.md` line 57 (`DRIFTWISE_MAX_UPLOAD_SIZE`), `docs/setup-guide.md` 413 row → see above.
* README / setup guide / user guide: mention `make dev-demo`.
* `CONTRIBUTING.md` CI job list: add `security`.
* `docs/testing.md`: `pytest -m integration` / `-m "not integration"` now partition the suite.

### Known gaps / caveats
* pip-audit ignores **CVE-2026-137940** (Pillow, no fixed release; transitive via matplotlib,
  not reachable). Drop the ignore once Pillow ships a fix — CI will otherwise keep passing.
* With the default private-range trust, processes on the Docker host (or a LAN, if ports are
  published there) can still set `X-Forwarded-For` when talking to the API port directly;
  documented with the subnet-narrowing recipe in `docs/deployment.md`.
* nginx still passes a client-supplied `X-Forwarded-Proto` through (unchanged; only affects the
  scheme the API sees, nothing security-relevant uses it today).
* Images `driftwise/{backend,frontend,mlflow}:fixplat` and `caddy:2-alpine` remain on the shared
  daemon; all `fixplat` containers and volumes were removed.
