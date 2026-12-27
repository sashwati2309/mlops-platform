# Testing guide

Driftwise is tested at every layer, and **every change is dry-run and tested before it is
committed** — that rule comes first in [CONTRIBUTING.md](../CONTRIBUTING.md#testing-rules).
This page explains the test pyramid, how to run each suite on your machine, the coverage
targets, what CI does, and the conventions for writing new tests.

**Contents**

1. [The test pyramid](#1-the-test-pyramid)
2. [Current numbers](#2-current-numbers)
3. [Backend tests](#3-backend-tests)
4. [Frontend tests](#4-frontend-tests)
5. [End-to-end tests (Playwright)](#5-end-to-end-tests-playwright)
6. [Platform checks and the compose smoke test](#6-platform-checks-and-the-compose-smoke-test)
7. [Continuous integration](#7-continuous-integration)
8. [Writing tests: conventions](#8-writing-tests-conventions)
9. [Before every commit](#9-before-every-commit)

---

## 1. The test pyramid

```text
                    ┌───────────────────────────┐
                    │  Compose smoke test       │  real images, real Postgres, MLflow, S3
                    ├───────────────────────────┤
                    │  E2E (Playwright)         │  browser journeys, desktop + mobile
                ┌───┴───────────────────────────┴───┐
                │  Integration (pytest)             │  API + DB + MLflow + worker, closed loop,
                │  Page tests (Vitest + MSW)        │  RBAC matrix · pages against mock API
            ┌───┴───────────────────────────────────┴───┐
            │  Unit (pytest, Vitest)                    │  ML core maths, services, utilities,
            │                                           │  components, accessibility, contrast
            └───────────────────────────────────────────┘
```

| Layer | Tool | Scope | Speed |
|---|---|---|---|
| **Unit — ML core** | pytest | Schema validation, datasets, training determinism, metrics, KS/PSI/JS on known shifts, PSI ≥ 0 properties, the six promotion reason codes and guardrail metrics, label matching by name, simulator | seconds |
| **Unit — backend** | pytest | Settings and production guards, logging and log-injection escaping, migrations (upgrade, downgrade, autogenerate parity), security (bcrypt, JWT, API keys, token revocation), login rate limiter, hyperparameter validation, path-free job logs, body-size and security-header middleware, Windows paths and line endings, users, policies, events, job queue | seconds |
| **Integration — backend** | pytest + FastAPI `TestClient` + real SQLite/Postgres + a real MLflow store | Every endpoint, RBAC matrix, route guards over every OpenAPI operation, session-only routes and password changes, concurrent promotions, serving hot reload, MLflow outage behaviour, model-loading trust boundary, uploads and hostile input (references that cannot train, extreme values, duplicate headers), SQL aggregates that sum to the KPIs, real client IPs behind a proxy, `/healthz` answering during a large upload, monitoring, worker claim race / cancel / log streaming / scheduler, CLI commands, the demo seed, the **closed loop end to end**, OpenAPI snapshot | minutes |
| **Unit & component — frontend** | Vitest + Testing Library + jsdom | Formatting and utilities, API client (errors, 401 handling), providers (session expiry, theme), UI primitives, shell | seconds |
| **Page — frontend** | Vitest + MSW | Each page rendered against the same mock API the demo uses: login flows and lockout countdown, change and reset passwords, create model (also from an upload), promote/rollback, gate decisions with guardrails, policy save, playground predict + feedback, uploads and dataset delete, settings, role gating; **axe** accessibility audit of every main page; WCAG contrast of the design tokens | ~40 s |
| **End-to-end** | Playwright + axe-core | Real browser against the console (mock API by default, or a running stack): 11 specs — auth (lockout, revoked sessions), navigation and ⌘K, models (train → promote → rollback, guardrail rejection), monitoring and drift reports, playground predict + feedback, jobs, datasets (model from an upload, delete), settings (change and reset passwords), role gating, axe checks of 18 pages in both themes, and a console-clean sweep that fails on any browser console error or warning on 31 routes; desktop and Pixel 7 viewports | a few minutes |
| **Static demo** | Playwright (`npm run test:static`) | The demo build under a sub-path, served like GitHub Pages: sign-in, navigation, deep links, reloads, icons | seconds |
| **Stack smoke** | `scripts/smoke.sh` / `.ps1` | Built images in Docker Compose with demo data: health, readiness (through `/api/v1/system/health`), login, models, a real prediction | minutes |
| **Helm chart** | `scripts/test-helm.sh` on kind | Install under the `restricted` pod standard, sign-in, a real training and prediction, network isolation, upgrade, uninstall ([guide](kubernetes.md#test-the-chart)) | minutes |

## 2. Current numbers

Measured on **2026-12-26** on the integrated product (`release/10-helm`) in a 4-CPU Linux container
(Python 3.12, Node 22):

| Suite | Result | Coverage | Threshold |
|---|---|---|---|
| Backend (`pytest --cov`) | **774 passed**, 2 skipped (Postgres-only test, optional Evidently extra) | **97 %** total (branch coverage on) | ≥ 85 % (enforced in CI with `--cov-fail-under=85`) |
| Backend on PostgreSQL 16 (`DRIFTWISE_TEST_POSTGRES_URL`) | **775 passed**, 1 skipped (optional Evidently extra) | — | — |
| Frontend (`npm run test:coverage`) | **255 passed** in 27 files | lines **91 %** | lines 70 · statements 70 · functions 65 · branches 60 (enforced in `vite.config.ts`) |
| E2E (`npm run test:e2e`) | **126 passed**, 0 failed (11 specs: axe on 18 pages × 2 themes, a console-clean sweep over 31 routes) in the Playwright Docker image; opt-in screenshot, demo-tour and real-stack specs are skipped by default | — | green in CI, traces on failure |
| Static demo (`npm run test:static`) | **4 passed** in the Playwright Docker image | — | green in CI |

The backend suite takes about 3 minutes with branch coverage and four processes, the frontend suite
about half a minute, and the end-to-end suite about 3 minutes.

## 3. Backend tests

Set up once (or `make setup`, which creates `backend/.venv`):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\Activate.ps1
pip install -c requirements-dev.lock -e ".[dev]"     # add ",postgres" for the Postgres mode
```

| Run | Command |
|---|---|
| Everything | `pytest` |
| With coverage (what CI runs) | `pytest --cov --cov-report=term-missing` · or `make test-backend` |
| Unit tests only (fast) | `pytest tests/unit` |
| ML core only | `pytest tests/unit/core` |
| One file / one test | `pytest tests/integration/test_closed_loop_api.py -k promotes` |
| Integration tests only | `pytest -m integration` (same as `pytest tests/integration`) |
| Everything except integration tests | `pytest -m "not integration"` |
| Lint, format, types | `ruff check . && ruff format --check . && mypy` · or `make lint` |

Set `MLFLOW_DISABLE_AGENT_HINT=1` to silence an informational MLflow log line.

**Test isolation.** Every test gets a fresh SQLite application database and its own `DATA_DIR`.
The MLflow store is shared per session, so tests create models with unique names. Every test
under `tests/integration` carries the `integration` marker automatically (a collection hook in
`tests/integration/conftest.py`, guarded by `tests/unit/test_markers.py`), so
`-m integration` and `-m "not integration"` partition the suite. Read-heavy
modules share a module-scoped app with one trained model to stay fast. Jobs are drained
synchronously in tests, so there is no sleeping or polling.

**Postgres mode.** Point `DRIFTWISE_TEST_POSTGRES_URL` at any Postgres server you can create
databases on; each test then runs against its own throw-away database, and an extra
migration-parity test runs:

```bash
docker run -d --name dw-test-pg -e POSTGRES_PASSWORD=pw -p 127.0.0.1:55432:5432 postgres:16-alpine
pip install -c requirements-dev.lock -e ".[dev,postgres]"
DRIFTWISE_TEST_POSTGRES_URL=postgresql+psycopg://postgres:pw@127.0.0.1:55432/postgres \
  pytest tests/unit/api tests/integration
docker rm -f dw-test-pg
```

(PowerShell: `$env:DRIFTWISE_TEST_POSTGRES_URL = "postgresql+psycopg://postgres:pw@127.0.0.1:55432/postgres"`.)
CI runs the backend job three times: Python 3.11 on SQLite, Python 3.12 on SQLite, and Python 3.12
against a Postgres 16 service with this variable set.

**Notable tests worth reading:**

| File | What it proves |
|---|---|
| `tests/integration/test_closed_loop.py` | The closed loop with the ML core alone: train → drifted traffic → drift detected → retrain on feedback → `beats_champion` → new champion is better on drifted data. |
| `tests/integration/test_closed_loop_api.py` | The same loop through the HTTP API and the worker, including the cooldown and serving switching to the new champion. |
| `tests/integration/test_accuracy.py` | Live accuracy alerts end to end: scheduler → accuracy check → `accuracy.dropped` → a real webhook receives it → retrain with the trigger `accuracy` → a version with that trigger. Also: events only on a change of state, too few labels, the retrain cooldown, and the feature switch. |
| `tests/integration/test_api_rbac.py` | The 401/403 matrix for every role over every endpoint. |
| `tests/integration/test_security_auth.py` | Every OpenAPI operation refuses anonymous requests (except the documented public routes) and enforces SPEC §7's minimum role; token revocation and login rate limiting. |
| `tests/integration/test_registry_trust.py` | Pickle artifacts, bundled code and artifacts that whitelist extra types are refused; models trained by Driftwise still load. |
| `tests/integration/test_aggregations.py` | Traffic and accuracy aggregates are correct at bucket boundaries, and the traffic buckets add up to the rolling 24 h KPIs, on SQLite and Postgres. |
| `tests/integration/test_api_models.py` | Among others, eight threads promoting at once leave exactly one champion and an unbroken `model.promoted` trail. |
| `tests/unit/core/test_promotion.py` | Every gate reason code, including the review's real case: a candidate that wins on accuracy while its log loss is 19× worse is rejected with `guardrail_failed`. |
| `tests/integration/test_api_concurrency.py` | A real server keeps answering `/healthz` while a large upload is processed, and no unreviewed `async def` handler can block the event loop. |
| `tests/integration/test_races.py` | Forced races: a champion change during a training's decision, two admins removing each other, parallel password guesses, the same user or model created twice, two API processes starting together. |
| `tests/integration/test_alerts.py` | Alerts against a real HTTP server: rollback sends nothing, retries, signatures, three workers send each alert once, a dead endpoint does not delay others, a training does not block alerts, unsafe addresses are refused. |
| `tests/integration/test_security_proxy.py` | Login rate limiting keys on the forwarded client address only when the peer is a trusted proxy; forged `X-Forwarded-For` entries do not reset the budget. |
| `tests/integration/test_worker.py` | Three threads racing to claim one job, cancel while running, live log streaming, scheduler de-duplication. |
| `tests/integration/test_api_serving.py` | Hot reload after a promotion made elsewhere; serving through an MLflow outage. |
| `tests/integration/test_demo_story.py` | "Simulate drift" end to end: simulated traffic, a check over exactly that traffic, the policy's retrain and the gate's promotion; the story's own retrain when the policy declines; one at a time, the cooldown, the switch and the roles. |
| `tests/unit/test_notebooks_profile.py` | The example notebooks are valid, carry no outputs and compile; JupyterLab never starts without a token; the `notebooks` compose profile binds to `127.0.0.1` and holds no platform secret (`docker compose config`, skipped without Docker). |
| `tests/integration/test_openapi_snapshot.py` | `docs/api/openapi.json` matches the code (regenerate with `driftwise export-openapi docs/api/openapi.json`). |
| `tests/unit/core/test_drift.py` | Known shifts are detected, identical data is not flagged, JSON-safe output, PSI properties. |
| `tests/integration/test_shadow.py` | A slow (1 s) or broken shadow candidate changes neither the champion's answers nor its latency; overload is dropped and counted; seeded sampling, request budget, labels feeding both accuracies, and the gate holding a winner back, then promoting or rejecting it. |
| `tests/unit/core/test_shadow.py` | Shadow comparison numbers and every verdict reason, with the exact messages the console mirrors. |

**The Python client** (`clients/python`) has its own tests. They start the real API with a trained model
and call it over HTTP, with the fixtures of the backend: `make test-client`, or `pytest` in
`clients/python` with the backend's environment. The MCP server is tested with the official MCP client
library, over HTTP and over stdin/stdout.

## 4. Frontend tests

```bash
cd frontend
npm ci
```

| Run | Command |
|---|---|
| All unit, component and page tests | `npm test` |
| Watch mode | `npm run test:watch` |
| With coverage and thresholds (what CI runs) | `npm run test:coverage` · or `make test-frontend` |
| One file | `npx vitest run src/pages/__tests__/models.test.tsx` |
| Lint, types, formatting | `npm run lint && npm run typecheck && npm run format:check` |

Page tests render real pages with the real router and query client against **MSW** handlers —
the same handlers and deterministic fixtures that power `npm run dev:mock` and the static demo —
so tests exercise the typed API client end to end. `src/mocks/handlers.test.ts` drives every
endpoint through the client as a contract test. The coverage report is written to
`frontend/coverage/` (open `index.html`).

## 5. End-to-end tests (Playwright)

The e2e suite drives a real Chromium against the console. By default Playwright starts the
mock-mode dev server itself (`npm run dev:mock` on port 5173), so **no backend is needed**.

```bash
cd frontend
npx playwright install chromium        # once (add --with-deps on a fresh Linux machine)
npm run test:e2e                       # desktop (1440×900) and mobile (Pixel 7) projects
npx playwright show-report             # HTML report; traces are kept for failed tests
```

**Against a running stack** (real API, real data), set the base URL (`PW_BASE_URL`, or the older
`E2E_BASE_URL`); the dev server is then not started. The core specs use the mock API's
fixtures, so against a real stack run the dedicated real-backend spec:

```bash
make demo
PW_BASE_URL=http://localhost:3000 E2E_REAL_STACK=1 npx playwright test real-stack --project=chromium
```

**In the Playwright Docker image** — useful on machines where browsers cannot be installed, and
it matches CI's Linux browsers. Use the image tag that matches `@playwright/test` in
`frontend/package.json` (currently 1.66.1); the anonymous volume keeps the container's
`node_modules` separate from your host's:

```bash
docker run --rm -it --ipc=host -v "$PWD/frontend":/work -v /work/node_modules -w /work \
  mcr.microsoft.com/playwright:v1.66.1-noble \
  bash -c "npm ci && npm run test:e2e"
```

(PowerShell: replace `"$PWD/frontend"` with `"${PWD}\frontend"`.)

**Screenshots for the docs** are produced by an opt-in spec that captures every page in both
themes; `npm run screenshots` runs it with the right settings and optimises the PNGs in place:

```bash
npm run screenshots                                  # writes docs/assets/screenshots/ and the hero
SCREENSHOTS=1 SCREENSHOT_SET=review SCREENSHOT_DIR=/tmp/shots \
  npx playwright test e2e/screenshots.spec.ts --project=chromium   # review set, outside the repo
```

The images under `docs/assets/screenshots/` and the hero image are generated
this way, with a pinned browser clock, so they always show the current UI. The animated tour `docs/assets/demo.webp` is
recorded by `npm run demo:record` (`e2e/demo-tour.spec.ts` plus an ffmpeg conversion); see
[`docs/assets/README.md`](assets/README.md).

## 6. Platform checks and the compose smoke test

| Check | Command | What it does |
|---|---|---|
| Infra lint | `make test-infra` | `docker compose config` for the default, demo, MCP and dev-override files; `bash -n` + shellcheck on `scripts/*.sh`; PowerShell parse check of every `.ps1`; tests of the bucket-init helper and of the web container's nginx configuration (routing, client addresses, body limits, headers) against the real nginx image |
| Stack smoke | `make demo && make smoke` (Windows: `.\scripts\dev.ps1 demo; .\scripts\smoke.ps1`) | Waits for `/healthz`, checks `/api/v1/system/info`, signs in, waits until the database and MLflow report `up` in `/api/v1/system/health`, lists models and makes a schema-driven prediction — public routes only, so it also works against a remote deployment |
| Smoke against no-Docker mode | `scripts/smoke.sh --base-url http://localhost:8000` | Same checks against `driftwise dev` |
| Smoke against a server | `scripts/smoke.sh --base-url https://driftwise.example.com` | Post-deploy verification |
| Docs links | `python3 scripts/check-docs-links.py` | Every relative link, `#anchor` and image in the tracked Markdown files points at something that exists. Needs only Python 3.11+ and git, prints `file:line: message` and exits 1 when a link is broken; `--self-test` checks the checker itself |

## 7. Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every pull request, every push
to `master` and on demand. Superseded PR runs are cancelled.

```mermaid
flowchart LR
  PR([push / pull request]) --> B["backend<br/>3.11 SQLite · 3.12 SQLite · 3.12 Postgres<br/>ruff · mypy · pytest --cov (≥ 85 %)"]
  PR --> F["frontend<br/>eslint · prettier · tsc<br/>vitest --coverage<br/>build + build:demo"]
  PR --> E["e2e<br/>Playwright (mock API)<br/>static demo"]
  PR --> SEC["security<br/>pip-audit · bandit ·<br/>npm audit"]
  PR --> I["infra<br/>compose configs · shellcheck ·<br/>PowerShell parse · actionlint"]
  PR --> D["docker<br/>build backend, frontend,<br/>frontend-demo, mlflow, mcp"]
  D --> S["compose-smoke<br/>stack + demo data<br/>smoke.sh + smoke.ps1"]
  D --> H["helm<br/>lint · schemas ·<br/>install on kind"]
```

| Job | Fails when |
|---|---|
| backend | lint, formatting, a type error, a failing test (on any Python/database combination), coverage below 85 %; the same checks for `clients/python` |
| frontend | lint warning, formatting, type error, failing test, coverage below threshold, build error, or mock/dev artefacts (MSW, the `/__ui` gallery, source maps) or a chunk over 500 kB in the production build (`scripts/check-dist.mjs`) |
| e2e | a journey fails (report and traces uploaded as artifacts) |
| security | `pip-audit` finds a known vulnerability in a backend dependency (accepted advisories are listed with their reason in the workflow), `bandit` reports an issue in `backend/src` or `clients/python/src`, or `npm audit --omit=dev` finds a high-severity advisory |
| infra | invalid compose file, shell or PowerShell error, invalid workflow or Dependabot config |
| docker | an image does not build |
| compose-smoke | the stack does not become healthy with demo data, or the smoke test fails (logs uploaded) |
| helm | the chart does not lint, renders invalid Kubernetes objects, or does not install, train, isolate, upgrade and uninstall on a kind cluster |

Coverage summaries are written to each job's summary page. A separate
[release workflow](../.github/workflows/release.yml) builds multi-arch images only when a version
tag is pushed.

## 8. Writing tests: conventions

* **Behaviour first.** Test what a user or caller observes (status codes, response shapes,
  rendered text, roles), not private helpers.
* **Deterministic.** Fixed seeds for data and models (training is deterministic for a given
  seed), no network access, no sleeps — drain jobs synchronously, use MSW for HTTP in the browser.
* **Isolated.** A fresh database and data directory per backend test; unique model names in the
  shared MLflow store; reset MSW state between frontend tests.
* **Where tests live.** Backend: `backend/tests/unit/<area>/test_*.py` and
  `backend/tests/integration/test_*.py` (everything there is marked `integration` automatically).
  Frontend: next to the code (`*.test.ts(x)`) or in `src/pages/__tests__/`. E2E: `frontend/e2e/`.
* **What a change needs.** Logic → unit tests. A new endpoint → integration test including the
  RBAC matrix entry and the OpenAPI snapshot (`driftwise export-openapi docs/api/openapi.json`).
  A new page or component → page/component test against MSW plus an axe check. A new user
  journey → a Playwright spec.
* **Accessible queries.** In UI tests, find elements by role and accessible name
  (`getByRole("button", { name: "Promote" })`), which doubles as an accessibility check.
* **Never** skip, `xfail` or delete a test to make a run green, and never lower a coverage
  threshold. Fix the cause.

## 9. Before every commit

The owner's rule for this repository: **dry-run and test everything before every commit.**

1. Run what you touched, for real: the CLI command, the script, the compose change, the page in
   the browser (`make dev-mock` is enough for UI work).
2. Run the checks: `make lint` and the relevant suites (`make test-backend`, `make test-client`,
   `make test-frontend`, `npm run test:e2e`, `make test-infra`). Run everything before opening a
   pull request: `make test`.
3. Record exact commands and results (pass counts, coverage) in the commit message's `Tests:`
   section, for example:

   ```text
   Tests:
   - pytest --cov → 774 passed, 2 skipped; coverage 97 %
   - npm run test:coverage → 255 passed; lines 91 %
   - scripts/smoke.sh --base-url http://localhost:8000 → all checks passed
   ```

4. Pre-commit hooks (`pre-commit install`) catch formatting, whitespace, large files and
   accidental private keys before the commit is created.
