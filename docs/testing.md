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
| **Unit — ML core** | pytest | Schema validation, datasets, training determinism, metrics, KS/PSI/JS on known shifts, PSI ≥ 0 properties, the five promotion reason codes, simulator | seconds |
| **Unit — backend** | pytest | Settings and production guards, logging, migrations (upgrade, downgrade, autogenerate parity), security (bcrypt, JWT, API keys), users, policies, events, job queue | seconds |
| **Integration — backend** | pytest + FastAPI `TestClient` + real SQLite/Postgres + a real MLflow store | Every endpoint, RBAC matrix over ~40 endpoints, serving hot reload, MLflow outage behaviour, uploads, monitoring, worker claim race / cancel / log streaming / scheduler, CLI commands, the demo seed, the **closed loop end to end**, OpenAPI snapshot | minutes |
| **Unit & component — frontend** | Vitest + Testing Library + jsdom | Formatting and utilities, API client (errors, 401 handling), providers (session expiry, theme), UI primitives, shell | seconds |
| **Page — frontend** | Vitest + MSW | Each page rendered against the same mock API the demo uses: login flows, create model, promote/rollback, policy save, playground predict + feedback, uploads, settings, role gating; **axe** accessibility audit of every main page; WCAG contrast of the design tokens | ~40 s |
| **End-to-end** | Playwright | Real browser against the console (mock API by default, or a running stack): sign-in, model → versions → drift report, playground, command palette; desktop and Pixel 7 viewports | ~1 min |
| **Stack smoke** | `scripts/smoke.sh` / `.ps1` | Built images in Docker Compose with demo data: health, readiness, login, models, a real prediction | minutes |

## 2. Current numbers

Measured on 2026-12-20 on a 4-CPU Linux container (Python 3.12, Node 22):

| Suite | Result | Coverage | Threshold |
|---|---|---|---|
| Backend (`pytest --cov`) | **411 passed**, 2 skipped (Postgres-only test, optional Evidently extra) — 253 unit + 160 integration tests collected | **97 %** total, branch coverage on | ≥ 85 % lines (CONTRIBUTING) |
| Backend on PostgreSQL 16 (`DRIFTWISE_TEST_POSTGRES_URL`) | 190 database-touching tests passed when last run by the API workstream | — | — |
| Frontend (`npm run test:coverage`) | **144 passed** in 16 files | lines **89.7 %**, statements 88.0 %, functions 83.3 %, branches 78.1 % | lines 70 · statements 70 · functions 65 · branches 60 (enforced in `vite.config.ts`) |
| E2E (`npm run test:e2e`) | smoke spec: 4 journeys × 2 viewports, plus an opt-in screenshot spec | — | green in CI, traces on failure |

The backend suite takes about 1.5 minutes without coverage and 3–4 minutes with branch coverage;
the frontend suite about 40 seconds. Lowest-covered backend modules are `cli.py` (88 %) and
`services/models.py` (87 %).

## 3. Backend tests

Set up once (or `make setup`, which creates `backend/.venv`):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"                               # add ",postgres" for the Postgres mode
```

| Run | Command |
|---|---|
| Everything | `pytest` |
| With coverage (what CI runs) | `pytest --cov --cov-report=term-missing` · or `make test-backend` |
| Unit tests only (fast) | `pytest tests/unit` |
| ML core only | `pytest tests/unit/core` |
| One file / one test | `pytest tests/integration/test_closed_loop_api.py -k promotes` |
| Integration tests only | `pytest tests/integration` |
| Lint, format, types | `ruff check . && ruff format --check . && mypy` · or `make lint` |

Set `MLFLOW_DISABLE_AGENT_HINT=1` to silence an informational MLflow log line.

**Test isolation.** Every test gets a fresh SQLite application database and its own `DATA_DIR`.
The MLflow store is shared per session, so tests create models with unique names. Read-heavy
modules share a module-scoped app with one trained model to stay fast. Jobs are drained
synchronously in tests, so there is no sleeping or polling.

**Postgres mode.** Point `DRIFTWISE_TEST_POSTGRES_URL` at any Postgres server you can create
databases on; each test then runs against its own throw-away database, and an extra
migration-parity test runs:

```bash
docker run -d --name dw-test-pg -e POSTGRES_PASSWORD=pw -p 127.0.0.1:55432:5432 postgres:16-alpine
pip install -e ".[dev,postgres]"
DRIFTWISE_TEST_POSTGRES_URL=postgresql+psycopg://postgres:pw@127.0.0.1:55432/postgres \
  pytest tests/unit/api tests/integration
docker rm -f dw-test-pg
```

(PowerShell: `$env:DRIFTWISE_TEST_POSTGRES_URL = "postgresql+psycopg://postgres:pw@127.0.0.1:55432/postgres"`.)
CI runs the backend job with a Postgres 16 service and this variable set, on Python 3.11 and 3.12.

**Notable tests worth reading:**

| File | What it proves |
|---|---|
| `tests/integration/test_closed_loop.py` | The closed loop with the ML core alone: train → drifted traffic → drift detected → retrain on feedback → `beats_champion` → new champion is better on drifted data. |
| `tests/integration/test_closed_loop_api.py` | The same loop through the HTTP API and the worker, including the cooldown and serving switching to the new champion. |
| `tests/integration/test_api_rbac.py` | The 401/403 matrix for every role over every endpoint. |
| `tests/integration/test_worker.py` | Three threads racing to claim one job, cancel while running, live log streaming, scheduler de-duplication. |
| `tests/integration/test_api_serving.py` | Hot reload after a promotion made elsewhere; serving through an MLflow outage. |
| `tests/integration/test_openapi_snapshot.py` | `docs/api/openapi.json` matches the code (regenerate with `driftwise export-openapi docs/api/openapi.json`). |
| `tests/unit/core/test_drift.py` | Known shifts are detected, identical data is not flagged, JSON-safe output, PSI properties. |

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

**Against a running stack** (real API, real data), set the base URL; the dev server is then not
started:

```bash
make demo
E2E_BASE_URL=http://localhost:3000 npm run test:e2e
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
themes:

```bash
SCREENSHOTS=1 SCREENSHOT_DIR=/tmp/shots npx playwright test screenshots --project=chromium
```

The images under `docs/assets/screenshots/` and the hero image are generated
this way, so they always show the current UI. The animated tour `docs/assets/demo.webp` is
recorded by `npm run demo:record` (`e2e/demo-tour.spec.ts` plus an ffmpeg conversion); see
[`docs/assets/README.md`](assets/README.md).

## 6. Platform checks and the compose smoke test

| Check | Command | What it does |
|---|---|---|
| Infra lint | `make test-infra` | `docker compose config` for the default, demo and dev-override files; `bash -n` + shellcheck on `scripts/*.sh`; PowerShell parse check of every `.ps1`; tests of the bucket-init helper |
| Stack smoke | `make demo && make smoke` (Windows: `.\scripts\dev.ps1 demo; .\scripts\smoke.ps1`) | Waits for `/healthz` and `/readyz`, checks `/api/v1/system/info`, signs in, lists models and makes a schema-driven prediction |
| Smoke against no-Docker mode | `scripts/smoke.sh --base-url http://localhost:8000` | Same checks against `driftwise dev` |
| Smoke against a server | `scripts/smoke.sh --base-url https://driftwise.example.com` | Post-deploy verification |

## 7. Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every pull request, every push
to `master` and on demand. Superseded PR runs are cancelled.

```mermaid
flowchart LR
  PR([push / pull request]) --> B["backend<br/>py 3.11 + 3.12<br/>ruff · mypy · pytest --cov<br/>(Postgres service)"]
  PR --> F["frontend<br/>eslint · prettier · tsc<br/>vitest --coverage<br/>build + build:demo"]
  PR --> E["e2e<br/>Playwright (mock API)"]
  PR --> I["infra<br/>compose configs · shellcheck ·<br/>PowerShell parse · actionlint"]
  PR --> D["docker<br/>build backend, frontend,<br/>frontend-demo, mlflow"]
  D --> S["compose-smoke<br/>stack + demo data<br/>scripts/smoke.sh"]
```

| Job | Fails when |
|---|---|
| backend | lint, formatting, a type error, a failing test (on either Python version) |
| frontend | lint warning, formatting, type error, failing test, coverage below threshold, build error |
| e2e | a journey fails (report and traces uploaded as artifacts) |
| infra | invalid compose file, shell or PowerShell error, invalid workflow or Dependabot config |
| docker | an image does not build |
| compose-smoke | the stack does not become healthy with demo data, or the smoke test fails (logs uploaded) |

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
  `backend/tests/integration/test_*.py` (MLflow-heavy modules also carry the `integration` marker).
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
2. Run the checks: `make lint` and the relevant suites (`make test-backend`, `make test-frontend`,
   `npm run test:e2e`, `make test-infra`). Run everything before opening a pull request: `make test`.
3. Record exact commands and results (pass counts, coverage) in the commit message's `Tests:`
   section, for example:

   ```text
   Tests:
   - pytest --cov → 411 passed, 2 skipped; coverage 97 %
   - npm run test:coverage → 144 passed; lines 89.7 %
   - scripts/smoke.sh --base-url http://localhost:8000 → all checks passed
   ```

4. Pre-commit hooks (`pre-commit install`) catch formatting, whitespace, large files and
   accidental private keys before the commit is created.
