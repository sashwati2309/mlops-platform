<div align="center">

<img src="docs/assets/logo.svg" alt="Driftwise logo" width="88" height="88">

# Driftwise

**Self-healing MLOps — train, ship, monitor and retrain models on autopilot.**

[![CI](https://github.com/sashwati2309/mlops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwati2309/mlops-platform/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-control%20plane-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![MLflow 3](https://img.shields.io/badge/MLflow-3-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)

[Quickstart](#quickstart-in-60-seconds) ·
[Setup guide](docs/setup-guide.md) ·
[User guide](docs/user-guide.md) ·
[Use cases](docs/use-cases.md) ·
[Architecture](docs/architecture.md) ·
[API](docs/api.md) ·
[All docs](docs/README.md)

<img src="docs/assets/demo.webp" alt="Animated tour of the Driftwise console: sign in, overview, a drifting model, its drift report, a prediction in the playground, and promoting a challenger after review" width="900">

</div>

---

Most open-source MLOps tools cover **one** stage of a model's life: tracking, *or* serving,
*or* drift reports. Driftwise closes the loop in one self-hostable product. It notices when
production data drifts, retrains on the labelled production data it collected, lets a
promotion gate decide, hot-swaps the new champion into serving and records every step in an
audit log — driven from a polished web console, a REST API or a CLI.

## Why Driftwise

- **It closes the loop, not just one stage.** Predictions are logged, ground truth comes back
  as feedback, scheduled drift checks compare live traffic with the reference data, and drift
  queues a retrain *on production data* — no glue scripts, no cron jobs, no shelling out to Docker.
- **Production is protected by a promotion gate.** Every candidate is compared with the current
  champion on the *same* held-out data, and guardrail metrics stop a candidate that wins on
  accuracy but gets worse calibration or ranking. Only real improvements are promoted
  (automatically or after human review), and one click rolls back to the previous champion.
- **It is a product, not a notebook.** Role-based access, hashed API keys, an audit trail,
  Prometheus metrics, health probes, a one-command Docker setup on Windows, macOS and Linux,
  and nearly 1,000 automated tests behind it.

## Features

| | |
|---|---|
| **🧪 Training & registry** — three scikit-learn algorithms with tunable hyperparameters, deterministic runs, MLflow 3 tracking, and a registry driven by **aliases** (`champion`, `challenger`, `previous`) instead of deprecated stages. | **🚦 Promotion gate** — configurable metric, minimum improvement and absolute floor, plus **guardrail metrics** (log loss and ROC AUC by default) that may not regress beyond a tolerance; the champion is re-scored on the candidate's hold-out so the comparison is fair; explicit decision codes; optionally a passed **shadow test** on live traffic first; manual promote and one-click rollback. |
| **⚡ Serving** — `POST /models/{name}/predict` with batch input, class probabilities and schema validation; the champion is cached and hot-reloaded after a promotion; one database insert per request. | **🎯 Feedback & live accuracy** — attach ground-truth labels to predictions (single or bulk, by class name or index); daily live accuracy is computed from feedback and shown next to offline metrics. |
| **📈 Drift monitoring** — a native engine computes **KS, PSI and Jensen–Shannon** per feature plus prediction drift, with stored history, a feature × time heatmap and reference-vs-current histograms. | **🔁 Automation policies** — per-model schedules, windows and thresholds; auto-retrain on drift (with a cooldown), auto-promote or human review, a learn-from-production toggle. |
| **🧭 Web console** — overview dashboard, models (also from your own CSV uploads), version detail with the gate's verdict and side-by-side compare, experiments, jobs with live logs, monitoring, prediction playground, datasets, activity log, settings with password management; dark and light themes that follow your system, ⌘K palette, mobile layout, axe-checked accessibility. | **🔐 Operable & secure** — JWT sessions revoked on password change, hashed API keys that cannot mint keys or manage users, viewer/editor/admin roles, login rate limiting by real client IP, models loaded only through a skops allow-list, an audit log of every lifecycle action, `/healthz`, internal-only `/readyz` and Prometheus `/metrics`, JSON logs, non-root containers, locked dependencies, CI with security audits, image builds and a full-stack smoke test. |
| **🗺️ See the loop** — a **system map** of the whole loop with the live state of each step, a **Live** page updated every two seconds, **lineage** from data and training job to predictions and drift reports, and a **Simulate drift** button that plays the whole story for an audience. | **🔌 Connect your tools** — API keys with an **access level** (read, predict, full) and an expiry, a **Connect** page with ready-to-run curl, Python and JavaScript, a small **Python client**, and a read-only **MCP server** so Claude and other AI tools can answer questions about the workspace. |
| **🔬 Model insight** — **model cards**, **"why this prediction?"** explanations, **batch predictions** from a CSV, **"try all algorithms"** tuning, **data checks** before training, and **alerts or retrains when live accuracy falls**. | **✨ Optional extras** — **insights** and an **assistant** backed by the AI service you connect (Claude, OpenAI, Gemini, Vertex AI or any OpenAI-compatible server), a **JupyterLab** workspace, and **feature switches** to turn every optional part on or off. |

## What's new in 1.1

Version 1.1 is being finished on the `duet/*` branches and is not released yet; see
[`docs/STATUS.md`](docs/STATUS.md). It adds, each as a part an admin can switch on or off under
**Settings → Features**:

- **See what is happening:** the [system map](docs/user-guide.md#system-map) and the
  [Live](docs/user-guide.md#live) page; [lineage](docs/user-guide.md#lineage) of every version; a
  [Simulate drift](docs/user-guide.md#simulate-drift) button for demonstrations.
- **Safer approvals:** [shadow tests](docs/user-guide.md#shadow-tests) of a challenger on live
  traffic, which the promotion gate can require; [data checks](docs/user-guide.md#data-checks-before-training)
  before training; [alerts or retrains when live accuracy falls](docs/user-guide.md#when-live-accuracy-falls).
- **Better models and explanations:** [try all algorithms](docs/user-guide.md#try-all-algorithms),
  [model cards](docs/user-guide.md#model-cards), ["why this prediction?"](docs/user-guide.md#why-this-prediction)
  and [batch predictions](docs/user-guide.md#batch-predictions).
- **Connecting:** API keys with access levels and expiry, the
  [Connect page and Python client](docs/user-guide.md#connecting-your-own-programs), and a read-only
  [MCP server](docs/user-guide.md#asking-an-ai-tool) for AI tools (off by default).
- **AI help (off by default):** [insights and an assistant](docs/user-guide.md#ai-in-the-console)
  that use the AI service you connect; nothing is sent anywhere until an admin connects one. An
  optional [JupyterLab workspace](docs/user-guide.md#notebooks).
- **A complete [user guide](docs/user-guide.md)** covering every screen, with
  [troubleshooting](docs/user-guide.md#troubleshooting) per feature.

The full list is in the [changelog](CHANGELOG.md).

## Architecture

```mermaid
flowchart LR
  subgraph Clients
    UI["Web console<br/>React + TypeScript"]
    M2M["curl · Python · CI<br/>X-API-Key"]
  end
  subgraph CP["Control plane"]
    API["API<br/>FastAPI"]
    W["Worker<br/>jobs + scheduler"]
  end
  subgraph State
    PG[("Postgres<br/>app DB + MLflow DB")]
    MLF["MLflow 3<br/>tracking + registry"]
    S3[("RustFS<br/>S3 artifacts")]
  end
  UI -- "/api/v1 (JWT)" --> API
  M2M --> API
  API <--> PG
  W <--> PG
  API <--> MLF
  W <--> MLF
  MLF --> PG
  MLF --> S3
```

The **API** serves the console and machine clients, logs every prediction and enqueues work.
The **worker** claims jobs (train, drift check, retrain pipeline, traffic simulation) from a
database-backed queue and runs the policy scheduler. **MLflow** is the system of record for
runs and model versions; **RustFS** — or any S3-compatible store such as MinIO or AWS S3 —
holds the artifacts. Without Docker, the same code runs on SQLite and a local MLflow store
with the worker inside the API process. Details: [architecture](docs/architecture.md).

## Quickstart in 60 seconds

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine
with Compose v2) and Git. Give Docker at least 4 GB of memory.

```bash
git clone https://github.com/sashwati2309/mlops-platform.git driftwise
cd driftwise
make demo                    # macOS / Linux
```

```powershell
git clone https://github.com/sashwati2309/mlops-platform.git driftwise
cd driftwise
.\scripts\dev.ps1 demo       # Windows PowerShell
```

The first run builds the images (a few minutes), starts the stack, seeds two weeks of demo
history and keeps simulated traffic flowing. Then open **<http://localhost:3000>** and sign in:

| Email | Password | Role |
|---|---|---|
| `admin@driftwise.dev` | `driftwise` | admin |
| `editor@driftwise.dev` · `viewer@driftwise.dev` | `driftwise` | editor · viewer (demo data only) |

Every service is published on localhost only (`DRIFTWISE_BIND_ADDRESS=127.0.0.1`):

| Service | URL | Sign-in |
|---|---|---|
| Web console | <http://localhost:3000> | the accounts above |
| API docs (Swagger UI) | <http://localhost:8000/api/docs> | bearer token or API key |
| MLflow UI | <http://localhost:5000> | none — keep it private |
| Object storage console (RustFS) | <http://localhost:9001/rustfs/console/> | `driftwise` / `driftwise-dev-password` |

Check the stack with `make smoke` (Windows: `.\scripts\smoke.ps1`); stop it with `make down`
(data is kept) or `make clean` (asks first, then deletes all data).

> [!WARNING]
> These are public development defaults. Change them before anyone else can reach the stack —
> see the [configuration reference](docs/configuration.md) and [SECURITY.md](SECURITY.md).

**No Docker?** The helper scripts run the backend on SQLite with an in-process worker and the
console with hot reload, seeded with the same demo history:

```bash
make setup && make dev-demo                                  # macOS / Linux
```

```powershell
.\scripts\dev.ps1 setup; .\scripts\dev.ps1 dev-demo           # Windows PowerShell
```

The API answers on <http://localhost:8000> and the console on <http://localhost:5173> (seeding
takes about 20 s on the first start and is skipped afterwards); `make dev` starts the same two
servers with an empty workspace. By hand, the backend part is:

```bash
cd backend && python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -c requirements-dev.lock -e ".[dev]"
driftwise dev --demo         # API on http://localhost:8000, seeded in ~20 s
# in a second terminal
cd frontend && npm ci && npm run dev    # console on http://localhost:5173
```

Or try the console with **no backend at all**: `cd frontend && npm ci && npm run dev:mock`.

Next: the [setup guide](docs/setup-guide.md) (per-OS details and troubleshooting) and the
[tour in 10 minutes](docs/user-guide.md#tour-in-10-minutes) of the user guide.

## Screenshots

The screenshots and the demo tour are generated from the console's built-in demo data (mock
mode, `npm run dev:mock`): a three-model story with a pinned clock. `make demo` seeds a similar
but smaller story on the real backend (two models), so names and numbers differ there.

<p align="center">
  <img src="docs/assets/hero-dark.png" alt="Driftwise console overview in the dark theme" width="900">
</p>

| Dark | Light |
|---|---|
| ![Overview, dark theme](docs/assets/screenshots/overview-dark.png) | ![Overview, light theme](docs/assets/screenshots/overview-light.png) |
| **Overview** — KPIs, closed-loop status, traffic, model health | |
| ![Model detail, dark theme](docs/assets/screenshots/model-detail-dark.png) | ![Model detail, light theme](docs/assets/screenshots/model-detail-light.png) |
| **Model detail** — champion vs challenger, live accuracy vs offline | |
| ![Drift report, dark theme](docs/assets/screenshots/drift-report-dark.png) | ![Drift report, light theme](docs/assets/screenshots/drift-report-light.png) |
| **Drift report** — PSI, KS and JS per feature with reference vs current histograms | |
| ![Version comparison, dark theme](docs/assets/screenshots/compare-dark.png) | ![Version comparison, light theme](docs/assets/screenshots/compare-light.png) |
| **Compare** — metric deltas, parameter diff, overlaid feature importance | |
| ![Playground, dark theme](docs/assets/screenshots/playground-dark.png) | ![Job detail, light theme](docs/assets/screenshots/job-detail-light.png) |
| **Playground** — schema-driven inputs, probabilities, feedback, code snippets | **Job detail** — live logs, the promotion-gate decision and its guardrail checks |

<p align="center">
  <img src="docs/assets/screenshots/overview-mobile-dark.png" alt="Overview on a phone" width="260">
  &nbsp;&nbsp;
  <img src="docs/assets/screenshots/playground-mobile-dark.png" alt="Playground on a phone" width="260">
</p>

Every screen, in both themes, is in the [user guide](docs/user-guide.md).

## Tech stack

| Layer | Technologies |
|---|---|
| ML core | Python 3.11/3.12, scikit-learn, pandas, NumPy, SciPy, MLflow 3 (aliases, skops serialisation) |
| Control plane | FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, Typer CLI, bcrypt + JWT, Prometheus client |
| Web console | React 19, TypeScript (strict), Vite, Tailwind CSS v4, Radix (shadcn-style), TanStack Query v5, React Router v7, Recharts, cmdk, motion, react-hook-form + zod, MSW |
| Data & storage | PostgreSQL 16 (SQLite in dev mode), MLflow tracking server, RustFS (S3-compatible) |
| Platform | Multi-stage non-root Docker images, Docker Compose with health-gated start-up, nginx, optional Caddy TLS overlay |
| Quality | pytest + coverage, Vitest + Testing Library + axe-core, Playwright, Ruff, mypy, ESLint, Prettier, pre-commit, GitHub Actions, Dependabot |

## Project structure

```text
.
├── backend/                    Python package `driftwise`
│   ├── src/driftwise/
│   │   ├── core/               pure ML library: schema, datasets, training, evaluation,
│   │   │                       drift, promotion, registry (MLflow), simulator
│   │   ├── db/                 SQLAlchemy models, sessions, packaged Alembic migrations
│   │   ├── services/           business logic: auth, models, serving, monitoring, jobs, seed …
│   │   ├── api/                FastAPI app factory, routers, schemas, middleware
│   │   ├── worker/             job runner, handlers, policy scheduler
│   │   ├── cli.py              the `driftwise` command
│   │   └── config.py           settings (DRIFTWISE_* environment variables)
│   └── tests/                  unit/ (core, api) and integration/
├── clients/python/             Python client for the API, and the MCP server for AI tools
├── frontend/                   React console
│   ├── src/                    pages/, components/, lib/api (typed client), mocks/ (MSW)
│   └── e2e/                    Playwright specs
├── docker/                     Dockerfiles, nginx templates, MLflow image, Caddy overlay, Postgres init
├── docker-compose.yml          the full stack (+ `demo`, `mcp` and `notebooks` profiles)
├── notebooks/                  example notebooks for the optional JupyterLab workspace
├── scripts/                    dev.sh / dev.ps1 (same commands), smoke and demo-story scripts, docs link check
├── docs/                       guides, reference, architecture, ADRs, showcase
├── .github/                    CI and release workflows, issue/PR templates, Dependabot
└── Makefile                    `make help` lists every command
```

## Testing

Every change is linted, type-checked and tested before it is committed, and CI repeats it on
every pull request.

| Suite | Size | Coverage |
|---|---|---|
| Backend — pytest unit + integration, including the full closed loop, an RBAC matrix over every endpoint and security tests for every route | **774** passing (2 skipped) | **97 %** (branch) |
| Frontend — Vitest utilities, components, pages against MSW, axe accessibility audit | **255** passing tests | **91 %** lines |
| End-to-end — Playwright, desktop + mobile, mock API; axe checks on 18 pages in both themes, a console-clean sweep over 31 routes | **126** passing tests | — |
| Security — `pip-audit`, `bandit`, `npm audit` | CI job | — |
| Platform — compose configs, shellcheck, PowerShell parse, workflow lint, compose smoke test | CI jobs | — |

The backend suite also runs against PostgreSQL. Exact, dated numbers and how to run each suite:
[testing guide](docs/testing.md).

## Documentation

| Get started | Use it | Reference | Understand it |
|---|---|---|---|
| [Setup guide](docs/setup-guide.md) | [User guide](docs/user-guide.md) | [REST API](docs/api.md) · [OpenAPI](docs/api/openapi.json) | [Architecture](docs/architecture.md) |
| [Tour in 10 minutes](docs/user-guide.md#tour-in-10-minutes) | [Use cases](docs/use-cases.md) | [Configuration](docs/configuration.md) | [ML core & drift maths](docs/ml-core.md) |
| [Backend quick start](backend/README.md) | [Deployment](docs/deployment.md) · [Kubernetes](docs/kubernetes.md) | [CLI](backend/README.md#cli-reference) | [Design decisions (ADRs)](docs/adr/) |
| [Console quick start](frontend/README.md) | [Testing](docs/testing.md) · [Performance](docs/performance.md) | [Glossary](docs/glossary.md) | [Frontend architecture](docs/frontend.md) |

The full index, organised by purpose, is in [`docs/README.md`](docs/README.md).

## Roadmap

v1.0 focuses on **classification on tabular data**. Highlights of what comes next
(full plan in [`docs/ROADMAP.md`](docs/ROADMAP.md)):

- Alerts by email (Slack-compatible and generic webhooks are built in)
- Regression tasks and more model families
- Canary deployments (shadow tests arrive in 1.1)
- SSO (OIDC) and multi-tenant workspaces
- Published images, and hosting the [static demo](docs/deployment.md#static-demo)

## Contributing, security and license

- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md) — Conventional Commits, tests before
  every commit — and the [Code of Conduct](CODE_OF_CONDUCT.md).
- **Security:** please report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).
- **Changes:** [CHANGELOG.md](CHANGELOG.md).
- **License:** not chosen yet — the owner will add one. Until a `LICENSE` file is present, the
  default copyright rules apply (all rights reserved).

## Acknowledgements

Driftwise stands on excellent open-source work: [MLflow](https://mlflow.org/),
[scikit-learn](https://scikit-learn.org/), [FastAPI](https://fastapi.tiangolo.com/),
[SQLAlchemy](https://www.sqlalchemy.org/), [React](https://react.dev/),
[Tailwind CSS](https://tailwindcss.com/), [Radix UI](https://www.radix-ui.com/),
[TanStack Query](https://tanstack.com/query), [Recharts](https://recharts.org/),
[RustFS](https://rustfs.com/) and [PostgreSQL](https://www.postgresql.org/). The drift
statistics follow common practice in ML observability tools such as Evidently, Arize and
Fiddler (see [`docs/research.md`](docs/research.md)).
