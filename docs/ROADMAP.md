# Driftwise Roadmap — from side project to product

> This is the master task breakdown for turning `mlops-platform` into **Driftwise**, a polished,
> portfolio-grade MLOps product. Research behind the plan is in [`docs/research.md`](research.md);
> the technical contract is in [`docs/design/SPEC.md`](design/SPEC.md); progress is logged task by
> task in [`docs/HANDOFF.md`](HANDOFF.md).

## How to read this

* Tasks have IDs (`P1-03`). Each lists **what**, **acceptance criteria** (AC) and **depends on**.
* Phases 1–4 run in parallel workstreams; Phase 5 depends on all of them; Phase 7 (commercial) is last on purpose.
* Every task ends with: tests written and run, dry run of any script/CLI/compose change,
  a Conventional Commit with a `Tests:` section, a `docs/HANDOFF.md` entry, and docs updated.
* Status: ⬜ not started · 🟦 in progress · ✅ done · ⏭ deferred (post v1.0)

## Pull request plan (stacked)

| # | Branch | Contents | Base |
|---|---|---|---|
| 1 | `polish/01-foundation` | Research, roadmap, spec, handoff log, repo restructure, tooling | `master` |
| 2 | `polish/02-backend` | ML core, control-plane API, worker, closed loop, backend tests | #1 |
| 3 | `polish/03-frontend` | Web console, mock mode, frontend tests | #2 |
| 4 | `release/04-platform` | Docker, compose, one-command setup, CI/CD, repo hygiene | #3 |
| 5 | `release/05-docs-demo` | E2E tests, screenshots/GIF, README, guides, use cases | #4 |
| 6 | `release/06-commercial` | Licensing options, pitch, pricing (files only) | #5 |

Merge in order 1 → 6. Each PR is reviewable on its own and keeps the build green.

---

## Phase 0 — Research & foundation (`polish/01-foundation`)

| ID | Task | Acceptance criteria | Depends |
|---|---|---|---|
| P0-01 ✅ | Audit the existing code | Gaps listed in `docs/research.md` §1 with file references | — |
| P0-02 ✅ | Research comparable products (MLflow, W&B, ClearML, ZenML, Arize, Fiddler, Evidently, Seldon, BentoML, Vertex AI) | Feature matrix + presentation patterns + sources in `docs/research.md` | — |
| P0-03 ✅ | Define product: name, positioning, v1.0 scope | `docs/design/SPEC.md` §1 | P0-02 |
| P0-04 ✅ | Technical spec & API contract | `docs/design/SPEC.md` complete; every endpoint, table, core function typed | P0-03 |
| P0-05 ✅ | Roadmap (this file) + handoff log | Phases, tasks, AC, dependencies, PR plan | P0-04 |
| P0-06 ✅ | Repo hygiene baseline | `.gitignore`, `.editorconfig`, `.gitattributes` (LF, CRLF for PowerShell); legacy `src/`, `docker/` and `misc` are removed in the PR that lands their replacement (PR 2 and PR 4) so every PR stays runnable | P0-04 |
| P0-07 ✅ | Architecture decision records | `docs/adr/0001..0006` (aliases over stages, own drift engine, DB-backed job queue, React console, Postgres+MinIO, monorepo) | P0-04 |

### Legacy → new mapping
| Legacy file | Replacement | Fix |
|---|---|---|
| `src/training/train.py` | `core/training.py`, `services/training.py` | Trains on reference **+ labeled production data**; never overwrites reference; multiple algorithms |
| `src/promotion/evaluate_promote.py` | `core/promotion.py`, `core/registry.py` | Aliases (`champion`/`challenger`) instead of deprecated stages; runs automatically after every training |
| `src/inference/main.py` | `api/routers/predict.py`, `services/serving.py` | Lazy load + hot reload; no crash without a champion; one DB insert per prediction instead of one MLflow run |
| `src/monitoring/detect_drift.py` | `core/drift.py`, `services/monitoring.py` | Native KS + PSI + JS per feature, stored history, windowed, schedulable |
| `src/automation/retrain_if_drift.py` | `worker/` scheduler + `retrain_pipeline` job | No shelling out to Docker; full drift → retrain → promote loop |
| `src/dashboard/app.py` (Streamlit) | `frontend/` React console | Product-grade UI |
| `src/api/*` (empty skeleton) | `api/` | Real control plane |
| `docker-compose.yml` | rewritten | Named volumes (no `D:/` path), healthchecks, env-driven secrets, bucket auto-created |
| `docker/Dockerfile.inference` typo `MLFOW_REGISTRY_URI` | removed | Single backend image |

---

## Phase 1 — ML core & closed loop (`polish/02-backend`, workstream A)

| ID | Task | Acceptance criteria | Depends |
|---|---|---|---|
| P1-01 ✅ | Python package scaffold (`backend/pyproject.toml`, src layout, ruff, mypy, pytest config) | `pip install -e backend[dev]` works on Python 3.11–3.12; `ruff`, `mypy`, `pytest` run clean | P0-06 |
| P1-02 ✅ | `core/schema.py` | Validation errors list every bad column; label encode/decode round-trips; 100% unit coverage | P1-01 |
| P1-03 ✅ | `core/datasets.py` builtins (iris, wine, breast_cancer) + profiling + `build_training_frame` | snake_case features with units; feedback merge respects `max_feedback_fraction`; `_source` column | P1-02 |
| P1-04 ✅ | `core/training.py` + `core/evaluation.py` (RF, GBM, LogReg) | Deterministic with seed; metrics accuracy/F1/precision/recall/log-loss/ROC-AUC; confusion matrix; normalised feature importance | P1-03 |
| P1-05 ✅ | `core/drift.py` (KS, PSI, JS, histograms, prediction drift) | Known-shift fixtures detected, identical data not flagged, JSON-safe output, property tests for PSI ≥ 0 | P1-02 |
| P1-06 ✅ | `core/promotion.py` | All five reason codes covered; lower-is-better metrics supported | P1-01 |
| P1-07 ✅ | `core/registry.py` MLflow wrapper with aliases | Integration test against a temp sqlite MLflow: log → challenger → promote → previous → rollback; artifacts readable | P1-04 |
| P1-08 ✅ | `core/simulate.py` traffic generator | Drift parameter measurably increases PSI; reproducible with seed | P1-05 |
| P1-09 ✅ | Optional Evidently HTML export behind `[evidently]` extra | Skipped cleanly when extra not installed | P1-05 |

## Phase 2 — Control-plane API & worker (`polish/02-backend`, workstream B)

| ID | Task | Acceptance criteria | Depends |
|---|---|---|---|
| P2-01 ✅ | Settings, logging (JSON option), app factory, error envelope | `create_app()` with lifespan; errors follow SPEC §7 | P1-01 |
| P2-02 ✅ | DB models, session, Alembic initial migration | `alembic upgrade head` on SQLite and Postgres; tests use a fresh DB per test | P2-01 |
| P2-03 ✅ | Auth: password hashing, JWT, API keys, RBAC deps, bootstrap admin | 401/403 matrix tested for each role; API key last_used updated; keys hashed | P2-02 |
| P2-04 ✅ | Users & API-key endpoints | CRUD with guards (cannot delete self, last admin) | P2-03 |
| P2-05 ✅ | Models & versions endpoints (list, detail, create, versions, compare, promote, rollback) | Matches SPEC §7.4; events emitted | P2-03, P1-07 |
| P2-06 ✅ | Serving: model cache with alias hot-reload, predict (single/batch), prediction log | No crash without champion (409); promotion visible to serving within TTL; p95 < 20 ms locally for single row | P2-05 |
| P2-07 ✅ | Feedback endpoints + live performance series | Labels accept class name or index; accuracy series correct on fixture | P2-06 |
| P2-08 ✅ | Job queue (DB-backed, atomic claim), worker loop, cancel, logs capture | Two workers never run the same job (test); failed job stores traceback; logs stream into `jobs.logs` | P2-02 |
| P2-09 ✅ | Job handlers: train, drift_check, retrain_pipeline, simulate_traffic, seed_demo | Full closed loop integration test: seed → traffic with drift → drift detected → retrain on feedback → promotion decision | P2-08, P1-* |
| P2-10 ✅ | Scheduler for policies | Enqueues drift checks per interval; no duplicate queued jobs per model | P2-09 |
| P2-11 ✅ | Monitoring endpoints (reports, report detail, timeline, summary, check) | Matches SPEC §7.8 | P2-09 |
| P2-12 ✅ | Datasets: upload (validated), profile, preview, set reference | Bad CSV → 422 with column list; files stored under `DATA_DIR` | P2-02 |
| P2-13 ✅ | Policies & events endpoints | Policy validation (ranges); events filter + pagination | P2-02 |
| P2-14 ✅ | Overview + traffic aggregation endpoints | Aggregations correct on fixture data for SQLite and Postgres | P2-06 |
| P2-15 ✅ | System info/health, `/healthz`, `/readyz`, Prometheus `/metrics` | Health reports each component; metrics scrapeable | P2-01 |
| P2-16 ✅ | CLI (`driftwise api|worker|dev|seed|train|promote|drift|simulate|create-user|export-openapi`) | Each command has `--help` and a smoke test | P2-09 |
| P2-17 ✅ | Demo seed: two models (iris, breast-cancer), history of versions, traffic with drift, labels, events | `driftwise seed --demo` on an empty stack produces a rich console in < 2 min | P2-09 |
| P2-18 ✅ | Backend test suite & coverage | ≥ 85% line coverage; unit + integration; runs in < 3 min | all P2 |

## Phase 3 — Web console (`polish/03-frontend`, workstream C)

| ID | Task | Acceptance criteria | Depends |
|---|---|---|---|
| P3-01 ✅ | Scaffold: Vite, React 19, TS strict, Tailwind v4, ESLint, Prettier, Vitest, path aliases | `npm run lint/typecheck/test/build` clean | P0-04 |
| P3-02 ✅ | Design system: tokens (light/dark), typography (Inter, JetBrains Mono), UI primitives (button, card, badge, table, tabs, dialog, dropdown, tooltip, select, input, switch, skeleton, toast) | Storybook-style `/__ui` dev page; AA contrast in both themes | P3-01 |
| P3-03 ✅ | App shell: collapsible sidebar, top bar, breadcrumbs, theme toggle, ⌘K command palette, mobile drawer | Works at 375 px and 1440 px; keyboard accessible | P3-02 |
| P3-04 ✅ | Typed API client + TanStack Query hooks + auth (login, token storage, 401 handling, role-aware UI) | Types mirror SPEC §7; unauthorised users redirected | P3-01 |
| P3-05 ✅ | Mock mode (MSW) with deterministic, realistic fixtures for every endpoint | `VITE_API_MOCK=true npm run dev` shows a fully populated console | P3-04 |
| P3-06 ✅ | Login page | Branded, animated, error states, demo credentials hint in demo mode | P3-03 |
| P3-07 ✅ | Overview dashboard: KPI cards with sparklines, traffic chart, model health grid, activity feed | Loading skeletons + empty states | P3-05 |
| P3-08 ✅ | Models list + create-model dialog | Search/filter; create from builtin dataset with "train now" | P3-05 |
| P3-09 ✅ | Model detail: header (champion/challenger), tabs overview/versions/monitoring/predictions/policy | Promote/rollback with confirm dialog + reason | P3-08 |
| P3-10 ✅ | Version detail: metrics, confusion matrix heatmap, feature importance, params, lineage | | P3-09 |
| P3-11 ✅ | Version compare: side-by-side metrics with deltas, param diff, overlaid importance | | P3-10 |
| P3-12 ✅ | Experiments & runs: filterable table, metric scatter/bars, run detail with metric history | | P3-05 |
| P3-13 ✅ | Jobs: list with live status, launch-job dialog (train/drift/retrain/simulate), job detail with live logs and progress | Polls while running; cancel | P3-05 |
| P3-14 ✅ | Monitoring: fleet summary, drift timeline, feature × time heatmap, report detail with per-feature histograms (reference vs current) | | P3-05 |
| P3-15 ✅ | Playground: schema-driven predict form with sliders, sample presets, probability bars, recent predictions stream, label feedback inline, curl/Python snippet | | P3-05 |
| P3-16 ✅ | Datasets: upload with drag-and-drop + validation feedback, dataset profile, preview table | | P3-05 |
| P3-17 ✅ | Activity log with filters; Settings (profile, appearance, API keys with copy-once dialog, users admin, system status) | | P3-05 |
| P3-18 ✅ | Polish pass: motion, empty states, 404, error boundary, favicon/logo, OG image, responsive QA, a11y audit (axe) | No axe violations on key pages | all P3 |
| P3-19 ✅ | Frontend tests: unit (utils/hooks), component (RTL), page tests against MSW | ≥ 70% coverage of `src/` | all P3 |

## Phase 4 — Platform, DevEx & CI (`release/04-platform`, workstream D)

| ID | Task | Acceptance criteria | Depends |
|---|---|---|---|
| P4-01 ✅ | `docker/backend.Dockerfile` (multi-stage, non-root, healthcheck) | Image builds; `driftwise --help` runs | P1-01 |
| P4-02 ✅ | `docker/frontend.Dockerfile` (build → nginx, SPA fallback, `/api` proxy, gzip, cache headers) | Image builds; SPA deep links work | P3-01 |
| P4-03 ✅ | `docker/mlflow.Dockerfile` (MLflow 3.x + psycopg + boto3) | Server healthy against Postgres + S3 object store (RustFS) | — |
| P4-04 ✅ | `docker-compose.yml` rewrite: postgres, objectstore (RustFS), objectstore-init, mlflow, api, worker, web; `demo` profile (seed + simulator); healthchecks; named volumes; `.env.example` | `docker compose up` from clean clone works on Linux; no host-specific paths | P4-01..03 |
| P4-05 ✅ | One-command scripts: `Makefile`, `scripts/dev.sh`, `scripts/dev.ps1` (up, demo, down, logs, test, lint, dev without Docker) | Each target dry-run; PowerShell parity documented | P4-04 |
| P4-06 ✅ | CI: backend (ruff, mypy, pytest + coverage on 3.11/3.12), frontend (lint, typecheck, vitest coverage, build), docker build, compose smoke test | All jobs green on the PR | P1–P3 |
| P4-07 ✅ | Repo hygiene: pre-commit, Dependabot, issue/PR templates, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG | Present and linked from README | — |
| P4-08 ✅ | Release workflow (tag → build images → GitHub release notes) — **prepared, not triggered** | Workflow lint passes; no publish without a tag | P4-06 |

## Phase 5 — Quality, docs & demo (`release/05-docs-demo`)

| ID | Task | Acceptance criteria | Depends |
|---|---|---|---|
| P5-01 | Playwright E2E: login, overview, train → promote, predict + feedback, drift report, settings (mock mode in CI; real stack locally) | Green in CI with traces on failure | P3, P4 |
| P5-02 | Full-stack smoke test script against Docker compose | `scripts/smoke.sh` / `.ps1`: health, login, predict, drift check | P4-04 |
| P5-03 | Screenshots (light + dark) and demo GIF generated by script | `docs/assets/` refreshed by `npm run screenshots` | P5-01 |
| P5-04 | README rewrite: hero, badges, GIF, features, architecture diagram, quickstart, tech stack, roadmap | Renders well on GitHub; quickstart verified | P5-03 |
| P5-05 | **Setup guide** (`docs/setup-guide.md`): Windows (PowerShell), macOS, Linux; Docker and no-Docker; troubleshooting (incl. legacy MinIO/.env issues) | Steps dry-run on Linux; Windows commands reviewed | P4-05 |
| P5-06 | **User guide** (`docs/user-guide.md`): every screen and workflow with screenshots | | P5-03 |
| P5-07 | **Use cases** (`docs/use-cases.md`): personas, scenarios (fraud scoring, churn, quality control, credit risk, demand), how Driftwise handles each, limits | | — |
| P5-08 | Architecture docs (`docs/architecture.md`): components, data flow, closed loop sequence diagrams, data model ERD, security model | Mermaid diagrams render on GitHub | P2 |
| P5-09 | API reference (`docs/api.md` + exported `docs/api/openapi.json`) with curl/Python examples | Generated by `driftwise export-openapi`; examples tested | P2 |
| P5-10 | Configuration reference, deployment guide (single VM, cloud notes), operations runbook | | P4 |
| P5-11 | Testing guide (`docs/testing.md`) | How to run each suite, coverage, writing tests | P5-01 |
| P5-12 | LinkedIn/resume kit (`docs/showcase/`): project summary, resume bullets, LinkedIn post draft, talking points for interviews | Drafts only — nothing is posted | P5-04 |

## Phase 6 — Hardening (post-review, in the same PRs as fixes land)

| ID | Task | Acceptance criteria |
|---|---|---|
| P6-01 | Security review of auth, uploads, CORS, secrets | Findings fixed or documented in SECURITY.md |
| P6-02 | Performance check: predict latency, list endpoints with 10k predictions | Indexed queries; documented numbers |
| P6-03 | Cross-platform verification notes (Windows path handling, line endings, PowerShell scripts) | Documented in setup guide |

## Phase 7 — Commercial readiness (last, `release/06-commercial`)

| ID | Task | Acceptance criteria |
|---|---|---|
| P7-01 | Licensing options memo (`docs/commercial/licensing.md`): MIT vs Apache-2.0 vs BSL vs dual licensing, trade-offs for a future sale | Decision left to the owner |
| P7-02 | Product one-pager & pitch (`docs/commercial/pitch.md`) | |
| P7-03 | Pricing & packaging ideas (`docs/commercial/pricing.md`): open core, self-hosted license, support tiers | |
| P7-04 | Due-diligence pack checklist (`docs/commercial/due-diligence.md`): IP ownership, dependency licenses (generated list), architecture, test evidence | Third-party license inventory generated |
| P7-05 | Name/trademark check reminder and rename guide | One-line rebrand documented |

Nothing in Phase 7 is published, listed or posted anywhere; it is files in the repo only.

---

## Post-v1.0 backlog (⏭)
Kubernetes Helm chart · SSO (OIDC) · regression/LLM tasks · feature store integration · canary/shadow
deployments · alerting to Slack/email/webhooks · multi-tenant workspaces · hosted static demo.
