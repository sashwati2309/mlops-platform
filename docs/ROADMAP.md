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
* Status: ⬜ not started · 🟦 in progress · ✅ done · ⏭ deferred (post v1.0). The *Status* column
  names the branch and PR each finished task lives in.

## Pull request plan (stacked)

| # | Branch | Contents | Base | State |
|---|---|---|---|---|
| 1 | `polish/01-foundation` | Research, roadmap, spec, handoff log, ADRs, repo hygiene baseline | `master` | Open as draft PR #1 |
| 2 | `polish/02-backend` | ML core, control-plane API, worker, CLI, closed loop, backend tests; legacy `src/` removed | #1 | Open as draft PR #2 |
| 3 | `polish/03-frontend` | Web console, mock mode, frontend tests | #2 | Open as draft PR #3 |
| 4 | `duet/04-platform` | Docker, compose (RustFS object store), one-command setup, CI/CD, repo hygiene, real full-stack run (wave-1 `polish/04-platform` + wave-2 platform) | #3 | Open as draft PR #4 |
| 5 | `duet/05-docs-demo` | Hardening, E2E tests, screenshots and demo tour, README, guides, use cases, plus the wave-3 follow-up fixes, the independent review and the wave-4 review fixes | 4 | Open as draft PR #5 |
| 7–11 | `release/05-docs-demo` … `release/10-helm` | Reliability fixes and Wave 6, one topic each | 4 → 11 | Open as draft PRs #7–#11 |
| — | `release/v1.0-candidate` | **Everything above in one branch**, plus W6-05 and the final review | `master` | The branch to test and merge |

`polish/04-platform` (pushed, no PR) is the wave-1 state of PR 4 and is superseded by
`duet/04-platform`. The raw `wip/*` workstream branches are fully integrated and are not merged
on their own.

The candidate branch contains all the others: test and merge that one. The stacked PRs remain for
reading the work topic by topic.

---

## Phase 0 — Research & foundation (`polish/01-foundation`, PR #1) — ✅ done

| ID | Task | Acceptance criteria | Depends | Status |
|---|---|---|---|---|
| P0-01 | Audit the existing code | Gaps listed in `docs/research.md` §1 with file references | — | ✅ PR #1 `polish/01-foundation` |
| P0-02 | Research comparable products (MLflow, W&B, ClearML, ZenML, Arize, Fiddler, Evidently, Seldon, BentoML, Vertex AI) | Feature matrix + presentation patterns + sources in `docs/research.md` | — | ✅ PR #1 `polish/01-foundation` |
| P0-03 | Define product: name, positioning, v1.0 scope | `docs/design/SPEC.md` §1 | P0-02 | ✅ PR #1 `polish/01-foundation` |
| P0-04 | Technical spec & API contract | `docs/design/SPEC.md` complete; every endpoint, table, core function typed | P0-03 | ✅ PR #1 `polish/01-foundation` |
| P0-05 | Roadmap (this file) + handoff log | Phases, tasks, AC, dependencies, PR plan | P0-04 | ✅ PR #1 `polish/01-foundation` |
| P0-06 | Repo hygiene baseline | `.gitignore`, `.editorconfig`, `.gitattributes` (LF, CRLF for PowerShell); legacy `src/`, `docker/` and `misc` are removed in the PR that lands their replacement (PR 2 and PR 4) so every PR stays runnable | P0-04 | ✅ PR #1 `polish/01-foundation` |
| P0-07 | Architecture decision records | `docs/adr/0001..0006` (aliases over stages, own drift engine, DB-backed job queue, React console, Postgres + S3-compatible object storage — MinIO at the time, RustFS since wave 2 — monorepo) | P0-04 | ✅ PR #1 `polish/01-foundation` |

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

## Phase 1 — ML core & closed loop (`polish/02-backend`, PR #2, workstream `core`) — ✅ done

| ID | Task | Acceptance criteria | Depends | Status |
|---|---|---|---|---|
| P1-01 | Python package scaffold (`backend/pyproject.toml`, src layout, ruff, mypy, pytest config) | `pip install -e backend[dev]` works on Python 3.11–3.12; `ruff`, `mypy`, `pytest` run clean | P0-06 | ✅ PR #2 `polish/02-backend` |
| P1-02 | `core/schema.py` | Validation errors list every bad column; label encode/decode round-trips; 100% unit coverage | P1-01 | ✅ PR #2 `polish/02-backend` |
| P1-03 | `core/datasets.py` builtins (iris, wine, breast_cancer) + profiling + `build_training_frame` | snake_case features with units; feedback merge respects `max_feedback_fraction`; `_source` column | P1-02 | ✅ PR #2 `polish/02-backend` |
| P1-04 | `core/training.py` + `core/evaluation.py` (RF, GBM, LogReg) | Deterministic with seed; metrics accuracy/F1/precision/recall/log-loss/ROC-AUC; confusion matrix; normalised feature importance | P1-03 | ✅ PR #2 `polish/02-backend` |
| P1-05 | `core/drift.py` (KS, PSI, JS, histograms, prediction drift) | Known-shift fixtures detected, identical data not flagged, JSON-safe output, property tests for PSI ≥ 0 | P1-02 | ✅ PR #2 `polish/02-backend` |
| P1-06 | `core/promotion.py` | All five reason codes covered; lower-is-better metrics supported | P1-01 | ✅ PR #2 `polish/02-backend` |
| P1-07 | `core/registry.py` MLflow wrapper with aliases | Integration test against a temp sqlite MLflow: log → challenger → promote → previous → rollback; artifacts readable | P1-04 | ✅ PR #2 `polish/02-backend` |
| P1-08 | `core/simulate.py` traffic generator | Drift parameter measurably increases PSI; reproducible with seed | P1-05 | ✅ PR #2 `polish/02-backend` |
| P1-09 | Optional Evidently HTML export behind `[evidently]` extra | Skipped cleanly when extra not installed | P1-05 | ✅ PR #2 `polish/02-backend` |

## Phase 2 — Control-plane API & worker (`polish/02-backend`, PR #2, workstream `api`) — ✅ done

| ID | Task | Acceptance criteria | Depends | Status |
|---|---|---|---|---|
| P2-01 | Settings, logging (JSON option), app factory, error envelope | `create_app()` with lifespan; errors follow SPEC §7 | P1-01 | ✅ PR #2 `polish/02-backend` |
| P2-02 | DB models, session, Alembic initial migration | `alembic upgrade head` on SQLite and Postgres; tests use a fresh DB per test | P2-01 | ✅ PR #2 `polish/02-backend` |
| P2-03 | Auth: password hashing, JWT, API keys, RBAC deps, bootstrap admin | 401/403 matrix tested for each role; API key last_used updated; keys hashed | P2-02 | ✅ PR #2 `polish/02-backend` |
| P2-04 | Users & API-key endpoints | CRUD with guards (cannot delete self, last admin) | P2-03 | ✅ PR #2 `polish/02-backend` |
| P2-05 | Models & versions endpoints (list, detail, create, versions, compare, promote, rollback) | Matches SPEC §7.4; events emitted | P2-03, P1-07 | ✅ PR #2 `polish/02-backend` |
| P2-06 | Serving: model cache with alias hot-reload, predict (single/batch), prediction log | No crash without champion (409); promotion visible to serving within TTL; p95 < 20 ms locally for single row | P2-05 | ✅ PR #2 `polish/02-backend` |
| P2-07 | Feedback endpoints + live performance series | Labels accept class name or index; accuracy series correct on fixture | P2-06 | ✅ PR #2 `polish/02-backend` |
| P2-08 | Job queue (DB-backed, atomic claim), worker loop, cancel, logs capture | Two workers never run the same job (test); failed job stores traceback; logs stream into `jobs.logs` | P2-02 | ✅ PR #2 `polish/02-backend` |
| P2-09 | Job handlers: train, drift_check, retrain_pipeline, simulate_traffic, seed_demo | Full closed loop integration test: seed → traffic with drift → drift detected → retrain on feedback → promotion decision | P2-08, P1-* | ✅ PR #2 `polish/02-backend` |
| P2-10 | Scheduler for policies | Enqueues drift checks per interval; no duplicate queued jobs per model | P2-09 | ✅ PR #2 `polish/02-backend` |
| P2-11 | Monitoring endpoints (reports, report detail, timeline, summary, check) | Matches SPEC §7.8 | P2-09 | ✅ PR #2 `polish/02-backend` |
| P2-12 | Datasets: upload (validated), profile, preview, set reference | Bad CSV → 422 with column list; files stored under `DATA_DIR` | P2-02 | ✅ PR #2 `polish/02-backend` |
| P2-13 | Policies & events endpoints | Policy validation (ranges); events filter + pagination | P2-02 | ✅ PR #2 `polish/02-backend` |
| P2-14 | Overview + traffic aggregation endpoints | Aggregations correct on fixture data for SQLite and Postgres | P2-06 | ✅ PR #2 `polish/02-backend` |
| P2-15 | System info/health, `/healthz`, `/readyz`, Prometheus `/metrics` | Health reports each component; metrics scrapeable | P2-01 | ✅ PR #2 `polish/02-backend` |
| P2-16 | CLI (`driftwise api\|worker\|dev\|seed\|train\|promote\|drift\|simulate\|create-user\|export-openapi`) | Each command has `--help` and a smoke test | P2-09 | ✅ PR #2 `polish/02-backend` |
| P2-17 | Demo seed: two models (iris, breast-cancer), history of versions, traffic with drift, labels, events | `driftwise seed --demo` on an empty stack produces a rich console in < 2 min | P2-09 | ✅ PR #2 `polish/02-backend` |
| P2-18 | Backend test suite & coverage | ≥ 85% line coverage; unit + integration; runs in < 3 min | all P2 | ✅ PR #2 `polish/02-backend` |

## Phase 3 — Web console (`polish/03-frontend`, PR #3, workstream `web`) — ✅ done

| ID | Task | Acceptance criteria | Depends | Status |
|---|---|---|---|---|
| P3-01 | Scaffold: Vite, React 19, TS strict, Tailwind v4, ESLint, Prettier, Vitest, path aliases | `npm run lint/typecheck/test/build` clean | P0-04 | ✅ PR #3 `polish/03-frontend` |
| P3-02 | Design system: tokens (light/dark), typography (Inter, JetBrains Mono), UI primitives (button, card, badge, table, tabs, dialog, dropdown, tooltip, select, input, switch, skeleton, toast) | Storybook-style `/__ui` dev page; AA contrast in both themes | P3-01 | ✅ PR #3 `polish/03-frontend` |
| P3-03 | App shell: collapsible sidebar, top bar, breadcrumbs, theme toggle, ⌘K command palette, mobile drawer | Works at 375 px and 1440 px; keyboard accessible | P3-02 | ✅ PR #3 `polish/03-frontend` |
| P3-04 | Typed API client + TanStack Query hooks + auth (login, token storage, 401 handling, role-aware UI) | Types mirror SPEC §7; unauthorised users redirected | P3-01 | ✅ PR #3 `polish/03-frontend` |
| P3-05 | Mock mode (MSW) with deterministic, realistic fixtures for every endpoint | `VITE_API_MOCK=true npm run dev` shows a fully populated console | P3-04 | ✅ PR #3 `polish/03-frontend` |
| P3-06 | Login page | Branded, animated, error states, demo credentials hint in demo mode | P3-03 | ✅ PR #3 `polish/03-frontend` |
| P3-07 | Overview dashboard: KPI cards with sparklines, traffic chart, model health grid, activity feed | Loading skeletons + empty states | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-08 | Models list + create-model dialog | Search/filter; create from builtin dataset with "train now" | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-09 | Model detail: header (champion/challenger), tabs overview/versions/monitoring/predictions/policy | Promote/rollback with confirm dialog + reason | P3-08 | ✅ PR #3 `polish/03-frontend` |
| P3-10 | Version detail: metrics, confusion matrix heatmap, feature importance, params, lineage | | P3-09 | ✅ PR #3 `polish/03-frontend` |
| P3-11 | Version compare: side-by-side metrics with deltas, param diff, overlaid importance | | P3-10 | ✅ PR #3 `polish/03-frontend` |
| P3-12 | Experiments & runs: filterable table, metric scatter/bars, run detail with metric history | | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-13 | Jobs: list with live status, launch-job dialog (train/drift/retrain/simulate), job detail with live logs and progress | Polls while running; cancel | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-14 | Monitoring: fleet summary, drift timeline, feature × time heatmap, report detail with per-feature histograms (reference vs current) | | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-15 | Playground: schema-driven predict form with sliders, sample presets, probability bars, recent predictions stream, label feedback inline, curl/Python snippet | | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-16 | Datasets: upload with drag-and-drop + validation feedback, dataset profile, preview table | | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-17 | Activity log with filters; Settings (profile, appearance, API keys with copy-once dialog, users admin, system status) | | P3-05 | ✅ PR #3 `polish/03-frontend` |
| P3-18 | Polish pass: motion, empty states, 404, error boundary, favicon/logo, OG image, responsive QA, a11y audit (axe) | No axe violations on key pages | all P3 | ✅ PR #3 `polish/03-frontend` |
| P3-19 | Frontend tests: unit (utils/hooks), component (RTL), page tests against MSW | ≥ 70% coverage of `src/` | all P3 | ✅ PR #3 `polish/03-frontend` |

## Phase 4 — Platform, DevEx & CI (`duet/04-platform`, PR 4, workstreams `infra` + `platform`) — ✅ done

| ID | Task | Acceptance criteria | Depends | Status |
|---|---|---|---|---|
| P4-01 | `docker/backend.Dockerfile` (multi-stage, non-root, healthcheck) | Image builds; `driftwise --help` runs | P1-01 | ✅ PR 4 `duet/04-platform` |
| P4-02 | `docker/frontend.Dockerfile` (build → nginx, SPA fallback, `/api` proxy, gzip, cache headers) | Image builds; SPA deep links work | P3-01 | ✅ PR 4 `duet/04-platform` |
| P4-03 | `docker/mlflow.Dockerfile` (MLflow 3.x + psycopg + boto3) | Server healthy against Postgres + S3 object store (RustFS) | — | ✅ PR 4 `duet/04-platform` |
| P4-04 | `docker-compose.yml` rewrite: postgres, objectstore (RustFS), objectstore-init, mlflow, api, worker, web; `demo` profile (seed + simulator); healthchecks; named volumes; `.env.example` | `docker compose up` from clean clone works on Linux; no host-specific paths | P4-01..03 | ✅ PR 4 `duet/04-platform` |
| P4-05 | One-command scripts: `Makefile`, `scripts/dev.sh`, `scripts/dev.ps1` (up, demo, down, logs, test, lint, dev without Docker) | Each target dry-run; PowerShell parity documented | P4-04 | ✅ PR 4 `duet/04-platform` |
| P4-06 | CI: backend (ruff, mypy, pytest + coverage on 3.11/3.12), frontend (lint, typecheck, vitest coverage, build), docker build, compose smoke test | All jobs green on the PR | P1–P3 | ✅ PR 4 `duet/04-platform` |
| P4-07 | Repo hygiene: pre-commit, Dependabot, issue/PR templates, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG | Present and linked from README | — | ✅ PR 4 `duet/04-platform` |
| P4-08 | Release workflow (tag → build images → GitHub release notes) — **prepared, not triggered** | Workflow lint passes; no publish without a tag | P4-06 | ✅ PR 4 `duet/04-platform` |

## Phase 5 — Quality, docs & demo (`duet/05-docs-demo`, PR 5, workstreams `e2e` + `docs`) — ✅ done

| ID | Task | Acceptance criteria | Depends | Status |
|---|---|---|---|---|
| P5-01 | Playwright E2E: login, overview, train → promote, predict + feedback, drift report, settings (mock mode in CI; real stack locally) | Green in CI with traces on failure | P3, P4 | ✅ PR 5 `duet/05-docs-demo` |
| P5-02 | Full-stack smoke test script against Docker compose | `scripts/smoke.sh` / `.ps1`: health, login, predict, drift check | P4-04 | ✅ PR 4 `duet/04-platform` (smoke covers health, readiness, login, models, predict; drift checks are covered by the closed-loop and e2e tests) |
| P5-03 | Screenshots (light + dark) and animated demo tour (`docs/assets/demo.webp`; the GIF was 7× larger) generated by script | `docs/assets/` refreshed by `npm run screenshots` and `npm run demo:record` | P5-01 | ✅ PR 5 `duet/05-docs-demo` |
| P5-04 | README rewrite: hero, badges, demo tour, features, architecture diagram, quickstart, tech stack, roadmap | Renders well on GitHub; quickstart verified | P5-03 | ✅ PR 5 `duet/05-docs-demo` |
| P5-05 | **Setup guide** (`docs/setup-guide.md`): Windows (PowerShell), macOS, Linux; Docker and no-Docker; troubleshooting (incl. legacy MinIO/.env issues) | Steps dry-run on Linux; Windows commands reviewed | P4-05 | ✅ PR 5 `duet/05-docs-demo` |
| P5-06 | **User guide** (`docs/user-guide.md`): every screen and workflow with screenshots | | P5-03 | ✅ PR 5 `duet/05-docs-demo` |
| P5-07 | **Use cases** (`docs/use-cases.md`): personas, scenarios (fraud scoring, churn, quality control, credit risk, demand), how Driftwise handles each, limits | | — | ✅ PR 5 `duet/05-docs-demo` |
| P5-08 | Architecture docs (`docs/architecture.md`): components, data flow, closed loop sequence diagrams, data model ERD, security model | Mermaid diagrams render on GitHub | P2 | ✅ PR 5 `duet/05-docs-demo` |
| P5-09 | API reference (`docs/api.md` + exported `docs/api/openapi.json`) with curl/Python examples | Generated by `driftwise export-openapi`; examples tested | P2 | ✅ PR #2 `polish/02-backend` |
| P5-10 | Configuration reference, deployment guide (single VM, cloud notes), operations runbook | | P4 | ✅ PR 4 `duet/04-platform` |
| P5-11 | Testing guide (`docs/testing.md`) | How to run each suite, coverage, writing tests | P5-01 | ✅ PR 5 `duet/05-docs-demo` |
| P5-12 | LinkedIn/resume kit (`docs/showcase/`): project summary, resume bullets, LinkedIn post draft, talking points for interviews | Drafts only — nothing is posted | P5-04 | ✅ PR 5 `duet/05-docs-demo` |

## Phase 6 — Hardening (`duet/05-docs-demo`, PR 5, workstream `hardening`) — ✅ done

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P6-01 | Security review of auth, uploads, CORS, secrets | Findings fixed or documented in SECURITY.md | ✅ PR 5 `duet/05-docs-demo` |
| P6-02 | Performance check: predict latency, list endpoints with 10k predictions | Indexed queries; documented numbers | ✅ PR 5 `duet/05-docs-demo` |
| P6-03 | Cross-platform verification notes (Windows path handling, line endings, PowerShell scripts) | Documented in setup guide | ✅ PR 5 `duet/05-docs-demo` |

## Wave 3 — Follow-up fixes and consolidation (`duet/05-docs-demo`, PR 5) — ✅ done

Findings from wave 2, worked on in parallel on top of the integrated product. Each workstream
logs its tasks in `docs/handoff/<workstream>.md`.

| ID | Task | Workstream | Status |
|---|---|---|---|
| W3-01 | nginx stops proxying `/metrics` and `/readyz` on the web port; `FORWARDED_ALLOW_IPS` behind nginx so login rate limiting sees client IPs; `client_max_body_size` ≥ `MAX_UPLOAD_MB` + 1 | `fix-platform` | ✅ PR 5 `duet/05-docs-demo` |
| W3-02 | Seeded no-Docker start (`make dev-demo`) | `fix-platform` | ✅ PR 5 `duet/05-docs-demo` |
| W3-03 | `pytest -m integration` selects every integration module | `fix-platform` | ✅ PR 5 `duet/05-docs-demo` |
| W3-04 | ADR 0005 retitled to "S3-compatible object storage"; optional `bandit` + `pip-audit` in CI | `fix-platform` | ✅ PR 5 `duet/05-docs-demo` |
| W3-05 | Load-sensitive `models.test.tsx` timeout | `fix-web` | ✅ PR 5 `duet/05-docs-demo` |
| W3-06 | Upload `accept=".csv,.txt"`; friendly messages for `rate_limited`, `payload_too_large`, `token_revoked`, `unsupported_file_type`, `too_many_rows`, `untrusted_model` | `fix-web` | ✅ PR 5 `duet/05-docs-demo` |
| W3-07 | Regenerate `settings-system-*.png` after the object-store rename; mobile model-detail tab overflow | `fix-web` | ✅ PR 5 `duet/05-docs-demo` |
| W3-08 | Docs consolidation: `demo.webp` references, SECURITY.md, CHANGELOG, HANDOFF, roadmap statuses, fresh numbers, link check | `fix-docs` | ✅ PR 5 `duet/05-docs-demo` |
| W3-09 | Independent review of the integrated product | `review` | ✅ PR 5 `duet/05-docs-demo` |
| W3-10 | Re-verify the integrated branch, push, open draft PRs 4 and 5 | coordinator | Moved to W4-20 (after wave 4) |

## Wave 4 — Review fixes (`duet/05-docs-demo`, PR 5) — ✅ done

The findings of the independent review ([`handoff/review.md`](handoff/review.md), IDs
R-01..R-39) fixed on top of wave 3, with the coordinator-approved API additions recorded in
[`SPEC.md` §11](design/SPEC.md). What became of every finding is in the review's
[Resolution](handoff/review.md#resolution-2026-12-25) section.

| ID | Task | Review findings | Workstream | Status |
|---|---|---|---|---|
| W4-01 | Serialise promotions per model; derive version status from the `champion` alias | R-03 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-02 | Class labels matched by name before index; strict, non-boolean labels | R-04, R-17 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-03 | Input validation: trainable references, float32 range, one `schema_error` shape, `ignored_columns`, duplicate headers | R-05, R-06, R-17, R-18, R-20, R-21 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-04 | Self-service password change, admin reset, `driftwise reset-password`; session-only routes for API keys | R-07, R-11 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-05 | Guardrail metrics in the promotion gate (`guardrail_failed`, migration `0004`); one source of metric direction | R-09, R-34 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-06 | Hyperparameters validated at enqueue, path-free job logs, enum filters; traffic buckets that sum to the KPIs, null latency, `percentile_cont` on Postgres | R-12, R-13, R-14, R-19, R-38 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-07 | `reference.changed`, `DELETE /datasets/{id}`, `max_upload_mb`; a fresh demo does not retrain at once; one seed timeline | R-16, R-23, R-24, R-35 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-08 | API docs assets pinned with SRI; rollback toggling documented; locked backend dependencies | R-10, R-33, R-36 | `w4-backend` | ✅ PR 5 `duet/05-docs-demo` |
| W4-09 | True copy in the real UI (no "open source", no mock-only notes), schedule and autopilot derived from policies, theme follows the OS | R-01 (UI), R-08, R-30, R-39 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-10 | Change-password form and admin reset in the console | R-07, R-11 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-11 | Guardrail table, the gate's own verdict apart from the manual reason, honest mock events | R-09, R-26, R-37 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-12 | Time axes, gaps for missing data, unclipped chart labels | R-13, R-15, R-30, R-31 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-13 | Models from uploads with a target picker and ignored columns; current reference in the header; admin dataset delete | R-20, R-22, R-24 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-14 | Ways out of error states, viewer notes, a console-clean e2e sweep | R-27, R-28, R-29 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-15 | Production bundle without mock or dev artefacts (13 MB → 2.6 MB); screenshots and demo tour regenerated | R-32, R-26 | `w4-web` | ✅ PR 5 `duet/05-docs-demo` |
| W4-16 | CHANGELOG `[1.0.0]` with the wave-3/4 changes | — | `w4-docs` | ✅ PR 5 `duet/05-docs-demo` |
| W4-17 | HANDOFF entries for waves 3 and 4; roadmap statuses | — | `w4-docs` | ✅ PR 5 `duet/05-docs-demo` |
| W4-18 | Review resolution table | R-01..R-39 | `w4-docs` | ✅ PR 5 `duet/05-docs-demo` |
| W4-19 | Accuracy pass over README, guides, SECURITY.md, CONTRIBUTING.md and the showcase kit (numbers, `make dev-demo`, internal-only probes, passwords, guardrails, no "open source" claim) | R-01 (docs), R-07 (docs), R-16 (docs), R-25, R-26 (docs) | `w4-docs` | ✅ PR 5 `duet/05-docs-demo` |
| W4-20 | Re-verify the integrated branch (backend, frontend, e2e, `make demo` + smoke, link check), push to a new branch, open draft PRs 4 and 5 | — | coordinator | ✅ PRs #4 and #5; SQLite CI fix and reliability fixes follow on `release/05-docs-demo` |

## Wave 6 — After the v1.0 stack (stacked branches on PR #7) — ✅ done

| ID | Task | Branch | Status |
|---|---|---|---|
| W6-01 | Races between requests and processes: promotion gate, last admin, sign-in limit, duplicate creates | `release/07-concurrency` | ✅ |
| W6-02 | Alert channels: Slack-compatible and signed generic webhooks with retries | `release/08-alerts` | ✅ |
| W6-03 | Static demo that runs on any file host, also under a sub-path | `release/09-static-demo` | ✅ |
| W6-04 | Helm chart for Kubernetes, installed on a kind cluster in CI | `release/10-helm` | ✅ |
| W6-05 | Archive and restore models (R-24); final review: crash alerts, nginx tests; one branch with everything | `release/v1.0-candidate` | ✅ |

## Phase 7 — Commercial readiness (last) — ✅ drafted, not in this repository

| ID | Task | Status |
|---|---|---|
| P7-01 | Licensing options memo: MIT, Apache-2.0, BSL and dual licensing, and what each means for a sale | ✅ drafted; the choice is the owner's |
| P7-02 | Product one-pager and pitch | ✅ drafted |
| P7-03 | Pricing and packaging ideas | ✅ drafted |
| P7-04 | Due-diligence checklist with a third-party licence inventory | ✅ drafted |
| P7-05 | Name and trademark check reminder, rename guide | ✅ drafted |

This repository is public, so these notes stay out of it until the owner decides otherwise.

---|---|---|---|
| P7-01 | Licensing options memo (`docs/commercial/licensing.md`): MIT vs Apache-2.0 vs BSL vs dual licensing, trade-offs for a future sale | Decision left to the owner | ⬜ PR 6 `duet/06-commercial` |
| P7-02 | Product one-pager & pitch (`docs/commercial/pitch.md`) | | ⬜ PR 6 `duet/06-commercial` |
| P7-03 | Pricing & packaging ideas (`docs/commercial/pricing.md`): open core, self-hosted license, support tiers | | ⬜ PR 6 `duet/06-commercial` |
| P7-04 | Due-diligence pack checklist (`docs/commercial/due-diligence.md`): IP ownership, dependency licenses (generated list), architecture, test evidence | Third-party license inventory generated | ⬜ PR 6 `duet/06-commercial` |
| P7-05 | Name/trademark check reminder and rename guide | One-line rebrand documented | ⬜ PR 6 `duet/06-commercial` |

Nothing in Phase 7 is published, listed or posted anywhere; it is files in the repo only.

---

## Post-v1.0 backlog (⏭)
SSO (OIDC) · regression/LLM tasks · feature store integration · canary/shadow
deployments · alerts by email · multi-tenant workspaces · publishing the static demo.
