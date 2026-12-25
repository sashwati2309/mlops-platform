# Handoff log

One entry per task, newest at the bottom. Each entry says what changed, how it was tested,
and what the next person needs to know. Task IDs refer to [`ROADMAP.md`](ROADMAP.md).

Template:

```markdown
### <ID> — <title>  (<date>, branch `<branch>`)
**What:** ...
**Why:** ...
**Tests / dry run:** commands run and results
**Docs updated:** ...
**Next / caveats:** ...
```

---

### P0-01..P0-07 — Research, spec, roadmap, foundation  (2026-12-20, branch `polish/01-foundation`)
**What:** Audited the legacy code, researched comparable products, defined the product (Driftwise),
wrote the technical spec and API contract, the roadmap, ADRs 0001–0006 and repo hygiene files.
**Why:** Parallel workstreams (core, API, UI, platform) need one shared contract to build against.
**Tests / dry run:** Docs-only change. Markdown checked for broken relative links; Mermaid blocks
validated by rendering syntax review. Legacy code untouched, so existing behaviour is unchanged.
**Docs updated:** `docs/research.md`, `docs/design/SPEC.md`, `docs/ROADMAP.md`, `docs/adr/*`, this file.
**Next / caveats:** Legacy `src/` and `docker/` stay until PR 2 / PR 4 replace them.

---

## Consolidated workstream entries (waves 1 and 2)

The build ran as parallel workstreams in git worktrees. Wave 1 (core, api, web, infra) was
integrated linearly into the stacked branches `polish/02-backend` … `polish/04-platform`; wave 2
(platform, e2e, docs, hardening) was integrated into `duet/04-platform` (= `polish/04-platform` +
platform) and `duet/05-docs-demo` (+ hardening, e2e, docs). Each entry below summarises one
workstream; the linked `docs/handoff/<name>.md` file has one detailed entry per task with exact
commands and results. The raw `wip/*` branches are fully integrated and must not be re-merged.

### P1-01..P1-09 — ML core library  (2026-12-20, workstream `core`, in `polish/02-backend`)
**What:** The pure, framework-free library `backend/src/driftwise/core/`: schemas with
structured validation errors, built-in datasets (iris, wine, breast cancer) with snake_case
features and units, `build_training_frame` (reference + labelled feedback, `_source` column,
`max_feedback_fraction` cap), deterministic training of three scikit-learn algorithms, full
evaluation (accuracy, F1, precision, recall, log loss, ROC AUC, confusion matrix, normalised
importance), a native drift engine (KS, PSI with tie-robust bin edges, Jensen–Shannon, prediction
drift, JSON-safe output), the promotion gate with five reason codes, the MLflow wrapper on aliases
(`champion`/`challenger`/`previous`, rollback), the traffic simulator and an optional Evidently
export.
**Why:** Every other layer (API, worker, CLI, seed) builds on one tested library that can be
used without a server.
**Tests / dry run:** `ruff`, `ruff format --check`, `mypy` clean; `pytest --cov` → 220 passed,
1 skipped (Evidently extra absent), **99 %** core coverage (registry 97 %), including a real
`mlflow server` round trip and a core closed-loop test (accuracy ≈ 0.56 on drifted traffic →
≈ 0.96 after retraining on feedback).
**Docs updated:** `docs/ml-core.md`.
**Next / caveats:** additive spec deviations only (extra helpers, `config=None` defaults) —
listed in [`handoff/core.md`](handoff/core.md#spec-deviations). Details:
[`handoff/core.md`](handoff/core.md).

### P2-01..P2-18 — Control-plane API, worker, CLI and demo seed  (2026-12-20, workstream `api`, in `polish/02-backend`)
**What:** Settings (`DRIFTWISE_*`), JSON/text logging, domain errors and the error envelope,
SQLAlchemy 2.0 models with packaged Alembic migrations (advisory lock so API and worker migrate
safely), auth (bcrypt, HS256 JWT, hashed API keys, viewer/editor/admin), every SPEC §7 endpoint
(models, versions, compare, promote, rollback, serving with alias hot-reload, feedback, live
accuracy, monitoring, datasets, policies, jobs, events, overview, system), the DB-backed job
queue with atomic claim, worker and policy scheduler, `/healthz`, `/readyz`, `/metrics`, the
`driftwise` CLI, the 14-day demo seed and the API guide with the exported OpenAPI document.
Removed the legacy `src/` scripts after checking feature parity.
**Why:** The console, machine clients and the Docker stack need one authenticated, consistent
control plane; the seed makes the console alive on first start.
**Tests / dry run:** 409 passed, 1 skipped, 97 % coverage (branch); the same suite against
Postgres 16 → 190 passed; end-to-end dry run of the documented curl flow (login → seed → predict
with JWT and API key → feedback → drift check → drift retrain → gate decision). After
integration on `polish/02-backend`: 411 passed, 2 skipped.
**Docs updated:** `backend/README.md`, `docs/api.md`, `docs/api/openapi.json`.
**Next / caveats:** a 200-tree forest misses the 20 ms single-row p95 target under load
(sklearn per-tree overhead; improved in P6-02); seeded registry versions carry a
`driftwise.created_at` tag for their backdated time. Details: [`handoff/api.md`](handoff/api.md).

### P3-01..P3-19 — Web console  (2026-12-20, workstream `web`, in `polish/03-frontend`)
**What:** Vite + React 19 + TypeScript (strict) + Tailwind v4 console: design tokens for light and
dark, ~30 UI primitives and a charts kit, the app shell (collapsible sidebar, breadcrumbs, ⌘K
palette, theme menu, mobile drawer), a typed API client mirroring SPEC §7 with TanStack Query
hooks and role-aware UI, MSW mock mode backed by a deterministic 14-day story, and every page
(login, overview, models, model detail with five tabs, version detail, compare, experiments,
runs, jobs with live logs, monitoring and drift reports, playground, datasets, activity,
settings). Brand assets, OG image, `/__ui` gallery, axe and contrast tests.
**Why:** A product-grade console is what makes the closed loop visible and demoable, with or
without a backend.
**Tests / dry run:** `lint`, `typecheck`, `format:check` clean; `npm run test:coverage` → 144
passed, 89.7 % lines; `build` and `build:demo` OK. Fixed a session-expiry redirect bug found
while writing tests.
**Docs updated:** `frontend/README.md`, `docs/frontend.md`.
**Next / caveats:** Playwright browsers could not be downloaded in this sandbox, so no visual
review or e2e run happened in wave 1 (done by `e2e` in wave 2). Details:
[`handoff/web.md`](handoff/web.md).

### P4-01..P4-08 — Images, compose stack, scripts, CI and repo hygiene  (2026-12-20, workstream `infra`, in `polish/04-platform`)
**What:** Multi-stage non-root images for the backend, the console (nginx-unprivileged with SPA
fallback, `/api` proxy, gzip, cache and security headers) and MLflow; the rewritten
`docker-compose.yml` (Postgres, object store + one-shot bucket init, MLflow, API, worker, web;
`demo` profile with seed and simulator; health-gated start-up; named volumes; every value
overridable, host ports on `127.0.0.1`), `.env.example`, a dev override and a Caddy HTTPS overlay;
`Makefile`, `scripts/dev.sh` / `dev.ps1` with identical commands, smoke tests in Bash and
PowerShell; the CI workflow, a tag-triggered release workflow (prepared, not triggered),
pre-commit, Dependabot, issue/PR templates, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG;
`docs/configuration.md` and `docs/deployment.md`.
**Why:** One command must bring up the whole product on Windows, macOS and Linux, and every PR
must be checked automatically.
**Tests / dry run:** all images built; `docker compose config -q` for every profile/overlay;
infra services healthy with an S3 stand-in; Caddy overlay validated; backup/restore round trip;
shellcheck, PowerShell parse check and actionlint clean.
**Docs updated:** `docs/configuration.md`, `docs/deployment.md`, `CONTRIBUTING.md`,
`SECURITY.md`, `CHANGELOG.md`.
**Next / caveats:** the MinIO default could not be pulled here (resolved in wave 2 by switching to
RustFS). Details: [`handoff/infra.md`](handoff/infra.md).

### PL-01..PL-04 — RustFS object store, real full-stack run, CI alignment  (2026-12-20, workstream `platform`, in `duet/04-platform`)
**What:** Replaced MinIO (Community Edition images no longer published) with RustFS as the
default S3 store — services `objectstore` / `objectstore-init`, `DRIFTWISE_OBJECT_STORE_*`
settings, API field `object_store_console_url` (old name read as a deprecated alias), ADR 0005
updated; removed the remaining legacy files; ran the real stack with `make demo` for the first
time and fixed what it surfaced (MLflow GenAI job runner disabled: 2.2 GiB → 0.7 GiB idle; demo
simulator 200 → 20 predictions per 10 s; a seed/scheduler race); CI now tests SQLite and
Postgres, enforces the 85 % coverage floor and runs the PowerShell smoke test.
**Why:** The previous default had never run end to end, and CI never exercised the SQLite path.
**Tests / dry run:** `make demo` → healthy in 63 s from clean (incl. a 24–29 s seed),
`make smoke` and `smoke.ps1` 6/6, closed loop through nginx on :3000, data kept across
`make down` / `make up`; predict via nginx p50 30.7 ms / p95 42.0 ms; backend 413–414 passed on
3.11/3.12 × SQLite/Postgres with 97 % coverage; actionlint 0 findings.
**Docs updated:** `docs/configuration.md`, `docs/deployment.md` (measured numbers), ADR 0005,
`SECURITY.md`, `CHANGELOG.md`, `CONTRIBUTING.md`.
**Next / caveats:** a load-sensitive frontend test (`models.test.tsx` create-model `waitFor`)
flaked under full-suite load; MLflow logs harmless duplicate-key noise in Postgres; Swagger UI
loads from jsDelivr. Details: [`handoff/platform.md`](handoff/platform.md).

### P5-01, P5-03 — Visual QA, Playwright e2e, screenshots and demo tour  (2026-12-20, workstream `e2e`, in `duet/05-docs-demo`)
**What:** Three capture → review → fix passes over every page in both themes and on a phone
(chart axes, partial-hour cliffs, sparklines, KPI layout, playground mobile overflow, …); a
Playwright suite of 10 specs (74 tests incl. axe checks on 16 pages × 2 themes) with fixes for
the contrast and label issues a real browser found; `npm run screenshots` (42 PNGs + hero, pinned
clock, optimised to ≈ 2.1 MB) and `npm run demo:record` (`docs/assets/demo.webp`, 2.3 MB; the GIF
was 17 MB); an opt-in real-backend spec that found and fixed a drift-report crash on the API's
categorical prediction-drift shape.
**Why:** P5-01/P5-03 — the console had never been seen in a real browser, and the docs needed
reproducible images.
**Tests / dry run:** Playwright (official Docker image) 74 passed, 0 failed, three runs without
flakes; real-stack spec 2 passed; unit `test:coverage` 149–150 passed, ≈ 90 % lines; `build` and
`build:demo` OK.
**Docs updated:** `frontend/README.md`, `docs/frontend.md`, `docs/assets/README.md`.
**Next / caveats:** regenerate `settings-system-*.png` after the object-store rename; model-detail
tabs scroll sideways at 390 px. Details: [`handoff/e2e.md`](handoff/e2e.md).

### P5-04..P5-12 — README, guides, use cases, architecture, testing, showcase  (2026-12-20, workstream `docs`, in `duet/05-docs-demo`)
**What:** The README as the product landing page; the setup guide (Windows/macOS/Linux, Docker
and no-Docker, troubleshooting); the user guide with a 10-minute closed-loop tutorial and every
screen; use cases (personas, six scenarios, limits, comparison); the architecture guide (nine
Mermaid diagrams incl. ERD and sequence diagrams); the testing guide; a Diátaxis docs index and
glossary; the showcase kit (project summary, resume bullets, LinkedIn drafts, interview talking
points — drafts only, nothing posted).
**Why:** The owner asked for a proper setup and usage guide and a use-case document; the project
is shown to recruiters.
**Tests / dry run:** no-Docker path run end to end (`driftwise dev --demo` → seed → login →
predict with JWT and API key → drift check → retrain; `smoke.sh` and `smoke.ps1` 6/6 against it);
tutorial CLI loop executed; 379 links/anchors checked, 0 broken; 15 Mermaid blocks parse with
`mermaid.parse`.
**Docs updated:** `README.md`, `docs/{setup-guide,user-guide,use-cases,architecture,testing,glossary,README}.md`,
`docs/showcase/*`, `docs/assets/logo.svg`.
**Next / caveats:** written against the RustFS naming before the merge; referenced `demo.gif`
(fixed in wave 3). Details: [`handoff/docs.md`](handoff/docs.md).

### P6-01..P6-03 — Security review, performance, cross-platform  (2026-12-20, workstream `hardening`, in `duet/05-docs-demo`)
**What:** 13 security findings fixed (1 high: models are now loaded only as skops files with
Driftwise's own allow-list; 5 medium: token revocation on password change, login rate limiting,
streaming body limits, production refusal of weak/placeholder secrets, bounded predict frames;
7 low: login timing, CORS and admin-password guards, API security headers, log injection,
non-finite values, upload hardening, `LIKE` escaping), bandit triage (API binds `127.0.0.1` by
default), dependency floors raised; migrations `0002`/`0003`; indexes, SQL bucketing, a predict
fast path and background champion refresh with benchmarks; UTF-8/LF writes and portable SQLite
URLs for Windows.
**Why:** Phase 6 — a security-engineer review, measured performance and Windows parity before
release.
**Tests / dry run:** `pytest --cov` → **524 passed, 2 skipped**, 97 % (branch); Postgres 16 →
325 passed; `bandit` 0 issues; `pip-audit` and `npm audit` clean; route-guard tests over all
49 operations and the SPEC role matrix. 7-day traffic 104 → 66 ms, LR predict p50 25 → 7 ms.
**Docs updated:** `backend/README.md`, `docs/api.md`, `docs/ml-core.md`, `docs/performance.md`,
`backend/benchmarks/README.md`.
**Next / caveats:** nginx should stop proxying `/metrics`/`/readyz` and set
`FORWARDED_ALLOW_IPS`; the token stays in `localStorage` (CSP-mitigated). Spec deviations
(new settings, `token_revoked`, `429`/`413`) are listed in
[`handoff/hardening.md`](handoff/hardening.md#spec-deviations). Details:
[`handoff/hardening.md`](handoff/hardening.md).

### Integration of wave 2  (2026-12-25, branches `duet/04-platform`, `duet/05-docs-demo`)
**What:** `duet/04-platform` = `polish/04-platform` + the 7 platform commits;
`duet/05-docs-demo` = `duet/04-platform` + hardening (10), e2e (5) and docs (8) commits, with the
known conflicts resolved (OpenAPI re-exported, platform's `object_store_console_url` kept
together with hardening's new settings). On the integrated tree the backend suite is
**526 passed, 2 skipped (~97 %)**, the frontend **150 passed (~90 % lines)** and Playwright
**74 passed**.
**Next / caveats:** wave 3 below works on top of `duet/05-docs-demo`.

### Wave 3 — fixes, docs consolidation, review, commercial  (2026-12-25, in progress)
**What:** Parallel workstreams on top of the integrated product (planned scope, taken from the
wave-2 follow-up list; each workstream's handoff file records what actually landed):
* `fix-platform` (`wip/fix-platform`) — nginx stops proxying `/metrics` and `/readyz` on the
  web port, `FORWARDED_ALLOW_IPS` behind nginx, a seeded no-Docker start (`make dev-demo`),
  `pytest -m integration` marker on every integration module, ADR 0005 retitle, optional
  `bandit`/`pip-audit` in CI.
* `fix-web` (`wip/fix-web`) — the load-sensitive `models.test.tsx` timeout, upload
  `accept=".csv,.txt"`, friendly messages for the new error codes, regenerated
  `settings-system-*.png`, mobile tab overflow.
* `fix-docs` (`wip/fix-docs`) — `demo.webp` references, SECURITY.md, CHANGELOG, this log,
  ROADMAP statuses, fresh numbers, link check ([`handoff/fix-docs.md`](handoff/fix-docs.md)).
* `review` (`wip/review`) — independent review of the integrated product.
* `commercial` — Phase 7 files (`docs/commercial/`), last, on `duet/06-commercial`.
**Next / caveats:** each wave-3 workstream logs its tasks in `docs/handoff/<name>.md`; add a
consolidated entry here when it is integrated.
