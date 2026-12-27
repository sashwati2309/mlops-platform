# Handoff log

**Continuing the work? Start with [`STATUS.md`](STATUS.md).**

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

## Consolidated workstream entries (waves 3 and 4)

Wave 3 (fix-platform, fix-web, fix-docs, review) worked on top of the integrated wave-2 product
(`duet/05-docs-demo` @ `e3bf2f3`); wave 4 (w4-backend, w4-web, w4-docs) fixed the review's
findings on top of wave 3. All 47 wave-3/4 product commits are integrated into
`duet/05-docs-demo` (`git log e3bf2f3..duet/05-docs-demo`: fix-platform 9, fix-web 8,
fix-docs 9, review 1, w4-backend 12, w4-web 8), followed by the w4-docs commits. As before,
each linked `docs/handoff/<name>.md` has one detailed entry per task with exact commands and
results, and the `wip/*` branches must not be re-merged. Phase 7 (commercial) has not started.

### W3-01..W3-04 — Platform follow-up fixes  (2026-12-25, workstream `fix-platform`, in `duet/05-docs-demo`)
**What:** Dataset uploads are parsed off the event loop (worst `/healthz` gap during a 48 MB
upload 3.9 s → 65 ms); every integration module carries the `integration` marker
(`-m integration` 229 + `-m "not integration"` 302 = the whole suite); nginx answers `404` for
`/readyz` and `/metrics` on the public port and derives `client_max_body_size` from
`DRIFTWISE_MAX_UPLOAD_MB` + 1 MB; the login limiter sees real client IPs behind nginx
(`driftwise api --forwarded-allow-ips`, `DRIFTWISE_FORWARDED_ALLOW_IPS`,
`DRIFTWISE_TRUSTED_PROXIES`; nginx overwrites `X-Forwarded-For`); `make dev-demo` /
`scripts/dev.sh dev-demo` / `.\scripts\dev.ps1 dev-demo`; a CI `security` job (pip-audit,
bandit, npm audit); ADR 0005 retitled; the hardening settings reach the containers.
**Why:** The wave-2 follow-up list (security review of the proxy setup, a seeded no-Docker
start, enforced audits).
**Tests / dry run:** `pytest --cov` → **531 passed, 2 skipped, 97 %**; live compose stacks
(`-p fixplat`) with `smoke.sh`/`smoke.ps1` 6/6, `/readyz`/`/metrics` 404 through `:13000`,
forged `X-Forwarded-For` does not reset the login budget (also through the Caddy overlay); the
three `dev-demo` front doors run; pip-audit / bandit / npm audit exit 0; actionlint 0.
**Docs updated:** `docs/deployment.md`, `docs/configuration.md`, `docs/performance.md`,
`backend/README.md`, ADR 0005.
**Next / caveats:** pip-audit ignores CVE-2026-137940 (Pillow, no fixed release, not reachable)
— drop the ignore once Pillow ships a fix. Details:
[`handoff/fix-platform.md`](handoff/fix-platform.md).

### W3-05..W3-07 — Console follow-up fixes  (2026-12-25, workstream `fix-web`, in `duet/05-docs-demo`)
**What:** The load-sensitive unit test fixed at its root (async-util timeout for lazy routes;
185/185 in every run under CPU stress); every API error code mapped to a friendly title and
message (one toast per error, a live `Retry-After` countdown on the sign-in form, a
"signed out everywhere" notice for revoked tokens); uploads checked against the API's types and
size before sending; the model tab bar scrolls inside itself on phones with faded edges; the
compare table keeps its columns; stale screenshots regenerated; playground inputs hidden until
their ranges load.
**Why:** The wave-2 follow-up list and the hardening workstream's new error codes.
**Tests / dry run:** `test:coverage` 21 files, **185 passed** (lines 90.55 %); Playwright
**78 passed** twice in a row; `real-stack.spec.ts` 2 passed against `driftwise dev --demo`.
**Docs updated:** `docs/frontend.md`, `frontend/README.md`, `docs/assets/README.md`.
**Next / caveats:** none open (the `max_upload_mb` field it asked for landed in wave 4).
Details: [`handoff/fix-web.md`](handoff/fix-web.md).

### W3-08 — Docs consolidation  (2026-12-25, workstream `fix-docs`, in `duet/05-docs-demo`)
**What:** `demo.webp` replaces every broken `demo.gif` reference; SECURITY.md rewritten against
the hardened code; CHANGELOG `[1.0.0]` completed from every wave-1/2 handoff; the wave-1/2
entries of this log; ROADMAP statuses and the real PR branches; fresh numbers and service URLs;
every document linked from the docs index; Windows notes in the setup guide; the user guide
describes lockout, revocation and upload rules.
**Why:** The docs still described wave-1 numbers and the pre-hardening security model.
**Tests / dry run:** strict link check (no allow-list) → 414 links, 0 broken; 15/15 Mermaid
blocks parse; table check 0 bad rows in owned files; measured backend 526 passed / 2 skipped
(96.9 %), frontend 150 passed.
**Docs updated:** `README.md`, `SECURITY.md`, `CHANGELOG.md`, `docs/README.md`, this file,
`docs/ROADMAP.md`, the user-facing guides and `docs/showcase/`.
**Next / caveats:** its follow-ups (`dev-demo`, `/readyz` wording, metrics link, testing-guide
notes, wave-3 CHANGELOG lines) were done by `w4-docs`. Details:
[`handoff/fix-docs.md`](handoff/fix-docs.md).

### W3-09 — Fresh-eyes staff and hiring-manager review  (2026-12-25, workstream `review`, in `duet/05-docs-demo`)
**What:** A read-only review of the integrated product (API probes with 17 edge-case CSVs, mock
and real console runs, static checks, history and licence scans): 39 findings R-01..R-39
(1 blocker, 10 major, 15 minor, 13 polish), a list of what is correct and material for the
showcase docs.
**Why:** An independent check before the project is shown publicly.
**Tests / dry run:** reproducible steps in the review file (backend 526 passed, 97 %; static
checks clean). No product change.
**Docs updated:** `docs/handoff/review.md` only; its *Resolution* section (added by `w4-docs`)
records what became of every finding.
**Next / caveats:** R-01 (licence) and R-02 (commit authorship) are the owner's decisions.
Details: [`handoff/review.md`](handoff/review.md).

### W4-01..W4-08 — Review fixes in the backend  (2026-12-25, workstream `w4-backend`, in `duet/05-docs-demo`)
**What:** Promotions serialised per model with status derived from the alias (R-03); class
labels matched by name first (R-04) with strict, non-boolean labels (R-17); references must be
able to train, float32-range checks, one `schema_error` shape, `ignored_columns`, duplicate
headers refused (R-05, R-06, R-18, R-20, R-21); `POST /auth/password`, admin reset and
`driftwise reset-password` with `user.password_changed`, and session-only routes for API keys
(R-07, R-11); guardrail metrics in the promotion gate with `guardrail_failed`, migration `0004`
and one source of metric direction (R-09, R-34); hyperparameters validated at enqueue, path-free
job logs, enum filters (R-12, R-19); traffic buckets that sum to the KPIs, null latency,
`percentile_cont` on Postgres (R-13, R-14, R-38); `reference.changed`, `DELETE /datasets/{id}`,
`max_upload_mb` (R-23, R-24); a fresh demo does not retrain at once and one seed timeline
(R-16, R-35); pinned API docs assets with SRI and rollback toggling documented (R-33, R-36);
locked dependencies used as constraints by the image and CI (R-10).
**Why:** The review's backend findings and the coordinator-approved wave-4 API contract
(recorded in `docs/design/SPEC.md` §11).
**Tests / dry run:** every commit ran ruff, mypy and the full suite; final **629 passed,
2 skipped, 97 %**; Postgres subset **153 passed**; a live `driftwise dev --demo` run exercised
the new contract end to end; `driftwise/backend:w4` built from the lock.
**Docs updated:** `docs/api.md`, `docs/design/SPEC.md` §7.10/§11, `backend/README.md`,
OpenAPI regenerated.
**Next / caveats:** contract deviations (the `user.password_changed` event, the guardrail
policy field names, fixed `schema_error.details` keys, class names in training frames) are
listed under [Spec deviations](handoff/w4-backend.md#spec-deviations). Details:
[`handoff/w4-backend.md`](handoff/w4-backend.md).

### W4-09..W4-15 — Review fixes in the console  (2026-12-25, workstream `w4-web`, in `duet/05-docs-demo`)
**What:** No "open source" claim and no mock-only copy in the real UI; schedule and autopilot
copy derived from policies; theme follows the OS (R-01 UI, R-08, R-39); change-password form
and admin reset (R-07, R-11); guardrail table and the gate's own verdict apart from the manual
reason, honest mock events (R-09 UI, R-37, R-26); time axes, gaps for missing data, clipped
labels (R-13, R-15, R-30, R-31); models from uploads with a target picker and ignored columns,
the current reference in the header, admin dataset delete (R-20, R-22, R-24); ways out of error
states, viewer notes, a console-clean e2e sweep over 29 routes (R-27, R-28, R-29); a production
bundle without mock or dev artefacts, 13 MB → 2.6 MB (R-32); screenshots and the demo tour
regenerated.
**Why:** The review's frontend findings and the console side of the wave-4 contract.
**Tests / dry run:** `test:coverage` 25 files, **241 passed** (lines 91.22 %); Playwright
**118 passed** twice in a row; demo build served by `vite preview` 39 passed; `check-dist`
bites on the old bundle.
**Docs updated:** `docs/frontend.md`, `frontend/README.md`, `docs/assets/README.md`.
**Next / caveats:** re-run `E2E_REAL_STACK=1` against the wave-4 backend (its real-stack check
ran against the wave-3 backend). Details: [`handoff/w4-web.md`](handoff/w4-web.md).

### W4-16..W4-19 — Docs for waves 3 and 4  (2026-12-25, workstream `w4-docs`, in `duet/05-docs-demo`)
**What:** CHANGELOG `[1.0.0]` gains the wave-3/4 changes; this section; ROADMAP W3/W4 rows;
the review's *Resolution* table; accuracy pass over the README, guides, SECURITY.md,
CONTRIBUTING.md and the showcase kit (new numbers, `make dev-demo`, internal-only `/readyz`
and `/metrics`, password management, guardrails, dataset delete, models from uploads, no
"open source" claim).
**Why:** The wave-3/4 handoffs listed these doc follow-ups.
**Tests / dry run:** link check 0 broken, table check 0 bad rows, Mermaid blocks parse (see the
handoff file).
**Docs updated:** see the handoff file.
**Next / caveats:** Details: [`handoff/w4-docs.md`](handoff/w4-docs.md).

### W5-01..W5-03 — Reliability fixes on the final stack  (2026-12-25, branch `release/05-docs-demo`)
**What:** On top of `duet/05-docs-demo`:
- **SQLite CI failure (PR #5):** SQLite 3.45 rounds fractional seconds, so rows at .9995 s fell
  into the next traffic bucket and two aggregation tests failed in CI. Fractions are now cut off.
- **Jobs and worker:** heartbeats during long jobs; jobs of killed workers are recovered without a
  second restart; cancelling a finished job answers `409`; a cancel during the promotion decision
  no longer hides a promotion.
- **Promotion gate:** a champion that cannot be scored is no longer treated as "no champion".
- **Auth:** the token of a deleted user no longer works for a later account with the same id
  (SQLite reuses ids).
- **Tooling:** `scripts/check-docs-links.py` runs in CI; `make setup` / `dev.ps1 setup` install
  from `backend/requirements-dev.lock`.
**Why:** Red CI on PR #5, and bugs found in a review of the auth, job queue and promotion code.
**Tests / dry run:** every bug has a regression test that failed before its fix. Full run on this
branch: backend 637 passed, 2 skipped, 96.80% coverage; frontend 241 passed, 91.2 % lines; Playwright 118 passed, 50 skipped (opt-in specs); `make demo` healthy
and `make smoke` 6 of 6.
**Docs updated:** `CHANGELOG.md`, `docs/ROADMAP.md`, `docs/testing.md`, this file.
**Next / caveats:** found by reading, not fixed: two trainings of one model on two workers can both
be judged against the same old champion; concurrent requests can remove the last two admins;
parallel sign-ins can pass the rate limit before their failures are counted; creating the same
user or model at the same moment may answer 500 instead of 409.

### W6-01 — Races between requests and processes  (2026-12-25, branch `release/07-concurrency`)
**What:** Fixes the four races listed under W5 and the wrong license reference:
- `driftwise.db.locks.exclusive` is a named lock across processes (Postgres advisory lock; a lock
  file next to a SQLite database). `AppContext.model_lock` wraps it, re-entrant, and is held by
  promote, rollback and the end of a training. Scoring stays outside the lock; if the champion
  changed meanwhile, the candidate is judged again.
- Removing an admin locks the admin rows before counting them.
- `AttemptLimiter.attempt` counts running attempts, so excess parallel attempts wait for a result.
- Unique-constraint errors on users, models, policies and the first admin are handled.
- `license_info` is gone from the OpenAPI document until the owner chooses a license.
**Why:** Found by reading the code; the new tests showed that every one was real (both admins gone,
15 guesses checked with a limit of 5).
**Tests / dry run:** `tests/integration/test_races.py` forces each race; 11 of its 12 tests failed
before the fix. Full run: backend 653 passed,
2 skipped on SQLite (96.68 % coverage) and 654 passed, 1 skipped on Postgres 16; frontend 241
passed and both builds; Playwright 118 passed, 50 skipped (opt-in); `make demo` and `make smoke`
(6 of 6).
**Docs updated:** `SECURITY.md`, `docs/architecture.md`, `docs/testing.md`, `CHANGELOG.md`, OpenAPI.
**Next / caveats:** the sign-in limit is still counted per API process.

### W6-02 — Alert channels  (2026-12-25, branch `release/08-alerts`)
**What:** Admins send events to webhooks (Settings → Alerts, `/api/v1/alert-channels`):
- `services/alerts.py`: matching, the transactional outbox, message formats, HMAC signature, the
  address check and the `Dispatcher` thread that every worker runs. `services/alert_channels.py`:
  administration with audit events. Migration `0005_alert_channels` adds two tables.
- Console page with add, edit, test, on/off and delete, plus the mock API behind it.
- New setting `DRIFTWISE_PUBLIC_URL` for links in alerts.
**Why:** Drift only helps when someone hears about it; this was first on the backlog.
**Decisions:** Python's own HTTP client, no new dependency. URL and secret are write-only.
Private addresses are allowed (self-hosted chat), link-local ones are not. Event history written by
the demo seed sends nothing. Email is left out: it needs an SMTP server to configure and test.
**Tests / dry run:** backend 702 passed, 2 skipped on SQLite (96.58 % coverage), 703 passed, 1 skipped
on Postgres 16; ruff and mypy clean. Frontend 249 passed, also with a Los Angeles clock; lint, types
and both builds OK. Playwright 123 passed, 50 skipped (opt-in). `make demo` healthy, `make smoke` 6 of
6. Live on the stack: a signed test alert, trained and rejected alerts in Slack format, and an alert
queued during an outage that arrived after the worker restarted.
**Docs updated:** user guide, API guide, configuration, architecture, `SECURITY.md`, testing guide,
`CHANGELOG.md`, OpenAPI, README roadmap, `.env.example`.
**Also:** the Activity page groups events by the viewer's day instead of the UTC day. Three older tests
no longer depend on timing, test order or the time of day (`test_logs_stream_while_running`,
`test_overview`, "groups events by day").
**Next / caveats:** at-least-once delivery (receivers can use `delivery_id`); secrets are stored in
clear text in the database.

### W6-03 — Static demo  (2026-12-26, branch `release/09-static-demo`)
**What:** The demo build runs on a plain file host, also below a sub-path:
- `vite.config.ts` writes `404.html` (deep links) and `.nojekyll`; the web manifest uses relative URLs.
- The System page hides links to services that a static demo does not have.
- `npm run test:static` builds for a sub-path, serves the files like GitHub Pages
  (`scripts/serve-static.mjs`) and runs `e2e-static/`. The CI e2e job runs it.
**Why:** A link that anyone can open is the quickest way to show the product.
**Decisions:** Nothing is published. Where to host it, and whether, is the owner's choice.
**Tests / dry run:** `test:static` 4 passed. Backend 702 passed, 2 skipped (SQLite, 96.54 % coverage)
and 703 passed, 1 skipped (Postgres 16). Frontend 249 passed; lint, types and both builds OK.
Playwright 123 passed, 50 skipped (opt-in). `make demo` healthy, `make smoke` 6 of 6.
**Docs updated:** deployment guide (Static demo), configuration, user guide, testing guide, frontend
README, `CHANGELOG.md`, README roadmap.
**Next / caveats:** needs HTTPS, because of the service worker that plays the API.

### W6-04 — Helm chart  (2026-12-26, branch `release/10-helm`)
**What:** `deploy/helm/driftwise` installs the web, api, worker and MLflow pods, with Postgres and the
object store bundled or external, optional ingress, demo data and extra workers.
- `scripts/test-helm.sh` installs it on kind, trains a model, checks isolation, upgrades, uninstalls.
- CI job "Helm chart on kind": lint, schema check of the rendered files, then that script.
- The System page leaves out platform links whose address is empty, as on Kubernetes by default.
**Why:** Many teams run everything on Kubernetes; this was on the backlog.
**Decisions:** One scheduler worker, more job workers through `worker.extraReplicas`. Secrets come from
values or from a Secret the operator manages. Bundled Postgres and storage are for trying it out.
**Tests / dry run:** `scripts/test-helm.sh` on kind passed, except network isolation: the development
container's kernel cannot enforce NetworkPolicy, so CI runs that check. Lint clean, all rendered
objects valid (1.34). Backend 702 passed, 2 skipped (SQLite) and 703 passed, 1 skipped (Postgres 16).
Frontend 250 passed; lint, types and both builds OK. Playwright 123 passed, 50 skipped (opt-in);
static demo 4 passed. `make demo` healthy, `make smoke` 6 of 6. External services and the ingress were
checked as rendered files, not installed.
**Docs updated:** new `docs/kubernetes.md`, docs index, deployment guide, testing guide,
`CHANGELOG.md`, README, test numbers.
**Next / caveats:** no images are published, so users build and push their own. Isolation needs a
network plugin that enforces NetworkPolicy.

### W6-05 — Release candidate: one branch with everything, model archive, final review  (2026-12-26, branch `release/v1.0-candidate`)
**What:** `release/v1.0-candidate` contains every earlier branch (PRs #1–#11) and closes what the final
review found open:
- **Archive and restore models** (R-24): column `ml_models.archived_at` (migration
  `0006_model_archive`), `POST /models/{name}/archive` and `/restore`, `GET /models?archived=true`,
  events `model.archived` and `model.restored`; in the console a menu entry with a confirmation, a
  banner and an *Archived* list. `services/models.py:get_active_model` is the guard for new work.
- **Crash alerts:** jobs lost with their worker now write `job.failed` (`jobs.emit_failed`). An
  unexpected error while sending an alert uses up its attempts.
- **Evidently extra** caps pandas below 3.1, and CI installs and tests it. The step imports the package
  first, because pytest would only skip the test when the import fails.
- **nginx tests** (`docker/nginx/test_nginx.py`): routing, client addresses, body limits, headers.
- Tests that settings reach the code that uses them and that suite markers are right.
- The logo is visible on phones; roomier rows on the alerts page; `backups/` is ignored by git.
**Why:** the owner tests one branch, which then merges into `master`.
**Decisions:** archiving instead of deleting, because the history is the audit trail. A model with
unfinished jobs cannot be archived, so no job promotes a version afterwards. The commercial notes of
Phase 7 stay out of this public repository until the owner decides.
**Tests / dry run:** backend 774 passed, 2 skipped on SQLite (96.62 % coverage), 775 passed, 1 skipped
on Postgres 16; the skipped Evidently test passes in its own environment. Frontend 255 passed; lint,
types and both builds OK. Playwright 126 passed; static demo 4 passed. nginx 29 passed. `make demo`
healthy, `make smoke` 6 of 6. Opt-in suites, all run: real stack 2 passed, screenshots 65 passed, demo
tour passed. Live on the stack: archive and restore, a killed worker reported after two minutes, the
documented backup and restore (same row counts after). Migration `0006` up and down with existing
data on SQLite and Postgres. `scripts/test-helm.sh` on kind passed without network isolation, which CI
checks.
**Docs updated:** user guide, API guide, SPEC, architecture, ML core, testing guide, roadmap, review
resolution, showcase numbers, `CHANGELOG.md`, OpenAPI, screenshots.
**Next / caveats:** open owner decisions: licence (R-01), authorship and AI presentation (R-02), final
name, commercial notes. After the merge the stacked PRs can be closed.

### X-01 — Interface review and fixes; plan for 1.1  (2026-12-27, branch `release/11-ux-polish`)

**Done.** Opened every screen at 1440 px (dark, light) and 390 px and fixed what was found; the list
is in [`PLAN-v1.1.md`](PLAN-v1.1.md#x-01-interface-review-and-fixes). [`STATUS.md`](STATUS.md) is the
new start page: branches, action list, how to continue and how to go back.

**Decisions.** `wide` columns of `DataTable` are hidden on phones; their content stays reachable on
the detail page. The theme script is `frontend/public/theme.js`, because the policy allows no inline
scripts; a unit test fails when one is added to `index.html`.

**Tests.** A Playwright test checks at 390 px that tables show their key columns without scrolling.
The full list of `testing.md` ran on this branch.

**Next.** X-02a, feature switches.

### X-02a — Feature switches, stepping the database back  (2026-12-27, branch `release/12-switches`)

**What:** optional parts can be switched off. `services/features.py` holds the list, table
`feature_switches` (migration `0007`) the admin's choices, `DRIFTWISE_FEATURES` fixes them.
`GET /system/features`, `PATCH /system/features/{key}`, event `feature.changed`, page Settings →
Features. `require_feature` guards routes, `gated` and `IfFeature` guard pages and buttons. Parts of
1.1 that are not built yet are in the list with `available=False` and are not shown.
`driftwise migrate --to <version>` moves the database to one version, also backwards.
**Why:** the owner wants to switch off whatever is not needed, and to be able to return to any
earlier working version.
**Decisions:** the switches for the Experiments page and the Playground hide only the pages, because
their API is also used by the model pages and by clients. When the list cannot be read, the console
shows everything and the API decides. Changing a switch needs a signed-in admin, not an API key.
**Tests / dry run:** the full list of `testing.md` passed on this branch; numbers are in the commit
message.
**Docs updated:** user guide, API guide, SPEC, configuration, deployment, frontend guide, changelog,
status page, OpenAPI.
**Next / caveats:** the parallel work on rows 3, 4, 5, 7, 8 and 11 starts from this branch.

### X-02b — System map and Live page  (2026-12-27, branch `release/13-map-live`)
**What:** two pages next to Overview, each behind its switch (`system_map`, `live`):
- `/map` shows data → training → approval gate → serving → monitoring → retraining as linked boxes with
  the platform below. `frontend/src/lib/system-map.ts` works out what each box says.
- `/live` shows predictions per second, latency, right answers, the newest predictions, jobs and events.
- `GET /api/v1/live` (`services/live.py`) feeds both, with a short shared cache (`services/cache.py`).
- The mock API answers it with steady made-up traffic and queues a drift check when idle.
**Why:** a user, or a viewer in a demo, sees at a glance where things are and what happens now.
**Decisions:** polling, not WebSockets (ADR 0007). No migration and no setting.
- The endpoint works while either page is on, because the map needs it too.
- It counts predictions, not requests: a batch stores one row per prediction. It has no error share,
  because failed predictions are not stored and `/metrics` counts per process.
- Right answers covers the newest 1,000 of 24 hours. Only complete 5-second buckets are drawn.
- Lines on the map move only for a running job, traffic, or a version trained, promoted or rolled back
  in the last minute. Pause and reduced motion stop them.
- Object storage is only a link ("Not checked here"), because the API does not know its state.
- The mock's live traffic is separate from its 24-hour counts, so the two do not add up.
**Measured:** one uncached snapshot takes 5.5 ms on SQLite and 7.1 ms on Postgres 16 with 200,000
predictions; with 100,000 more in the last five minutes 221 ms and 131 ms (`docs/performance.md`).
**Tests / dry run:** the full list of `testing.md` passed on this branch; numbers are in the commit
message. Pages checked on screenshots in dark and light, at 390, 1024 and 1440 px.
**Docs updated:** user guide, API guide, SPEC, frontend, performance, architecture, ADR 0007, docs index,
`CHANGELOG.md`, OpenAPI.
**Next / caveats:** there are no screenshots of the two pages in the docs yet (X-11).

### X-03 — Limited API keys, Python client, Connect page  (2026-12-27, branch `release/14-connect-mcp`)
**What:** API keys have an access level (`read`, `predict`, `full`) and an optional expiry (migration
`0008_api_key_access`). `clients/python` is a small typed client. The page `/connect` (feature `connect`)
shows the address, the way to a key, and code with a real row of the chosen model.
**Why:** programs outside need a safe key and an example that works at once.
**Decisions:**
- `api/deps.py` checks the level for every route: `GET` needs `read`, everything else `full`. A route opens
  itself to `predict` keys with `@predict_access` (and in the mock API through `PREDICT_ROUTES`). New
  `POST` routes that a predict key should use need both.
- The API creates `full` keys without expiry unless told otherwise, as before. The form in the console starts
  with *Predict* and 90 days. `expires_in_days` instead of a date avoids time zone questions. Neither can
  be edited later: create a new key.
- Session-only routes answer `session_required` to keys of any level.
- The downgrade of `0008` revokes limited and expiring keys, because the old code would treat them as full.
- The client is called `driftwise-client` (import `driftwise_client`), returns plain dictionaries with
  types, repeats only `GET`, follows no redirects, and is not on PyPI. No licence is stated.
**Tests / dry run:** see the commit messages. Every operation of the OpenAPI document is called with every
level; the migration ran up and down with data on SQLite and Postgres 16; the client's tests call the real
API over HTTP.
**Docs updated:** user guide, API guide, SPEC, frontend guide, testing guide, `SECURITY.md`,
`CHANGELOG.md`, OpenAPI.
**Next / caveats:** the PowerShell scripts passed the PowerShell parser but were not run.

### X-04 — MCP server  (2026-12-27, branch `release/14-connect-mcp`)
**What:** `driftwise-mcp` in the client package (extra `[mcp]`): 14 read-only tools and the prompts
`why_drifting` and `daily_report`, over stdin/stdout or HTTP. Feature `mcp`, off by default. Compose profile
`mcp` with its own small image (`docker/mcp.Dockerfile`), `make mcp`, a Claude tab on the Connect page.
**Why:** people can ask an AI tool about their models without giving it any way to change them.
**Decisions:**
- HTTP mode passes the caller's API key through instead of having its own token: roles, levels, expiry and
  revocation apply per person, and the container holds no secret. A wrong key can list the tool names, which
  are public, but every tool answers with the API's `401`.
- The feature is checked with `GET /system/features` before every tool and prompt, so a switch acts at once.
  The tools stay listed while it is off and say what to do.
- An own image instead of the backend image: no database driver, no ML libraries, no change to the backend's
  lock file. `make mcp` starts only this service, so it does not restart a demo stack with other settings.
- Predictions and dataset rows are not offered, because they may be personal data. Feature statistics are.
- Package `mcp` 2.x; its API differs from 1.x.
**Tests / dry run:** see the commit message.
**Docs updated:** user guide (Asking an AI tool), configuration, API guide, SPEC, architecture, setup and
testing guides, `SECURITY.md`, client README, `CHANGELOG.md`.
**Next / caveats:** no real AI program was connected yet; a small MCP client checked the
container after `make demo` and `make mcp` (key needed, limited keys, the switch, foreign hosts refused).
The Helm chart does not contain the MCP server. Actions with confirmation are for later.

### X-10a — Model cards  (2026-12-27, branch `release/15-model-insight`)
**What:** feature `model_cards`: page `/models/:name/versions/:version/card`, `GET
…/versions/{v}/card?format=json|md`, `PUT /models/{name}/card`, table `model_card_texts` (migration
`0009`), event `model.card_updated`. The demo models have texts.
**Why:** one page that tells a reviewer what a version is for, how it was made and who approved it.
**Decisions:** the three written texts belong to the model, not to a version, because purpose and
limits rarely change with a retrain and would otherwise have to be copied every time. All other facts
come from the registry, the training job, drift reports and labelled predictions of exactly that
version; a missing fact is `null` and shown as "not recorded". The server writes the Markdown, so API
users get it too, and escapes text from people and data. Printing uses the browser and always the
light theme (`globals.css` limits the dark tokens to screens).
**Tests:** `test_model_cards.py`, `model-card.test.tsx`, `e2e/model-tools.spec.ts`.
**Next / caveats:** the texts have no version history.

### X-10a — "Why this prediction?"  (2026-12-27, branch `release/15-model-insight`)
**What:** feature `explanations`: `core/explain.py`, `POST /models/{name}/explain`, a chart in the
Playground and in the new details dialog of the prediction log.
**Why:** a single prediction can be questioned, and global feature importance does not answer that.
**Decisions:** sampled Shapley values with paired (forward and reverse) orders instead of the `shap`
package: no new dependency, works with any scoring function, and the parts add up exactly to the
difference. `explain_row` takes a frame and a function that returns one number per row, so it also
covers regression, text and missing inputs; tests prove that with plain scikit-learn pipelines. The
service passes the probability of the predicted class, as the API has only classifiers with numeric
inputs. Limits: 200 samples, 20,000 scored rows, no new chunk after 10 s. 30 inputs take about 0.1 s.
Same role and API key level as `predict`. Versions other than the champion are loaded for each request and not cached.
**Tests:** `test_explain.py` (linear model and an interaction with known answers), `test_explanations.py`,
`explanations.test.tsx`, `e2e/model-tools.spec.ts`.
**Next / caveats:** when regression models arrive, `services/explanations.py` must pass the predicted
value instead of a probability, and `Contribution.value` must allow text and null.

### X-10c — Batch predictions  (2026-12-27, branch `release/15-model-insight`)
**What:** feature `batch_scoring`: `services/batch.py`, job type `batch_predict`, `POST
/batch-predictions`, `GET /batch-predictions/{job_id}/download`, page `/models/:name/batch` (from the
Playground and the model menu), setting `DRIFTWISE_BATCH_RETENTION_DAYS`. No migration.
**Why:** many users have a file, not a program.
**Decisions:**
- Batch rows do not go into the prediction log or the prediction metrics: a file is often old or trial
  data and would distort drift checks, live accuracy and retraining.
- Bad rows stay in place with a reason instead of failing the file; the job fails when no row can be
  scored. Structure problems (missing columns, uneven rows) are refused at upload.
- The version is fixed at upload. `POST /jobs` does not accept `batch_predict`, so nobody can name a file.
- Files are read as text with Python's `csv`, in chunks of 5,000 rows, so original cells are returned
  unchanged. 200,000 rows with 4 inputs took 2.4 s, with the same peak memory as 20,000 rows.
- The result appears only when complete (`.part`, then a rename). There is no automatic retry: a job
  whose worker died is marked failed as before, and the user uploads again. The scheduler's worker
  deletes everything in `DATA_DIR/batch` after the retention time, including such leftovers.
- The checks of dataset uploads moved to `datasets.check_file`, the drop zone to `csv-upload.tsx`; both
  are used by datasets and batches.
**Tests:** `test_batch.py`, `batch.test.tsx`, `e2e/model-tools.spec.ts`.
**Next / caveats:** API and worker must share `DATA_DIR`, as for datasets. With regression models, the
probability columns must go.

### X-07 — AI connection, insights and assistant  (2026-12-27, branch `duet/16-ai`, worktree `work/16-ai` on `release/15`)
**What:**
- **Connection** (admins, console session only): `GET/PUT/DELETE /ai/settings`, `POST /ai/settings/test`
  (tries unsaved fields), `GET /ai/usage`, `GET /ai/status` (any viewer, no secrets). Page Settings → AI.
  Providers in `services/ai/providers.py`, one abstraction (`complete` and `stream`) over plain `httpx`:
  Claude (Messages API, `anthropic-version: 2026-10-21`, default model `claude-opus-5-6`), OpenAI
  (`max_completion_tokens`), Gemini (`x-goog-api-key` header, never in the URL), Vertex AI (RS256 JWT from
  the `service.json` via PyJWT, exchanged for an access token, cached per account) and OpenAI-compatible
  servers (`max_tokens`, key optional).
- **Secrets** (`services/ai/crypto.py`): Fernet with an HKDF-SHA256 key from `DRIFTWISE_ENCRYPTION_KEY` or
  `DRIFTWISE_SECRET_KEY`; `DRIFTWISE_ENCRYPTION_OLD_KEYS` + `driftwise rotate-secrets` for rotation. The API
  returns `has_key` and `key_hint` (`…1234`) only; events record changed field names, not values;
  provider error texts are scrubbed of the key; redirects are not followed.
- **Usage** (`services/ai/usage.py`): tokens per UTC month and part (`insights`, `assistant`, `test`);
  the monthly limit gives `429 ai_limit_reached` with `Retry-After` to the next month.
- **Tools** (`services/ai/tools.py`): the MCP server's read-only scope (16 tools), run with the asker's role
  and the current switches; `list_predictions` only with **Allow single predictions**, `live_now` only with
  `live`/`system_map`, experiments tools only with `experiments`. Results are wrapped in
  `<data source="…">…</data>` with `<`/`>` JSON-escaped inside, so data cannot close the wrapper.
- **Insights** (`ai_insights`, off): `GET /insights/overview|models/{name}|drift-reports/{id}`. Rule-based
  notes without an AI; with one, the same facts go to the model and every number in its notes is checked
  against the facts (`insights.grounded`), otherwise the rules are shown with `fallback_reason`. AI notes
  cached in `ai_insights` by a fingerprint of the rounded facts, provider and model, at most 6 h.
- **Assistant** (`ai_assistant`, off): `/assistant/conversations` (list, create, get, rename, delete, own
  chats only) and `POST …/{id}/messages`, Server-Sent Events `start`, `tool`, `delta`, `error`, `done`
  with `X-Accel-Buffering: no` and `Cache-Control: no-store, no-transform`. Tool loop up to 6 rounds,
  8 calls each; Claude's thinking blocks and Gemini's thought signatures are sent back unchanged within one
  answer; a stopped stream still stores the partial answer.
- Migration **`0010`** (down `0009`): `ai_settings`, `ai_usage`, `ai_insights`, `ai_conversations`,
  `ai_messages` (cascade from users). Events `ai.settings_changed`, `ai.disconnected`.
- Console: `components/ai/insight-notes.tsx` (overview, model overview tab, drift report),
  `components/ai/assistant-panel.tsx` (**Ask** in the top bar, right sheet with history),
  `lib/api/stream.ts` (SSE over `fetch`), `pages/settings/ai.tsx`. Mock API: `src/mocks/ai.ts` with a
  canned streamed answer built from the demo data.

**Why:** the owner wants explanations next to the numbers and a way to ask questions, with any of five AI
providers, everything switchable and off by default, keys safe and raw rows only on purpose.

**Decisions:**
- AI settings and the assistant are session-only (`403 session_required` for API keys): machines use the
  MCP server, and a leaked key cannot read the connection or spend tokens. `/ai/status` and insights accept
  read keys.
- `require_feature` now only authenticates; role, key access and the session rule stay with the route.
  Before, an API key on a session-only route behind a switch got `insufficient_scope` instead of
  `session_required`.
- The settings routes are not behind a switch, so an admin can connect and test before switching a part on.
- The assistant's tools call the services directly (not the HTTP API) with a fresh session per call; every
  tool's minimum role equals its `GET` route (all viewer), and a test proves an editor-only tool would be
  neither offered to nor run for a viewer.
- Answers are plain text in the console (paragraphs and `- ` lists), links only for console paths.
- The pinned `httpx` 0.29.0 and `httpcore` 1.0.9 were added to `requirements.lock` by hand (same versions
  as the dev lock); `cryptography` became a direct dependency (already locked).

**Tests:** backend `tests/unit/ai/test_providers.py` (each adapter's request and answer mapping, streaming,
errors, redaction, no redirects, Vertex JWT and token reuse, with `httpx.MockTransport`),
`tests/unit/ai/test_crypto_and_rules.py` (encryption round trip and rotation, wrapper delimiting, argument
checks, number check, rules), `tests/integration/test_ai.py` (settings CRUD, masking, encryption at rest,
RBAC and session-only, validation, disconnect, unreadable key, connection test, log capture, limits,
switches and `DRIFTWISE_FEATURES`, insights rule/AI/cache/fallback, model and report insights, chats per
owner, streaming with a fake Claude and a tool call, errors mid-stream, history, cascade on user delete,
tool scoping). `test_security_auth.py` lists the 15 new operations. Frontend `pages/__tests__/ai.test.tsx`
(Settings → AI, insights, assistant; MSW), `lib/api/stream.test.ts`; e2e `e2e/ai.spec.ts` (mock mode),
Settings → AI added to the a11y sweep and the real-stack route list.

**Ran:** backend full suite 978 passed, 2 skipped (Postgres and Evidently not available); ruff, ruff format,
mypy clean. Frontend vitest 37 files, 320 tests passed; eslint, prettier, `tsc -p tsconfig.app.json` clean;
`vite build` and `vite build --mode demo` with `check-dist` OK. `tsc -b` fails only on
`e2e/a11y.spec.ts` because the borrowed `node_modules` lacks `@axe-core/playwright` (not caused here).
**Not run:** Playwright (e2e), Docker builds, the nginx container test (`docker/nginx/test_nginx.py`), the
Postgres variant of the migration, and any real AI provider (all adapters are tested against recorded
request and answer shapes only). Caddy's `encode` in front of the stream was not checked.

**Next / caveats:**
- Run a real `uv pip compile` refresh to confirm the hand-added lock lines.
- Try each provider once with a real key; the OpenAI-compatible path needs a model with tool calls.
- Helm: `DRIFTWISE_ENCRYPTION_KEY` is not wired into the chart's Secret yet (the derived key from
  `secret-key` works meanwhile).
- The usage limit is checked before each call; a running answer can end slightly above it.

### X-10b — Alert or retrain when live accuracy falls  (2026-12-27, branch `duet/17-accuracy-alerts`)
**What:** feature `accuracy_alerts` (on by default). `core/quality.py` (the rule, pure functions),
`services/accuracy.py`, job type `accuracy_check`, job trigger `accuracy`, table `accuracy_checks` and
six policy fields `accuracy_enabled`, `accuracy_floor`, `accuracy_drop`, `accuracy_window_hours`,
`accuracy_min_labels`, `accuracy_action` (migration `0011`, `down_revision` `0009`), events
`accuracy.dropped` / `accuracy.recovered`, `GET /models/{name}/accuracy`, `POST /jobs` with type
`accuracy_check`. Console: status badge in the model header, a **Live accuracy** card on the
Monitoring tab (chart of checks against their threshold, "Check now"), the threshold as a red dashed
line on the Overview tab's accuracy chart, a **Live accuracy** card on the Policy tab, an alert-channel
filter "Live accuracy". The demo seed writes an accuracy check with every daily drift check; the mock
API builds checks every six hours.
**Why:** drift only says that the inputs moved. With labels, the model's real quality can be watched,
which is what SageMaker's model quality monitoring does (PLAN §X-10).
**Decisions:**
- Threshold = the stricter of an absolute floor and "at most `drop` points under the champion's
  hold-out accuracy"; default only the drop (5 points), because one fixed floor does not fit every
  model. At least one rule must stay set (422), and `null` clears either through `PUT /policy`
  (only these two fields: elsewhere `null` still means "keep").
- Only the **current champion's** labelled predictions count (by prediction time). A newly promoted
  champion therefore starts at "too few labels" instead of inheriting the old version's mistakes,
  and a retrain that promoted cannot trigger itself again.
- The state is the result of the last check that decided something (`ok`/`low`). Checks with too few
  labels, no threshold or no champion keep it. Events fire only when it changes.
- The action only changes the severity and the retrain: `alert` → `accuracy.dropped` as `warning`
  (default alert channels send it), `retrain` → `info` plus a retrain, `both` → both. Notifications go
  through the existing alert channels (release 08); no second notification path.
- Retrain cooldown: none while a `train` or `retrain_pipeline` of the model is active, and none within
  `accuracy_window_hours` after a drift or accuracy retrain **succeeded**. A low check queues a retrain
  at every check after that (like drift), alerts only once.
- Accuracy checks are their own job type next to `drift_check`, on the same interval
  (`drift_check_interval_minutes`), so they show in Jobs and Live, can be started by hand and never
  duplicate (a queued check or a retrain blocks the next). `scheduler.tick` now takes `settings`
  to read the switch; without it, it reads `get_settings()`.
- An accuracy retrain skips the drift check: `retrain_pipeline` with `accuracy_check_id` trains
  directly; the version's trigger tag is `accuracy`.
- Switch off: the scheduler stops queueing accuracy checks, a check queued before fails with
  `feature_disabled`, the route and `POST /jobs` answer `403 feature_disabled`, and changing an
  `accuracy_*` policy field answers 403 (sending the unchanged values is accepted, so a form that sends
  the whole policy still saves; the console leaves them out anyway).
- The migration's downgrade deletes `accuracy_check` jobs, because the older code cannot list a job type
  it does not know. Retrains with the trigger `accuracy` stay (trigger is free text there).
- Seed: accuracy checks are paused with the drift checks while the history is written, and the seed
  ends with an accuracy check too, so the first scheduled one waits one interval (R-16).
**Fixed on the way (own commit):** drift events of *live* checks were emitted with the report's time,
which `events.emit` treats as replayed history, so `drift.detected`, `drift.cleared` and the
`retrain.triggered` they cause never reached an alert channel. Only replayed checks (`now=`) pass a
time now. Test `test_a_live_drift_check_alerts_but_replayed_history_does_not`.
**Tests:** `tests/unit/core/test_quality.py` (thresholds, rounding, too few labels, transitions),
`tests/unit/api/test_policies_events.py` (defaults, validation, clearing), `tests/unit/api/test_db.py`
(migration 0011 up/down with data), `tests/integration/test_accuracy.py` (scheduler → check → event →
real webhook → retrain → version trigger; state changes; cooldown; champion-only counting; switch;
API), `test_seed.py`, `test_worker.py`, `test_alerts.py`; frontend `pages/__tests__/accuracy.test.tsx`,
`mocks/handlers.test.ts` ("live accuracy"), `e2e/monitoring.spec.ts` (new test, not run here).
**Ran:** backend full suite 922 passed, 2 skipped (Postgres URL, Evidently extra) on SQLite with
`/home/claude/venvs/verify`; ruff, ruff format, mypy clean. Frontend: vitest 36 files, 314 passed;
eslint, prettier, `tsc -b` clean except `e2e/a11y.spec.ts`, which cannot find `@axe-core/playwright` in
the borrowed `node_modules` (not caused by this change).
**Not run:** Playwright (no runs allowed here), Postgres, Docker. Migration tested on SQLite only.
**Next / caveats:** the coordinator re-chains `0011` after the other 1.1 migrations. Shared files
touched: `services/features.py` (switch available), `db/models.py`, `services/events.py`,
`services/policies.py`, `services/monitoring.py` (fix), `services/seed.py`, `worker/scheduler.py`,
`worker/runner.py`, `worker/handlers.py`, `api/app.py`, `api/routers/jobs.py`, `api/routers/models.py`,
`api/schemas/jobs.py`, `api/schemas/models.py`, `docs/api/openapi.json`; console `lib/api/types.ts`,
`hooks.ts`, `endpoints.ts`, `lib/format.ts`, `lib/system-map.ts`, `mocks/db.ts`, `mocks/handlers.ts`,
`mocks/data/story.ts`, `components/common/event-item.tsx`, `pages/settings/alerts.tsx`,
`pages/jobs/jobs-list.tsx`, `components/jobs/launch-job-dialog.tsx`, the model tabs. Live accuracy
needs labels; a model without feedback stays "Accuracy unknown".

### X-08 — Lineage, data checks, "try all algorithms"  (2026-12-27, branch `duet/18-lineage-tuning`)
**What:** three optional parts, each with a switch (all on by default), and migration `0012`
(`down_revision` `0009`; the coordinator re-chains it).
- `lineage`: `services/lineage.py`, `GET /models/{name}/lineage[?version=]` → nodes (dataset,
  labelled predictions, job, MLflow run, version, predictions, drift reports) and edges, each node
  with id, kind, label, timestamp, status and a console link. Console: a **Lineage** card on the
  version page (`components/lineage/lineage-view.tsx`, lanes from `lib/lineage.ts`) and a
  **Lineage layer** switch on the system map (`?layer=lineage`); boxes from `md` up, a list below
  and on demand.
- `data_checks`: `core/data_checks.py` (pure), `services/data_checks.py`. Train, retrain (when it
  trains) and tune jobs check the reference rows plus the labelled production rows that training
  keeps, against the reference profile: missing values, types, ranges, new classes. Report on
  `jobs.data_checks` and `datasets.checks`; policy field `data_check_policy` (`warn`/`block`);
  `block` fails the job before training with "Data checks failed and the policy blocks training: …".
  Event `data_checks.failed`. `POST /datasets/{id}/checks`; uploads with a model are checked on
  arrival. Console: card on job and dataset pages, select in the policy tab.
- `tuning`: job type `tune` (`core/tuning.py`, `services/tuning.py`, `handle_tune`). Trials per
  algorithm from a small grid or random ranges, round-robin, seeded, bounded (1–20 per algorithm,
  10–3600 s budget). Each trial is an MLflow run nested under a parent run of the job
  (`driftwise.kind`, `driftwise.job_id`, `val_*` metrics). The winner is trained by `run_training`
  on the same frame → candidate → normal gate. The running job publishes its leaderboard in
  `result.tuning` (`jobs.set_partial_result`). Console: launch dialog option, leaderboard card.
**Why:** PLAN X-08 (Databricks lineage, data quality, AutoML) and the tuning line of X-10.
**Decisions:**
- Tuning never scores on the hold-out: `split_for_training` sets it aside exactly as `train` does,
  trials use a second split of the training rows (25 % validation). The gate's comparison with the
  champion therefore stays fair after a search.
- The winner: best policy metric among trials within `guardrail_tolerance` of the best trial on each
  guardrail metric; ties by guardrail metrics, then trial order. Fit time is never a tie-breaker,
  so the same data and seed always give the same winner (also on another machine).
- The time budget only stops new trials; the final training and the gate always run.
- Data checks judge the rows training really uses (`feedback_cap` was extracted from
  `build_training_frame`), not all labelled rows. Thresholds are constants (`Thresholds`: 5 %
  more empty than the reference, 1 % outside the range widened by 10 %); only warn/block is a policy
  field. Features are numeric only, so "new categories" applies to the target classes.
- Versions are now tagged `driftwise.job_id` (also MLflow runs); lineage falls back to the job whose
  result names the version for older ones. Model cards also find tune jobs.
- The downgrade of `0012` turns tune jobs into train jobs (same result fields) because the older
  API cannot list an unknown type.
- The demo seed loads and checks the data itself so seeded jobs carry checks with backdated events.
- The old "Lineage" card of the version page (run, trigger, rows) is now called "Training data".
**Tests / dry run:** see the two commit messages. Backend: whole suite on SQLite 923 passed,
2 skipped; ruff, mypy clean; new `test_tuning.py` (end to end on iris with a small budget, MLflow
nesting, determinism, budget, switch, 422s), `test_data_checks.py`, `test_lineage.py`, unit tests
`core/test_data_checks.py`, `core/test_tuning.py`, the `0012` migration up/down with rows. Frontend:
vitest 320 passed, lint, prettier, `vite build` (also demo). Docs link check: 0 broken.
**Not run:** Postgres 16 (no server here); Playwright (`e2e/lineage-tuning.spec.ts` is new, and the
a11y and console specs gained the lineage routes); `tsc -b` on `e2e/` fails here only because the
borrowed `node_modules` lacks `@axe-core/playwright`.
**Docs updated:** user guide (Try all algorithms, Data checks before training, Lineage, system map,
policy table, jobs, datasets, Features table), API guide, `ml-core.md` (§5.1, §5.2, run helpers),
SPEC, frontend guide, glossary, `CHANGELOG.md`, OpenAPI.
**Shared files touched (merge with care):** `services/features.py` (three entries now available),
`db/models.py` (`JOB_TYPES` + `tune`, three columns), `services/events.py` (`data_checks.failed`),
`services/policies.py` (`data_check_policy`), `services/training.py` (`load_training_data`,
`job_id`, `data`), `services/seed.py`, `worker/handlers.py`, `api/schemas/jobs.py`,
`api/routers/jobs.py`, `core/registry.py` (`start_run`/`finish_run`, tag constants),
`core/training.py`, `core/datasets.py`; frontend `lib/api/types.ts`, `hooks.ts`, `endpoints.ts`,
`mocks/db.ts`, `mocks/handlers.ts`, `launch-job-dialog.tsx`, `system-map.tsx`, `live-controls.tsx`;
`docs/api/openapi.json` (regenerate after stacking); the RBAC and route-guard lists in
`test_api_rbac.py` and `test_security_auth.py`.
**Next / caveats:** the MCP server has no lineage tool yet; trial runs appear on the Experiments
page next to training runs (they carry `driftwise.kind`, so a filter could hide them later). The
mock API keeps no MLflow runs for trials, so its leaderboard shows no run links.

### X-05 — "Simulate drift" demo story  (2026-12-27, branch `duet/19-demo-notebooks`)
**What:** feature `simulate_drift` (on): `services/demo_story.py`, job type `demo_story`,
`POST /models/{name}/demo-story` (editor, full key) and `GET …/demo-story` (viewer), event `demo.started`,
setting `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS` (300). Console: `components/models/demo-story.tsx` (button,
confirmation, steps panel) on the model page and the system map (a model menu on the fleet view), a banner on
simulated drift reports, the job type in the job list. `scripts/demo-story.sh` and `.ps1`. No migration.
**Why:** a viewer can follow detection, retraining, approval and recovery without waiting for real drift.
**Decisions:**
- The job sends the traffic (`simulation.simulate`, 60 % labelled) and checks **exactly that window**
  (`run_drift_check(window_start=…)`), so older calm traffic cannot hide the drift. Defaults: 600 requests,
  drift 0.7 on every input; the check's `min_samples` never exceeds `n`, and `n` is raised to the policy's.
- It does not wait for the retrain: one worker runs one job at a time. `view()` puts the story job and the
  retrain it led to together as four steps (`traffic`, `check`, `retrain`, `gate`); the steps of a running job
  come from its progress (0.7 = traffic sent).
- The normal path first: the policy queues the retrain (trigger `drift`). Only when it declined (auto-retrain
  off, or the drift-retrain cooldown of `queue_retrain`) and `retrain` is true, the story queues one itself
  (trigger `manual`, `params.demo_story_job_id`). The gate always decides. Viewers see this in the step text.
- Marked as simulated everywhere: prediction source `simulator`, `result.simulated` on the drift report
  (API field `simulated`), "(simulated)" in `drift.detected`/`drift.cleared`/`retrain.triggered` titles and
  `payload.simulated`. The retrain and its version are real, on purpose.
- Flood guard in the database, so it holds across API processes: one story per model (`409
  demo_story_running`), and a cooldown per model counted from the last story (`429 demo_story_cooldown`,
  `Retry-After`). The confirmation dialog is the console's guard; the button is behind `PermissionGate
  capability="simulate"` (editors).
- On the map's fleet view, the panel appears for models whose story the live snapshot shows running, and
  stays until it is half an hour old.
**Found and fixed on the way (own commit `fix(alerts)`):** live drift checks never alerted, because their
events were stored with an explicit time, which `events.emit` treats as replayed history. Only checks with
`now` (the demo seed) count as replayed now. The integrator may want this on its own.
**Tests:** `test_demo_story.py` (the loop with promotion, the story's own retrain, cooldown, refusals),
`test_demo_story_steps.py` (every step state), `demo-story.test.tsx`, a test in `e2e/model-tools.spec.ts`
(not run), `test_alerts.py` (the fix). Both scripts ran against `driftwise dev --demo`.
**Docs updated:** user guide (Simulate drift, Features), API guide, configuration, SPEC, testing, frontend,
`SECURITY.md`, `CHANGELOG.md`, OpenAPI.
**Next / caveats:** a second story soon after the first is often held back by the gate (the champion already
learned the shift); the docs say so. The mock's retrain runs its own drift check instead of reusing the
story's report. The demo story runs only through the API, not as `driftwise` CLI command.

### X-06 — JupyterLab workspace  (2026-12-27, branch `duet/19-demo-notebooks`)
**What:** compose profile `notebooks` with `docker/notebooks.Dockerfile` (python:3.12-slim) and
`docker/notebooks/start.py`; `make notebooks`, `scripts/dev.sh notebooks`, `scripts/dev.ps1 notebooks`;
three examples in `notebooks/`; feature `notebooks` (off); setting `DRIFTWISE_NOTEBOOK_URL`, endpoint
`GET /system/notebooks`; compose variables `DRIFTWISE_NOTEBOOK_BIND_ADDRESS`, `_PORT`, `_TOKEN`, `_PASSWORD`,
`_HOSTNAMES`, `_API_KEY`. Console: `components/common/notebook-link.tsx` ("Open in notebook" on models (menu)
and datasets, a JupyterLab link under Settings → System). No migration.
**Why:** the console operates models; exploring data and trying ideas needs a notebook.
**Decisions:**
- Image: `docker/notebooks/requirements.in` + `clients/python`, with `backend/requirements.lock` as
  constraints, so MLflow, scikit-learn, pandas, NumPy and matplotlib match the platform. JupyterLab itself is
  only ranged (`>=4.4,<5`): there is no lock for it yet (see caveats).
- `start.py` decides the sign-in, because JupyterLab with an empty token runs open: a token, or a password
  (hashed with `jupyter_server.auth.passwd`, token then empty), or a random token printed in the log.
  JupyterLab's host check stays on; `DRIFTWISE_NOTEBOOK_HOSTNAMES` adds names. Examples are copied into the
  work volume (`notebooks-work`) once and never overwritten.
- Its own bind address variable (default `127.0.0.1`), so `DRIFTWISE_BIND_ADDRESS=0.0.0.0` for the console
  does not publish it. No database, storage or signing secrets; API with a user's key
  (`DRIFTWISE_NOTEBOOK_API_KEY` optional), MLflow over HTTP (artifacts go through the MLflow server).
  `cap_drop: ALL`, `no-new-privileges`, uid 10001. Not `read_only`: JupyterLab writes runtime files.
- The address is not in the public `/system/info`: `GET /system/notebooks` needs a sign-in and the switch.
  A URL with userinfo, query or fragment stops the start (it would show a token to every user). The console
  never embeds JupyterLab; links use `target="_blank" rel="noopener noreferrer"`, and the hook does not even
  ask for the address while the switch is off.
- The second example logs runs to the MLflow experiment `notebooks` and does not register versions, so it
  cannot touch the registry aliases that Driftwise manages.
**Tests:** `test_notebooks.py` (route, switch, validator), `test_notebooks_profile.py` (notebooks parse,
carry no outputs, compile, only import what the image installs; `start.py` never runs without a token;
compose profile private and secret-free, `docker compose --profile notebooks config`), `notebooks.test.tsx`.
**Docs updated:** user guide (Notebooks, Features), setup guide, configuration, deployment (security section,
checklist), API guide, SPEC, architecture, testing, `SECURITY.md`, `README.md`, `CHANGELOG.md`, OpenAPI.
**Next / caveats:** **not built or started here** (no installs or Docker builds allowed): the end-to-end run
must `docker compose --profile notebooks build notebooks`, `make notebooks`, open the printed address, run
the three examples with a key, and check that `/lab` without the token asks for it. If the build fails on a
constraint conflict between JupyterLab and `backend/requirements.lock`, compile a lock for the image
(`uv pip compile docker/notebooks/requirements.in clients/python/pyproject.toml -c backend/requirements.lock
--python-version 3.12 -o docker/notebooks/requirements.lock`) and use it as the constraint: **lock refresh
needed** for full reproducibility either way. The password case of `start.py` was not run (needs
`jupyter_server`). Not in the Helm chart.

### X-09 — Shadow testing of a challenger before approval  (2026-12-27, branch `duet/20-shadow`)
**What:** feature `shadow` (on by default). Migration `0014` (renumbered `0013` with down_revision `0012` when it was stacked on `duet/19`; built with down_revision `0009`; the integrator
re-chains it): tables `shadow_tests`, `shadow_predictions`, five policy fields (`require_shadow`,
`shadow_min_samples`, `shadow_min_agreement`, `shadow_min_labeled`, `shadow_min_accuracy_delta`).
`core/shadow.py` (comparison and rule, pure), gate code `shadow_not_passed` in `core/promotion.py`,
`services/shadow.py` (background scorer + start/stop/finish/sweep), router
`/models/{name}/shadow-tests` (list, start, get, stop, rows), events `shadow.started/stopped/completed`,
metric `driftwise_shadow_requests_total{model,outcome}`, settings `DRIFTWISE_SHADOW_WORKERS` (2),
`DRIFTWISE_SHADOW_QUEUE_SIZE` (200), `DRIFTWISE_SHADOW_REFRESH_SECONDS` (5). Console: shadow panel on the
model Overview and the version page, start dialog (also in the model's arrow menu), policy fields,
gate card copy, banner text. MSW mocks for every endpoint with a running demo test of
`breast-cancer-screening` v4.
**Why:** offline hold-out scores describe old data; before a challenger replaces the champion, it should
show how it behaves on today's traffic without callers noticing.
**Decisions:**
- **Never in the caller's way.** `PredictionService.predict` offers the request to `ctx.shadow` only
  after its rows are committed. `offer()` is in-memory (cached "which test runs", a random draw,
  `queue.put_nowait`). A bounded queue with N daemon threads scores the candidate; a full queue drops
  the request and counts it; a candidate error is counted with `last_error`. Drops are written by the
  scorers (or on the next idle tick), never by the request. The test with a 1-second fake candidate
  shows 8 requests answered at normal speed with identical answers.
- **One running test per model** (409 `shadow_running`). Sampling is per request (all rows of a
  sampled request). The request budget counts scored requests (not drops).
- **Comparisons are computed on read** from `shadow_predictions` joined to `predictions`, so labels sent
  later through `/feedback` count without bookkeeping. Latency percentiles use the newest 5,000 rows.
  The verdict always uses the model's *current* policy; `result` freezes numbers and verdict at the end.
- **The gate:** with `require_shadow`, a candidate that would be promoted gets `shadow_not_passed`
  instead, stays the challenger (not rejected) and a gate test starts (25 %, 7 days, replacing a
  running test). That test completes as soon as the evidence is complete (`min_samples`, plus
  `min_labeled` when accuracy counts); then pass + auto-promote → promoted ("auto: passed the promotion
  gate and …"), pass without auto-promote → waits for review, fail on agreement/accuracy → rejected,
  out of time → stays challenger. Nothing happens if the champion changed meanwhile. The gate looks for
  the newest test of the version **against the current champion**.
- **Switched off but required:** fail closed — the decision stays `shadow_not_passed` with the
  message "shadow testing is switched off in this workspace …", no test starts. Turning the feature off
  invalidates this process's cache at once (others within the refresh time).
- Manual promotion is not blocked (same as overriding a rejected candidate). Promoting the tested
  version stops its test (`promoted`), archiving the model stops it (`archived`), the worker's scheduler
  tick closes tests past their end time. Simulated traffic is offered per batch after its commit.
- Without a champion the requirement does not apply (nothing to compare with).
**Tests:** `tests/unit/core/test_shadow.py` (stats, percentiles, every verdict reason and message),
`test_promotion.py` (new `TestShadowRequirement`, all reason codes), `test_policies_events.py` (fields,
ranges, gate wiring), `tests/integration/test_shadow.py` (16: lifecycle and rows linked to prediction
ids, refusals, slow candidate — latency and answers unchanged, drops counted —, broken and unloadable
candidate, seeded sampling and request budget, switch off/on, labels → accuracy of both, gate holds back
then promotes, gate rejects on low agreement, gate with the switch off, gate evidence lookup, promote/
archive end the test, sweep by time), RBAC and spec-role tables, `test_db.py` tables; frontend
`pages/__tests__/shadow.test.tsx` (6), mocks `handlers.test.ts`/`db.test.ts` (verdict messages identical
to the backend), `gate-decision.test.tsx`, `models.test.tsx` (promote stops the test),
`e2e/model-tools.spec.ts` + a11y and console smoke entries.
**Ran:** ruff + mypy clean; full backend suite 936 passed, 2 skipped (Postgres URL, evidently extra);
migration up/down via `test_db.py` (autogenerate diff empty, downgrade to base); frontend tsc, eslint
(max-warnings 0), prettier check, vitest 36 files / 315 tests, `vite build` + `check-dist` OK.
**Not run:** Playwright (no browser runs allowed now; the coordinator runs e2e), Postgres.
**Next / caveats:**
- Shared files touched: `services/features.py` (`shadow` available), `services/events.py`,
  `services/models.py` (promote/archive hooks), `services/training.py` (`_judge` takes the session),
  `services/serving.py` (`PredictionOutcome.features/schema`), `api/app.py` (router + tag),
  `api/routers/system.py` (feature PATCH invalidates the scorer), `config.py`, `docker-compose.yml`,
  `.env.example`, `docs/configuration.md`, `docs/api/openapi.json`, frontend `types.ts`, `endpoints.ts`,
  `hooks.ts`, `errors.ts`, `permissions.ts` (capability `shadow`), `event-item.tsx`, `mocks/db.ts`,
  `mocks/handlers.ts`, `model-detail.tsx`, `overview-tab.tsx`, `version-detail.tsx`, `policy-tab.tsx`.
- Regenerate `docs/api/openapi.json` after stacking (router order: after `batch`).
- The system map and Live page do not show shadow tests yet; the model card does not mention them.
- Each API process has its own queue: with several processes the request budget may be overshot by
  the requests already queued elsewhere, and `dropped` of a process is written within about a second.

### Integration fixes after X-09  (2026-12-27, branch `duet/21-fixes`, worktree `work/21-fixes` on `duet/20-shadow`)
Open items found while stacking the 1.1 rows; one commit each.

**1. Alert channel event groups.** Settings → Alerts → "Only about" offered only the 1.0 groups, so
the 1.1 events (`data_checks.failed`, `shadow.*`, `ai.*`, `demo.started`) and older ones without a
group (`reference.changed`, `feature.changed`, `alert_channel.*`) could only be chosen through the API.
New `frontend/src/lib/event-types.ts` holds the runtime list `EVENT_TYPES` (the `EventType` union in
`types.ts` now derives from it) and `ALERT_EVENT_GROUPS` (16 prefixes, one per kind). Lineage has no
events, so it has no group. The MSW handler now refuses unknown `event_types` with the backend's
`422 invalid_alert_channel` and `details.fields.event_types`. `event-item.tsx` got icons for `ai.*`
(they fell back to the warning triangle).
**Tests:** `lib/event-types.test.ts` (list equals the backend's `services/events.py`, read with `?raw`;
every type in exactly one group; no empty or duplicate groups; filter check), `alerts.test.tsx` (every
group offered, saving the new groups), `handlers.test.ts` (accepts groups and types, refuses
`lineage.` and `shadow` without a dot).
**Guard for later:** a new backend event type fails `event-types.test.ts` until it is added to
`EVENT_TYPES` and, for a new prefix, to `ALERT_EVENT_GROUPS`.

**2. Helm chart: encryption key.** `DRIFTWISE_ENCRYPTION_KEY` and `DRIFTWISE_ENCRYPTION_OLD_KEYS` were
not wired into `deploy/helm/driftwise`, so a cluster always used the key derived from
`secrets.secretKey` (and changing that key made stored AI keys unreadable). New values
`secrets.encryptionKey` (schema: empty or ≥ 32 characters) and `secrets.encryptionOldKeys`; the chart's
Secret gets `encryption-key` / `encryption-old-keys` only when they are set, and every backend pod
(api, worker, demo seed) reads them through the new helper `driftwise.optionalSecretEnv`
(`secretKeyRef.optional: true`), so empty values or an `existingSecret` without those keys leave the
variables unset → derived key, as before. The schema now refuses `config` keys that are secrets
(`DRIFTWISE_SECRET_KEY`, `_ADMIN_PASSWORD`, `_DATABASE_URL`, `_ENCRYPTION_KEY`, `_ENCRYPTION_OLD_KEYS`),
because `config` becomes a ConfigMap. `ci/bundled-values.yaml` sets a dedicated key (so the upgrade
step that changes `secretKey` keeps stored secrets) and `scripts/test-helm.sh` checks that the api
and worker load it. Docs: `docs/kubernetes.md` ("Encryption key": set, existing Secret, rotation with
`kubectl exec deploy/driftwise-api -- driftwise rotate-secrets`), `docs/configuration.md` link,
`values.yaml` comments, CHANGELOG.
**Tests / ran:** `helm` v3.19.0 built from source with `go install helm.sh/helm/v3/cmd/helm@v3.19.0`
(get.helm.sh is not reachable from this workspace) and kubeconform v0.7.0 (CI's pinned release,
sha256 checked): for both `ci/*.yaml`, `helm lint --strict` OK and `helm template --kube-version
1.34.0 | kubeconform -strict` valid (21 and 14 resources). Rendered diff before/after: only the two
optional env entries per backend pod. By hand: a short `encryptionKey` and
`config.DRIFTWISE_ENCRYPTION_KEY` are refused by the schema; empty values put no `encryption-*` key in
the Secret; `encryptionOldKeys` renders comma-separated; changing the key changes
`checksum/secret` (pods restart). **Not run:** `scripts/test-helm.sh` (needs kind and the images).

**3. Notebooks image lock.** `docker/notebooks/requirements.lock` (compiled with
`uv pip compile docker/notebooks/requirements.in clients/python/pyproject.toml -c backend/requirements.lock
--universal --python-version 3.12 -o docker/notebooks/requirements.lock`, uv 0.14.0);
`docker/notebooks.Dockerfile` now copies it and uses it as the only constraint (it already carries the
backend pins). Shared libraries match the platform (mlflow 3.19.0, scikit-learn 1.10.0, pandas 3.1.2,
numpy 2.5.5, httpx 0.29.0); jupyterlab 4.7.0. Refresh documented in `backend/README.md` ("Dependency
lock files"), right after the two backend locks. CHANGELOG notes it under the JupyterLab entry.
**Tests:** `test_notebooks_profile.py::test_the_image_installs_from_its_own_lock` (header holds the
compile command; the five packages and httpx pinned once; every package pinned in both locks has the
platform's version; the Dockerfile copies the lock and no longer the backend lock).
**Ran:** the new test and the whole file (17 passed, 1 skipped: needs jupyter_server); a real install
of the image's set into a throwaway Python 3.12 venv (`uv pip install --constraint
docker/notebooks/requirements.lock -r docker/notebooks/requirements.in ./clients/python`), then
`jupyter lab --version` (4.7.0) and the Dockerfile's import check, OK. **Not run:** the Docker build
(coordinator builds the image).

### X-11 — Full user guide  (2026-12-27, branch `duet/21-guide`, worktree `work/21-guide-text` on `duet/20-shadow`)
**What:** Rewrote `docs/user-guide.md` for 1.1 (about 1,750 lines, from 1,405). New **Tour in 10
minutes** (demo sign-in → overview → system map → **Simulate drift** → Live → drift report → gate →
version, lineage, card, compare → activity, rollback; optional next steps for AI, Connect, shadow,
tuning). The old tutorial is now **The closed loop by hand**, with `<a id="your-first-closed-loop-in-10-minutes">`
so old links keep working. Sections regrouped by task (Get started · See what is happening · Build
models · Approve and serve · Connect your own tools · AI help · Run the workspace · Troubleshooting) with
a grouped contents list. Every feature section starts with a **Needs:** line (role, feature switch and
its default, worker). Added: a **Python client** subsection, **What is shared, and the limits** for the
AI parts (insights / assistant / MCP: what goes where, single predictions, the monthly limit, 4,000
characters per question, six lookup rounds, ~8,000 answer tokens, the newest 200 chats, the timeout,
the six-hour cache), **Troubleshooting** with tables per area (symptom, why, what to do, with the API
error codes), **Connect** in the navigation table and **Ask** in the top-bar description. Twelve 1.1
screenshots embedded with `<picture>` (dark/light by `prefers-color-scheme`) from
`docs/assets/screenshots/v11/{map,live,connect,ai-settings,assistant,insights,accuracy,lineage,tuning,demo-story,notebooks,shadow}-{dark,light}.png`;
1.0 screenshots stay where they were. Also: `docs/README.md` index (tour, by-hand tutorial, guide
description), `README.md` (two feature rows for 1.1, a "What's new in 1.1" section that says 1.1 is not
released yet, gate cell mentions shadow tests, roadmap no longer lists shadow deployments, tutorial
links → the tour), CHANGELOG `[Unreleased] → Changed`, STATUS row 14 → 🔨 `duet/21-guide`.
**Why:** 1.1 added a dozen parts, each documented by its own row; the guide needed one path through
them, the requirements of each part in one place, and help when something fails.
**Verified against code:** navigation (`frontend/src/components/layout/nav.ts`), feature registry and
defaults (`services/features.py`), AI providers and fields (`services/ai/connection.py`,
`pages/settings/ai.tsx`), assistant limits (`services/ai/assistant.py`), roles of the AI, insights,
shadow, card and data-check routes (`api/routers/*`), error codes and their HTTP status
(`errors.py`, services), notebook token printing (`scripts/dev.sh`), demo accounts (`setup-guide.md`, seed).
**Tests:** `python3 /tmp/fix-docs-tools/check_links.py .` and `python3 scripts/check-docs-links.py`:
716 links, the only broken targets are the 24 expected v11 screenshots (12 names × 2 themes) that the
screenshot row adds; `check_tables.py` on the changed Markdown files: 0 wrong rows. No Mermaid added.
No code changed, so no test suites were run.
**Next / caveats:**
- Merge the v11 screenshots before or with this branch; until then the CI link check fails on exactly
  those 24 files. If a screenshot shows something else than its section (for example `accuracy` not the
  Monitoring tab's card), move its `<picture>` block.
- The 1.0 screenshots come from mock data with the wine model; the intro says so.

### CI fix after draft PR 13 — security audit (2026-12-27, branch `duet/22-ci-fixes`)
**What:** GitHub's "Security audit" job failed on PR 13: bandit reported 8 low-severity findings in 1.1 code
(two `assert`s in the AI services, field names and a token URL read as passwords, seeded `random.Random`
for tuning and shadow sampling). The asserts became explicit checks; the rest are false positives, marked
`# nosec` with the reason on the line above, following the hardening triage.
**Why:** the local check list ran ruff's S rules but not bandit itself, so this only showed in CI.
**Tests / dry run:** bandit 1.9.4 on `backend/src` and `clients/python/src`: 8 issues before, 0 after.
Full check list re-run on this commit before pushing (see the commit).
