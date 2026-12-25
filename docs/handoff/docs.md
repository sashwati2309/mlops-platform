# Handoff log — workstream `docs` (Phase 5 documentation)

Branch `wip/docs`. Owns `README.md`, `docs/setup-guide.md`, `docs/user-guide.md`,
`docs/use-cases.md`, `docs/architecture.md`, `docs/testing.md`, `docs/glossary.md`,
`docs/README.md`, `docs/showcase/` and `docs/assets/logo.svg`. Task IDs refer to
[`docs/ROADMAP.md`](../ROADMAP.md) Phase 5.

**Environment for every entry:** Python 3.12 venv at `/home/claude/venvs/docs`
(`uv pip install -e "backend[dev]"`), Node 22 / npm 10, PowerShell 7.7, Docker not used (the
platform workstream runs the stack). Dry runs of the no-Docker path used a throw-away directory
(`/tmp/docs-devrun`) and port 8791 so nothing touched the repository or other agents' ports.

**Naming.** The docs are written against the platform workstream's object-store rename
(RustFS default; compose services `objectstore` / `objectstore-init`; variables
`DRIFTWISE_OBJECT_STORE_*`, console at `http://localhost:9001/rustfs/console/`), which is not
merged into this branch yet. Screenshots, the hero image and the demo GIF are referenced at the
paths the e2e workstream produces (`docs/assets/screenshots/{page}-{theme}.png`,
`docs/assets/hero-dark.png`, `docs/assets/demo.gif`); they are missing in this worktree by design.

**Tools used for verification (not committed):**
- `/tmp/docs-tools/check_links.py` — every relative link, image and `#anchor` in every Markdown
  file, with GitHub's heading-slug rules and explicit `<a id>` anchors.
- `/tmp/docs-tools/check-mermaid.mjs` — parses every ```` ```mermaid ```` block with
  `mermaid@11` (`mermaid.parse`) under jsdom; verified to reject malformed flowchart and sequence
  blocks. The mermaid-cli headless browser cannot run here, so this is a syntax check, not a render.

---
### P5-05 — Setup guide (`docs/setup-guide.md`)  (2026-12-20)
**What:** Per-OS prerequisites with versions and the built-in `doctor` check; Docker setup for
Windows (Docker Desktop + WSL 2, `.wslconfig` memory, line endings via `.gitattributes`,
execution policy, PowerShell 5.1/7, no `make`), macOS (Apple Silicon, AirPlay Receiver on port
5000, memory) and Linux (Engine + Compose v2.24+, docker group); first run with demo data (what
starts, in which order, what the seed creates); no-Docker mode via scripts and by hand (incl.
seeding demo data next to `make dev`, `driftwise dev` options, console proxy, mock mode, where
state lives); verifying with the smoke scripts; service URLs and default credentials and how to
change them; stop/reset/upgrade; a troubleshooting section grouped by ports, Docker/WSL, start-up
/MLflow/storage, browser, and legacy checkouts (links `deployment.md#legacy-troubleshooting`);
a command cheat sheet.
**Why:** ROADMAP P5-05 and the owner's request for "a proper guide to set up and use it".
**Tests / dry run:**
- `make help`, `make -n demo` (→ `./scripts/dev.sh demo`), `scripts/dev.sh help`,
  `pwsh -NoProfile -File scripts/dev.ps1 help` → output matches the documented commands.
- `driftwise --help` and `--help` of `dev`, `seed`, `simulate`, `drift`, `train`, `promote`,
  `create-user`, `worker`, `api` → options documented as printed (`dev` binds `127.0.0.1` by default).
- No-Docker path end to end in `/tmp/docs-devrun`: `driftwise dev --port 8791` (background) →
  banner as documented, `/healthz` 200 → `driftwise seed --demo` in the same directory while the
  server runs → finished in 17.7 s (20.5 s wall) → login (admin and viewer) → `GET /models`:
  iris-classifier `drifting` (champion v3, 3 versions), breast-cancer-screening `warning`
  (champion v2, 3 versions) → predict with a bearer token and with a fresh API key → feedback →
  `POST /models/iris-classifier/drift/check` → job succeeded with `dataset_drift=true` and queued
  drift retrain job 37 (succeeded) → viewer promote → `403 forbidden` → `/system/health` healthy
  (worker up), `/readyz` ready → server stopped cleanly.
- `scripts/smoke.sh --base-url http://127.0.0.1:8791` → 6/6 passed;
  `pwsh -File scripts/smoke.ps1 -BaseUrl http://127.0.0.1:8791` → 6/6 passed (documents that the
  smoke test also works against the no-Docker API).
- Console against the dev API: `DRIFTWISE_API_URL=http://127.0.0.1:8793 npx vite --port 5199` →
  `/api/v1/system/info` proxied (200 JSON), deep link `/models/iris-classifier` 200; mock mode
  (`vite --mode mock`) serves the app and `/mockServiceWorker.js` (200).
- Link and anchor check → 0 broken (screenshot assets expected missing).
**Docs updated:** `docs/setup-guide.md`, this file.
**Next / caveats:**
- The Docker path itself was documented from the Makefile, `scripts/dev.*`, compose and the
  infra/platform handoffs, not run here (the platform workstream runs the stack).
- `scripts/dev.sh dev` starts an empty workspace; the guide documents seeding with
  `backend/.venv/bin/driftwise seed --demo` from the repository root.
- Double-check after the platform merge: object-store variable names, the RustFS console URL and
  credentials, and the `objectstore-init` re-run command.

### P5-06 — User guide (`docs/user-guide.md`)  (2026-12-20)
**What:** "Your first closed loop in 10 minutes" tutorial on the demo data (overview → drift
report → playground prediction + feedback → simulate drifted traffic → drift check → retrain job
and gate decision → versions/compare → activity/rollback, plus the CLI equivalent and the
cooldown caveat), concepts, roles, navigation and ⌘K, and every screen: overview, models and
create-model, model detail tabs, training (algorithms and hyperparameter sliders, feedback, the
70 % production cap), version detail, compare, the promotion gate with its five decision codes,
manual promote and rollback, serving (playground, curl and Python with API keys), feedback,
monitoring and drift statistics in plain words, drift reports, policies (every setting with its
default, safeguards, threshold advice), jobs and logs, experiments and runs, datasets (upload,
profile, set reference), activity, settings, keyboard shortcuts. Screenshots use theme-aware
`<picture>` elements (dark/light follow the reader's GitHub theme).
**Why:** ROADMAP P5-06.
**Tests / dry run:**
- UI labels, defaults and ranges taken from the code (`frontend/src/pages/**`,
  `components/jobs/launch-job-dialog.tsx`, `pages/models/tabs/policy-tab.tsx`, `db/models.py`,
  `services/policies.py`, `services/monitoring.py`, `services/seed.py`).
- Tutorial CLI loop executed in the dev-mode directory: `driftwise simulate iris-classifier --n 400
  --drift 0.8 --features petal_length,petal_width` → `driftwise drift iris-classifier
  --window-hours 1` → `dataset_drift=true`, `retrain_job_id=null` (cooldown — a drift retrain had
  succeeded in the window) → `driftwise worker --once --no-scheduler` → 0 jobs →
  `driftwise train iris-classifier` → `beats_champion` 0.9375 vs 0.925 on the same hold-out, 228
  production rows, promoted. The guide now explains the cooldown and the `train` fallback.
- API examples (predict with API key, feedback) run against the dev server (see P5-05).
- Link and anchor check → 0 broken.
**Docs updated:** `docs/user-guide.md`.
**Next / caveats:** Screenshots come from the console's mock data (three models incl. a wine
classifier); the guide says so. `backend/README.md`'s "typical loop" can hit the same cooldown
(owned by the api workstream — worth a one-line note there).

### P5-07 — Use cases (`docs/use-cases.md`)  (2026-12-20)
**What:** Personas (solo ML engineer, small data team, platform team evaluating MLOps,
educators/students), the shared loop, six scenarios — credit risk after a policy change,
manufacturing QC with sensor drift, churn with seasonal drift, screening support after a
data-collection change (explicitly non-clinical), fraud with adversarial drift, demand-level
classification — each with problem, step-by-step handling, starting policy configuration and
pitfalls; a settings decision table; "when not to use Driftwise"; a comparison table against
MLflow alone, Evidently alone and cloud suites.
**Why:** ROADMAP P5-07 and the owner's request for a use-case document.
**Tests / dry run:** Every configuration value checked against the policy validation ranges
(`api/schemas/models.py`, UI zod schema: interval 5–10080 min, window ≤ 720 h in the UI),
promotion metrics against `PROMOTION_METRICS`, metric names against `metrics.py`. Scope stated
honestly (numeric tabular classification, built-in console creation, uploads via the API, no
native alerting, no policy floor setting). Link and anchor check → 0 broken.
**Docs updated:** `docs/use-cases.md`.
**Next / caveats:** Comparison-table entries for third-party products are deliberately coarse
(✅/⚠️/—) and should be reviewed if positioning matters commercially (Phase 7).

### P5-08 — Architecture (`docs/architecture.md`)  (2026-12-20)
**What:** System context, component diagram and table, backend layering, predict request flow
(sequence diagram incl. cache/alias resolution), the closed loop (sequence diagram), job
lifecycle (state diagram), data model ERD matching `db/models.py` (incl. `worker_heartbeats`,
`jobs.worker_id/cancel_requested`, FK vs logical relations, indexes), registry aliases and tags,
security model, deployment topology, observability, design decisions linking ADRs 0001–0006
plus documented trade-offs, extensibility points.
**Why:** ROADMAP P5-08.
**Tests / dry run:**
- `node /tmp/docs-tools/check-mermaid.mjs README.md docs/*.md docs/design/SPEC.md` → all
  blocks parse with mermaid 11 (architecture.md: 9 diagrams).
- Security claims checked in code: API keys matched by SHA-256 digest (`services/users.py`),
  `typ=access` JWT (`services/security.py`), production guard (`config.py`), orphan recovery after
  2 min (`worker/runner.py`), atomic claim (`services/jobs.py`). A first draft claimed
  constant-time key comparison; corrected to "matched by digest".
- Link and anchor check → 0 broken.
**Docs updated:** `docs/architecture.md`.
**Next / caveats:** ADR 0005 is titled "Postgres and MinIO"; the architecture page notes that the
bundled S3 server is now RustFS. The coordinator may want an ADR amendment from the platform
workstream.

### P5-11 — Testing guide (`docs/testing.md`)  (2026-12-20)
**What:** Test pyramid, current numbers, how to run backend tests (subsets, coverage, lint,
Postgres mode with `DRIFTWISE_TEST_POSTGRES_URL` and a throw-away container), notable tests,
frontend tests, Playwright (mock mode, against a running stack via `E2E_BASE_URL`, in the
Playwright Docker image, screenshot spec), platform checks and smoke tests, the CI pipeline
(diagram + failure table), conventions, and the "dry run and test before every commit" rule.
**Why:** ROADMAP P5-11.
**Tests / dry run:**
- `pytest -q --cov=driftwise` (backend/) → **411 passed, 2 skipped** in 255 s; total coverage
  **97 %** (branch on). Collected: 201 core unit + 52 api unit + 160 integration.
- `npm ci && npm run test:coverage` (frontend/) → **144 passed** (16 files); statements 88.0 %,
  branches 78.14 %, functions 83.27 %, lines 89.73 %. A first run made while the backend suite
  was saturating the CPUs had **1 failure** (`models.test.tsx` "create model" navigation
  `waitFor` timeout); the immediate re-run on an idle machine passed 144/144 — a load-sensitive
  timing test, reported to the coordinator.
- Thresholds read from `vite.config.ts` (70/70/65/60) and CONTRIBUTING (backend ≥ 85 %). No
  `fail_under` is configured for the backend; the guide does not claim one.
- `pytest -m integration` selects only two marked modules, so the guide uses
  `pytest tests/integration` for the integration subset.
- Playwright config read (`playwright.config.ts`: chromium 1440×900 + Pixel 7, `dev:mock`
  web server, `E2E_BASE_URL`); browsers cannot be downloaded here, so e2e was not executed.
- Mermaid and link checks → pass / 0 broken.
**Docs updated:** `docs/testing.md`.
**Next / caveats:** The Playwright Docker command uses `mcr.microsoft.com/playwright:v1.66.1-noble`
to match `@playwright/test` 1.66.1; if the e2e workstream adds its own script for this, link it.
Update the e2e row once the e2e workstream's suite lands.

### Docs index and glossary (`docs/README.md`, `docs/glossary.md`)  (2026-12-20)
**What:** A Diátaxis-organised index linking every document (tutorials, how-to, reference,
explanation, history/planning, showcase, images) and a glossary of 43 terms with stable
`<a id>` anchors (champion, challenger, previous, PSI, KS, JS, drift share, dataset drift,
reference data, feedback, cooldown, promotion gate, …).
**Why:** ROADMAP Phase 5 (docs discoverability).
**Tests / dry run:** Link and anchor check → 0 broken; every file in `docs/` is reachable from the
index (checked by listing `docs/**/*.md` against the index links).
**Docs updated:** `docs/README.md`, `docs/glossary.md`.
**Next / caveats:** `docs/commercial/` (Phase 7) is not linked yet because it does not exist.

### P5-12 — Showcase kit (`docs/showcase/`)  (2026-12-20)
**What:** `project-summary.md` (pitch, problem, solution, architecture highlights, measured
results), `resume-bullets.md` (one-liners, ten quantified bullets, short variants, mapping to job
types), `linkedin-post.md` (three drafts — story, technical deep-dive, short launch — clearly
marked DRAFT for the owner only, with suggested media from `docs/assets/`),
`interview-talking-points.md` (two-minute walkthrough, decisions and trade-offs, next steps,
likely questions with answers, numbers to remember). First person for the owner.
**Why:** ROADMAP P5-12. Drafts only — nothing is posted.
**Tests / dry run:** Every number traced to a measurement: test counts/coverage (P5-11 entry),
41 paths / 49 operations (`docs/api/openapi.json`), ≈ 56 % → ≈ 96 % (core closed-loop test, per
`docs/ml-core.md` §11), demo dip ≈ 0.95 → 0.65 (api handoff), latency (api handoff), seed size and
time (P5-05 dry run), ~11k Python / ~20k TypeScript lines (`wc -l`), 30 UI primitives. A first
draft said the core is "100 % unit-tested"; the full-suite report shows `core/registry.py` at
97 %, so the claim was removed. The resume and interview files tell the owner to keep only what
they can defend and to be candid about AI-assisted development if asked.
**Docs updated:** `docs/showcase/*`.
**Next / caveats:** Refresh the numbers if test counts change before publishing.

### P5-04 — README rewrite (`README.md`, `docs/assets/logo.svg`)  (2026-12-20)
**What:** Centered hero (logo copied from `frontend/public/favicon.svg`, name, tagline), badges
(CI workflow for `sashwati2309/mlops-platform` `ci.yml`, Python 3.11 | 3.12, TypeScript,
FastAPI, React 19, MLflow 3, Docker, ruff), quick links, demo GIF, "Why Driftwise" (three
bullets), feature grid, architecture Mermaid diagram, quickstart (Docker on macOS/Linux and
Windows, credentials, no-Docker mode, mock-only console), hero image and a light/dark screenshot
gallery plus mobile shots, tech stack, accurate project tree, testing summary with real numbers
(→ `docs/testing.md`), a documentation matrix, roadmap highlights, contributing / security /
changelog / license note ("to be decided by the owner — see `docs/commercial/` (coming)"; no
LICENSE file added), acknowledgements.
**Why:** ROADMAP P5-04; README links CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG,
`docs/configuration.md` and `docs/deployment.md` as the P4-07 acceptance criterion asked.
**Tests / dry run:**
- Quickstart commands verified: `make -n demo`, `pwsh … dev.ps1 help`; the no-Docker block run
  end to end — `driftwise dev --demo --port 8792` in an empty directory → healthy after 22 s
  (seed included), `scripts/smoke.sh --base-url http://127.0.0.1:8792` → 6/6 passed; the console
  half (`npm ci`, `npm run dev`) per the frontend README and P3 dry runs. Project tree checked
  against `find backend frontend docker scripts`.
- `node /tmp/docs-tools/check-mermaid.mjs README.md` → parses.
- `python3 /tmp/docs-tools/check_links.py .` → 0 broken links/anchors across all Markdown files;
  the only missing targets are the e2e workstream's screenshots, `hero-dark.png` and `demo.gif`.
**Docs updated:** `README.md`, `docs/assets/logo.svg`.
**Next / caveats:** The CI badge shows "no status" until the workflow has run on the default
branch. Verify the gallery after the e2e assets are merged (file names must match exactly).

## Spec deviations
None in behaviour. Documentation follows the platform workstream's RustFS / `objectstore`
naming instead of SPEC §3's MinIO naming (SPEC is the coordinator's to update).

## Summary for the coordinator
- Commits: one per deliverable (see `git log wip/docs`).
- Measured: backend 411 passed / 2 skipped, 97 % coverage; frontend 144 passed, lines 89.73 %.
- Things that did not match the code or other docs (all handled in my docs, owners may want to act):
  1. `make dev` / `scripts/dev.sh dev` never seeds demo data; documented the extra `seed --demo` step.
  2. `backend/README.md`'s terminal loop can return `retrain_job_id: null` because of the
     auto-retrain cooldown; documented in the user guide.
  3. `pytest -m integration` selects only 2 of the 16 integration modules (marker not applied
     everywhere).
  4. `frontend/src/pages/__tests__/models.test.tsx` "create model" failed once under heavy CPU load
     (timing), passed on re-run.
  5. ADR 0005's title still says MinIO.
- After the platform merge, double-check: `docs/setup-guide.md` §9 (RustFS console URL and
  credentials, `DRIFTWISE_OBJECT_STORE_*` names), §6 start-up order, troubleshooting rows for
  `objectstore-init`; `README.md` architecture/tech stack; `docs/architecture.md` components and
  topology; links to `docs/configuration.md` (file-level only, so section renames are safe).
