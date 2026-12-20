# RESUME HERE — Driftwise build status (paused 2026-12-20 ~17:30 UTC)

Work was paused at the owner's request to save usage. This file lets a fresh session continue
**without redoing anything**. Read it fully before touching git. Plan: `docs/ROADMAP.md`;
contract: `docs/design/SPEC.md`; per-task logs: `docs/HANDOFF.md` + `docs/handoff/*.md` on each branch.

## 1. Ground rules for whoever resumes
- **Never push to `master`.** Everything goes on `polish/*` or `wip/*` branches (owner's explicit rule).
- Dry-run and test everything before every commit; record results in the commit `Tests:` section
  and in a handoff entry. Conventional Commits; trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Don't merge PRs; the owner merges. Don't publish/post anything (LinkedIn drafts are files only).
- Never use a bare `git stash pop` (stash list is shared across worktrees).
- Commercial/sale material is the LAST phase (Phase 7, PR 6).

## 2. Branches on GitHub (all pushed; nothing uncommitted was left anywhere)

| Branch | Tip | State |
|---|---|---|
| `master` | `5f7af44` | Untouched original project |
| `polish/01-foundation` | `4935e7a` | Research, SPEC, ROADMAP, ADRs. **Draft PR #1** (base master) |
| `polish/02-backend` | `faa5c46` | ML core + API + worker + CLI, legacy `src/` removed. **Draft PR #2** (base #1) |
| `polish/03-frontend` | `5cdfffd` | Web console + mock mode. **Draft PR #3** (base #2) |
| `polish/04-platform` | `21fb386` | Docker, compose, scripts, CI (wave 1 infra). Pushed, **no PR yet** |
| `wip/platform` | `f428440` | Wave 2 on top of `polish/04-platform`: RustFS object store, legacy leftovers removed, real full-stack fixes, CI alignment (7 commits) |
| `wip/e2e` | `5322157` | Wave 2 on top of `polish/04-platform`: UI polish, Playwright e2e (74 tests), screenshots + demo.webp (5 commits) |
| `wip/docs` | `9daf642` | Wave 2 on top of `polish/04-platform`: README, setup guide, user guide, use cases, architecture, testing, glossary, showcase kit (8 commits) |
| `wip/hardening` | `28ce64d` | Wave 2 on top of `polish/04-platform`: security + performance + cross-platform fixes (10 commits) |
| `wip/resume` | this commit | Only this file + HANDOFF link. Not for merging into the product |
| `wip/core`, `wip/api`, `wip/web`, `wip/infra` | — | Wave 1 raw branches, **already integrated** into `polish/02..04` (cherry-picked linearly; `backend/mlflow.db` stray file dropped). Do not re-integrate. Safe to delete later |

PRs #1–#3 are subscribed for CI/review events. CI (`.github/workflows/ci.yml`) only exists from
`polish/04-platform` onward, so PRs #1–#3 show no checks yet.

## 3. Done (with test evidence)

| Roadmap | Where | Evidence |
|---|---|---|
| Phase 0 (P0-01..07) | `polish/01-foundation` | docs only, 0 broken links |
| Phase 1 core (P1-01..09) | `polish/02-backend` | 220 core tests, 99% core coverage; closed-loop core test |
| Phase 2 API (P2-01..18) | `polish/02-backend` | re-run on integrated branch: ruff/mypy clean, **411 passed, 2 skipped**, 97% coverage; Postgres subset 190 passed |
| Phase 3 web (P3-01..19) | `polish/03-frontend` | re-run on integrated branch: lint/typecheck clean, **144 passed**, 89.7% lines, build OK |
| Phase 4 platform (P4-01..08) | `polish/04-platform` + `wip/platform` | all images build; real `make demo` stack healthy in 63 s; `make smoke` + `smoke.ps1` 6/6; restart keeps data; actionlint 0 findings |
| P5-01 e2e | `wip/e2e` | 74 Playwright tests (incl. axe on 16 pages × 2 themes), 3 runs, 0 flakes; unit 150 passed |
| P5-03 screenshots/demo | `wip/e2e` | 42 PNGs in `docs/assets/screenshots/`, `hero-dark.png`, `demo.webp` (~4.5 MB total) |
| P5-04..P5-12 docs | `wip/docs` | 379 links/anchors checked, 15 Mermaid blocks parse; no-Docker path run end to end |
| P6-01..03 hardening | `wip/hardening` | **524 passed, 2 skipped**, 97%; Postgres 325 passed; pip-audit/npm audit/bandit clean |

Key decisions made along the way (already documented): product name **Driftwise**; MLflow
**aliases** (`champion`/`challenger`/`previous`); native drift engine (KS/PSI/JS); DB-backed job
queue; **RustFS** replaces MinIO as default S3 store (MinIO CE stopped publishing images Oct 2025;
ADR 0005 updated); promotion gate re-scores the champion on the candidate's hold-out set.

## 4. Exact next steps, in order

1. **Integrate wave 2 onto `polish/04-platform`** (in a worktree/clone of the repo):
   - `git checkout polish/04-platform && git cherry-pick $(git log --reverse --format=%h polish/04-platform..origin/wip/platform)`
     → this is PR 4 content.
   - Create `polish/05-docs-demo` from it and cherry-pick, in this order: `wip/hardening`
     (10 commits), then `wip/e2e` (5), then `wip/docs` (8).
   - Expected conflicts (all known):
     - `docs/api/openapi.json`: hardening vs platform rename → resolve by re-running
       `driftwise export-openapi docs/api/openapi.json` from `backend/` (a test fails if stale).
     - `backend/src/driftwise/config.py`, `api/schemas/system.py`, `services/system.py`: keep BOTH
       platform's `object_store_console_url` rename and hardening's new settings
       (`MAX_REQUEST_MB`, `LOGIN_MAX_ATTEMPTS`, `LOGIN_WINDOW_SECONDS`, `MODEL_REFRESH_WAIT_SECONDS`).
     - `backend/src/driftwise/services/seed.py` (platform fix) — check it still applies with hardening.
     - `frontend/src/lib/api/types.ts`, `frontend/src/mocks/handlers.ts`: platform renamed one
       field; e2e edited other blocks → keep both.
     - `CHANGELOG.md`, `backend/README.md`, `docs/configuration.md`, `README.md`: merge text by hand.
2. **Follow-up fixes found by wave 2** (each its own commit on `polish/05-docs-demo`):
   - nginx: stop proxying `/metrics` and `/readyz` on the public web port (`docker/nginx/templates/*`, location regex `^/(api/|healthz$|readyz$|metrics$)`) and set uvicorn `FORWARDED_ALLOW_IPS` behind nginx so login rate limiting sees real IPs; keep `client_max_body_size` ≥ `MAX_UPLOAD_MB`+1.
   - Flaky unit test `frontend/src/pages/__tests__/models.test.tsx` ("creates a model and queues its first training job"): raise `waitFor` timeout or `configure({ asyncUtilTimeout: 5000 })` in `src/test/setup.ts`.
   - Regenerate `settings-system-{dark,light}.png` after the rename: `npm run screenshots -- -g settings-system` (Playwright Docker image `mcr.microsoft.com/playwright:v1.66.1-noble`, see `docs/assets/README.md`).
   - README/docs say `demo.gif` in places; the asset is **`docs/assets/demo.webp`** → fix references.
   - `pytest -m integration` selects only 2 of 16 integration modules → add the marker to all `tests/integration` modules (or `pytestmark` in its conftest).
   - ADR 0005 title still says "Postgres and MinIO" → retitle "Postgres for state, S3-compatible object storage, SQLite for dev".
   - `make dev` doesn't seed demo data → either add `make dev-demo` or document (docs already say to run `seed --demo`).
   - Upload input `accept=".csv,.txt"` to match backend extension check; handle new error codes (`rate_limited`, `payload_too_large`, `token_revoked`, `unsupported_file_type`, `too_many_rows`, `untrusted_model`) with friendly toasts.
   - SECURITY.md: apply the wording proposed in `docs/handoff/hardening.md`.
   - Optional: add `bandit` + `pip-audit` to CI; mobile model-detail tabs scroll sideways at 390 px.
3. **Re-verify on the integrated `polish/05-docs-demo`:** backend `ruff`, `mypy`, `pytest` (expect ~526+ tests), frontend lint/typecheck/`test:coverage`/build, Playwright e2e in the Docker image, `make demo && make smoke`, doc link check. Record numbers.
4. **Consolidate logs:** append entries for wave 2 (platform, e2e, docs, hardening) to `docs/HANDOFF.md`; tick roadmap statuses in `docs/ROADMAP.md`.
5. **Push** `polish/04-platform` (with wave-2 platform commits) and `polish/05-docs-demo`; open
   **draft PR #4** (base `polish/03-frontend`) and **draft PR #5** (base `polish/04-platform`) with
   Before/After/How/Tests descriptions; subscribe to their PR activity; fix CI failures.
6. **Phase 7 (last):** branch `polish/06-commercial` from PR 5 → `docs/commercial/` (licensing
   options memo, pitch one-pager, pricing/packaging ideas, due-diligence checklist with generated
   third-party license inventory, rename/trademark guide). Files only; no LICENSE chosen for the owner. Draft PR #6.
7. Report to the owner: PR links, merge order 1→6, owner-only steps (below).

## 5. Open decisions for the owner
- **License** (none in repo today). Options memo comes in Phase 7.
- **Product name** "Driftwise" is a placeholder brand; one-setting rebrand (`DRIFTWISE_APP_NAME`, frontend `APP_NAME`). Trademark check before any sale.
- Whether to host a static demo (`npm run build:demo`) e.g. on GitHub Pages/Vercel — not done; needs the owner's go-ahead.

## 6. Owner-only steps (later)
- Review and merge PRs in order #1 → #6.
- After first release tag: make GHCR packages public; enable private vulnerability reporting.
- Post the LinkedIn drafts in `docs/showcase/` yourself if you want to.

## 7. Known issues / environment notes
- Sandbox can't reach quay.io or Playwright's browser CDN; use the Playwright Docker image for browser work.
- Branch coverage makes the backend suite ~3.5–4 min on 4 CPUs; CI enforces the 85% floor.
- MLflow/RustFS have no auth by design (operator responsibility); model loading no longer trusts artifact contents (skops allow-list owned by Driftwise).
- Swagger UI loads assets from a public CDN.
