# RESUME HERE — Driftwise build status (handover 2026-12-25)

Read this before touching git. It replaces the 2026-12-20 notes (still on `wip/resume`).
Plan: `docs/ROADMAP.md` · contract: `docs/design/SPEC.md` (§11 = wave-4 additions) ·
per-task logs: `docs/HANDOFF.md` and `docs/handoff/*.md` · open review items: `docs/handoff/review.md#resolution-2026-12-25`.

## 1. Rules for whoever resumes (owner's instructions)
- **Never push to `master`.** Push only to new branches. Use the `duet/*` names below; a separate
  Claude Code session may use `release/*`, so never reuse those.
- **Before every push, run end-to-end tests on exactly what you push**: backend ruff/mypy/pytest,
  frontend lint/typecheck/unit/build, Playwright e2e, and `make demo && make smoke`. If something
  can't run or fails, say so in the PR and the report; never push silently.
- Per task: Conventional Commit with a `Tests:` section, a handoff entry, docs updated.
- Don't merge PRs (the owner merges). Don't publish or post anything. Sale material is the last phase.

## 2. Branches (all pushed; nothing exists only in a container)

| Branch | Tip | What | PR |
|---|---|---|---|
| `master` | `5f7af44` | Original project, untouched | — |
| `polish/01-foundation` | `4935e7a` | Research, SPEC, ROADMAP, ADRs | **#1** draft → master |
| `polish/02-backend` | `faa5c46` | ML core, API, worker, CLI | **#2** draft → #1 |
| `polish/03-frontend` | `5cdfffd` | Web console + mock mode | **#3** draft → #2 |
| `duet/04-platform` | `7b01f4d` | Docker, compose (RustFS), scripts, CI + wave-2 platform fixes, worker-after-API fix, smoke selector fix | **#4** draft → `polish/03-frontend` |
| `duet/05-docs-demo` | `0c64ea3` | Hardening, e2e suite, docs, screenshots/demo, wave-3 fixes, review, wave-4 review fixes | **#5** draft → `duet/04-platform` |
| `duet/resume` | this commit | `duet/05-docs-demo` + this file. Not for merging | — |
| `polish/04-platform` | `21fb386` | Superseded by `duet/04-platform`; no PR. Don't use | — |
| `wip/*` (core, api, web, infra, platform, e2e, docs, hardening, fix-platform, fix-web, fix-docs, review, w4-backend, w4-web, w4-docs, resume) | — | Raw workstream branches. **All already integrated** (cherry-picked) into the branches above. Don't re-integrate. Safe to delete once PRs merge | — |

PRs #1–#5 are drafts; this session subscribed to their activity. CI exists from #4 onward and had
**not reported yet** at handover: check `gh api repos/sashwati2309/mlops-platform/commits/<sha>/check-runs`
for `7b01f4d` and `0c64ea3` first.

## 3. Verification done on the pushed commits

`duet/05-docs-demo` @ `0c64ea3` (tree identical to the verified tree):
- Backend: ruff, ruff format, mypy (80 files) clean; **629 passed, 2 skipped**, 97% coverage (lock file used).
- Frontend: lint/typecheck/format clean; **241 passed** (lines 91.2%, branches 81.2%); prod + demo builds pass `check-dist`.
- Playwright (official image `mcr.microsoft.com/playwright:v1.66.1-noble`, mock mode, no retries): **118 passed**, 50 skipped (on-request specs).
- Real backend: `real-stack.spec` 2/2 against `driftwise dev --demo`, and 2/2 through the Docker web container on :3000.
- Docker: clean `make demo` healthy in 54 s, seed exit 0, simulator running; `make smoke` **6/6**; `/readyz` and `/metrics` 404 on :3000; 0 500s/tracebacks in api/worker logs.

`duet/04-platform` @ `7b01f4d`:
- Backend 413 passed / 2 skipped; frontend 144 passed; builds OK; clean `make demo` + `make smoke` 6/6.
- Playwright 5 passed, 6 skipped, **1 failed** (phone-size playground: curl snippet widens the page; fixed in #5). Stated in PR #4.

Note: `e2e/console.spec.ts` is a mock-mode spec (logs in with mock tokens); running it against a real
backend fails with 401s by design. The real-backend specs are `real-stack.spec.ts` (`E2E_REAL_STACK=1`).

How the sandbox ran things (no host browsers, no quay.io): Playwright inside the official Docker image with
`--network host` and `PW_BASE_URL`; image builds pass the proxy CA via a compose overlay outside the repo
(`build.secrets: [extra_ca]` → `/root/.ccr/ca-bundle.crt`), e.g.
`COMPOSE_PROJECT_NAME=verify COMPOSE_FILE=docker-compose.yml:/tmp/build-ca.yml make demo`.

## 4. Done
Phases 0–6 and waves 3–4 are ✅ (see ROADMAP). Review: **36 of 39 findings fixed**; open ones below.
The Claude Code session from 2026-12-25 morning (W1–W7) pushed nothing; its items were redone here:
W1 integration, W2 platform fixes, W3 frontend fixes, W4 markers/ADR, W5 docs/SECURITY, W7 review.
Its W6 commercial draft was lost (never pushed) and is the next task.

## 5. Next steps, in order
1. **CI on PRs #4 and #5**: read the check runs; fix any red job at its root cause on the same branch
   (re-run the full end-to-end checks before each push). Expect the e2e job on #4 to show the one known
   phone-playground failure; it is fixed in #5.
2. **Small leftovers** (each a tested commit on `duet/05-docs-demo` or a new `duet/*` branch):
   - `scripts/dev.sh setup` / `dev.ps1 setup` don't use `backend/requirements-dev.lock` as constraints.
   - ROADMAP row W4-20 (re-verify, push, open PRs) can be flipped to ✅.
   - Optional: R-24 model archive/delete (datasets delete is done).
3. **Final review** of the whole stack as a recruiter would (README → `make demo` → console tour).
4. **Phase 7 commercial (last)**: branch `duet/06-commercial` from `duet/05-docs-demo` →
   `docs/commercial/`: licensing options memo (MIT / Apache-2.0 / BSL / dual — decision stays with the
   owner), pitch one-pager, pricing & packaging ideas, due-diligence checklist with a generated
   third-party licence inventory (backend lock file + frontend `package-lock.json`), rename/trademark guide
   ("Driftwise" is a placeholder; one-setting rebrand). Files only, no LICENSE chosen. Draft PR #6 → #5.
5. Report to the owner: PR links, merge order #1 → #6, owner-only decisions.

## 6. Open items and owner decisions
- **R-01 licence**: no `LICENSE` file. All "open source" wording was removed; the owner must choose.
- **R-02 commit authorship**: almost every commit is authored by `Claude <noreply@anthropic.com>` with the
  owner's work as the brief. The owner should decide how to present this; the review advises transparency.
- **R-24 (partial)**: models can't be archived or deleted.
- Known limitations (documented in SECURITY.md / handoffs): promotion lock is per process (status is
  derived from the alias, so the result stays correct); JWT kept in localStorage (CSP + revocation
  mitigate); MLflow and the object store have no auth (operator's network boundary); API docs pages load
  pinned assets from jsDelivr with SRI (hashes computed from the npm packages; not checked against the CDN
  from here); CI ignores Pillow CVE-2026-137940 (no fix released; Pillow only via matplotlib) — drop the
  ignore when Pillow ships a fix.
- README screenshots come from the mock demo (three models); `make demo` seeds two models. Documented.
- After the first release tag (owner): make GHCR packages public; enable private vulnerability reporting.
