# Handoff log — workstream `fix-web` (wave 3 frontend fixes)

Branch `wip/fix-web` (the fully integrated product). Owns `frontend/`, `docs/assets/`,
`docs/frontend.md` and this file. Follow-up fixes from `docs/RESUME.md` §4 step 2 (on
`wip/resume`), `docs/handoff/e2e.md` "Known gaps" and the new backend error codes in
`docs/handoff/hardening.md`.

## Environment notes

- Playwright runs inside `mcr.microsoft.com/playwright:v1.66.1-noble` with `--network host`
  against `vite --mode mock` on the host, port **5491** (`PW_BASE_URL` makes the config skip its
  own web server), `--retries=0`.
- The 4-CPU machine is shared with three other agents: background load average was 9–16
  during this work, which is what made timing-sensitive tests visible.

---

## 1 · Flaky unit test under CPU load

**What** — `src/test/setup.ts` sets Testing Library's `asyncUtilTimeout` to 8 s (default 1 s);
`vite.config.ts` raises Vitest's `testTimeout` from 15 s to 30 s. The models test now waits for
the new model's page heading instead of only the URL. The per-call `{ timeout: 8000 }` overrides in
six test files and `findHeading()` are gone (the global default covers them).

**Why (root cause)** — every page is a lazy route module. The first test in a file that navigates
to a page makes Vite transform that module (and V8 instrument it under coverage). Unloaded this
takes ~0.5–2 s; under CPU contention it took 3–11 s, so a `waitFor` with the 1 s default after a
navigation failed ("creates a model and queues its first training job" asserted on
`router.state.location` with the default). With heavier contention the a11y sweep, which renders
and audits a dozen pages in one test, also crossed the old 15 s test timeout.

**Tests / dry run**
- Reproduced first: `npm run test:coverage` with 6 busy loops on top of the other agents' load →
  `× creates a model and queues its first training job` (1 of 2 runs).
- Proof: `/home/claude/fixweb-scripts/stress-tests.sh 5` — 4 busy loops (`while :; do :; done`)
  for the whole time, load average 9.0–13.6 before each run, `npm run test:coverage` 5× →
  **150/150 passed in every run, 0 failures**.
- Before the commit: `npm run lint` 0 problems · `typecheck` clean · `format:check` clean ·
  `test:coverage` 16 files, **150 passed** (statements 88.25 %, branches 78.50 %, functions
  83.53 %, lines 89.96 %) · `build` / `build:demo` OK · Playwright (Docker, :5491) **74 passed,
  0 failed** (48 skipped: opt-in screenshot/tour/real-stack specs and desktop-only tests on the
  mobile project).

**Docs** — none needed (test infrastructure only).
