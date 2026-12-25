# Handoff log — workstream `w4-web` (wave 4 frontend)

Branch `wip/w4-web` (the fully integrated product incl. wave-3 fixes). Owns `frontend/`,
`docs/assets/`, `frontend/README.md`, `docs/frontend.md` and this file. Fixes the frontend
findings of `docs/handoff/review.md` and implements the frontend side (UI + MSW mocks) of the
coordinator-approved API additions in `W4_CONTRACT.md`, which `w4-backend` implements in parallel.

## Environment notes

- Playwright runs in `mcr.microsoft.com/playwright:v1.66.1-noble` (`--network host`) against
  `vite --mode mock` on the host, port **5691**, `PW_BASE_URL` set, `--retries=0`
  (`/home/claude/w4web-scripts/e2e.sh`, adapted from the fix-web helper).
- Baseline before any change: `npm run test:coverage` 21 files, **185 passed** (statements
  88.85 %, branches 79.65 %, functions 83.94 %, lines 90.55 %); Playwright 78 passed.

---

## 1 · R-01 / R-08 / R-39 / R-30 (chips) — true copy in the real UI, theme follows the OS

**What**
- Login footer: "Self-hosted · open source" → "Self-hosted" (there is no licence yet; R-01 UI part).
  No other "open source" wording exists in the UI.
- Sidebar environment card: the "resets on reload" note is gated on `IS_MOCK` ("Simulated in your
  browser, resets on reload."); a real `demo_mode` stack says "Sample models and traffic, seeded
  at start-up." (R-08a).
- Drift-check schedule derived from policies (R-08b): new `formatInterval()` / `checkSchedule()`
  in `lib/domain.ts` and a `usePolicies(names)` hook (`useQueries` + `combine`). Overview loop strip
  "3 models · every 6h" (or a range "every 1h–6h", or "paused"); Monitoring KPI footnote
  "Scheduled checks every 6h"; model header "drift checks every 6h" / "scheduled drift checks
  paused" from the model's own policy.
- Autopilot badge derived from policies (R-08c): `autopilotStatus()` → **on** (every model
  `enabled && auto_retrain && auto_promote`, green pulse), **partial** ("Autopilot · 2 of 3
  models", info) or **off** (neutral); the detail sentence is the badge's `title` and sr-only text.
  The mock story is honestly "partial" (breast-cancer needs human review, wine doesn't retrain).
- Overview "Drift alerts" chips only for models that have been checked (R-30, part).
- Theme preference defaults to **System** in `ThemeProvider` and the pre-paint script in
  `index.html` (R-39).

**Tests / dry run**
- New `lib/domain.test.ts` (interval formatting, schedule summary, autopilot states); overview tests
  (partial autopilot + schedule, all-disabled → "Autopilot off" + "paused", unchecked model gets no
  chip); shell test asserts the real-mode sidebar note and no "resets on reload"; theme default
  test; monitoring + model header schedule assertions; shell theme test updated for the new default.
- e2e `navigation.spec.ts`: theme follows `prefers-color-scheme` until picked; mock sidebar note +
  derived autopilot/schedule copy.
- `npm run lint` 0 problems · `typecheck` clean · `format:check` clean · `test:coverage` 22 files,
  **203 passed** (statements 88.97 %, branches 79.83 %, functions 84.13 %, lines 90.64 %) ·
  `build` / `build:demo` OK · Playwright (Docker, :5691) **80 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (theme default; mock-only copy and derived status copy).
