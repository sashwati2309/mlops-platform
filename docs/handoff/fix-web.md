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

---

## 3 · Friendly handling of the backend's error codes

**What**
- `src/lib/api/errors.ts` (new): the central map — error `code` → `{ title, message }`
  (`describeError()`, `errorMessage()`), with an HTTP-status fallback for unknown codes. Covers the
  hardening codes `rate_limited`, `payload_too_large`, `token_revoked`, `unsupported_file_type`,
  `too_many_rows`, `untrusted_model`, plus `file_too_large`, `token_expired`, `invalid_token`,
  `registry_unavailable`, `network_error`, `internal_error`, `account_disabled` and the domain
  codes (server wording kept where it carries detail). `errorMessage` moved here from `client.ts`.
- `ApiError.retryAfter` from `Retry-After` (seconds or HTTP date; falls back to
  `details.retry_after`) — `parseRetryAfter()` in `client.ts`. The 401 handler now receives the
  error.
- `src/lib/notify.ts` (new) `toastError(err, { title })`: mapped title + message, silent on 401,
  and **one toast per error object** — a failed mutation used to toast twice (global
  `MutationCache.onError` + the caller's `catch`, same text); all 12 call sites now use it with
  an action title ("Upload failed", "Prediction failed", …).
- Login: `429 rate_limited` pauses the form with a live `Retry-After` countdown in the alert and on
  the disabled button (`src/lib/use-countdown.ts`), then re-enables itself.
  `token_revoked` → `/login?expired=revoked` → "Your password was changed, so you were signed out
  everywhere…"; other 401s keep `expired=1`.
- `ErrorState` titles come from the map.
- Mock layer: `src/mocks/errors.ts` (new) — API-worded responses for every code
  (`mockErrorResponse(code)` for `server.use`), `localStorage["driftwise.mock.fail"]` forces a code
  per `"<METHOD> <path suffix>"`, tokens ending `.revoked`/`.expired` get the 401 codes. The login
  handler throttles like the API (5 failures / 300 s → 429 + Retry-After, success resets) and the
  upload handler applies the API's extension/size/row limits (`UPLOAD_LIMITS` in
  `lib/constants.ts`).

**Why** — RESUME.md §4 step 2 and `docs/handoff/hardening.md`: the API gained these codes, but the
console showed raw developer messages ("Request body is larger than 51 MB") and had no lockout or
password-change flow.

**Tests / dry run**
- New: `lib/api/errors.test.ts` (7), `lib/notify.test.tsx` (3), `lib/use-countdown.test.ts` (3),
  client tests (revoked 401 reaches the handler, Retry-After parsing), handler contract tests
  (throttling, 401 codes, upload limits, forced failures, canned envelopes), login page tests
  (lockout after 5 failures, countdown re-enables the form, friendly 500, revoked notice),
  playground toast for `untrusted_model`. e2e `auth.spec.ts`: lockout countdown ticks, revoked
  notice.
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 19 files,
  **176 passed** (statements 88.62 %, branches 79.30 %, functions 83.83 %, lines 90.28 %) ·
  `build` / `build:demo` OK · Playwright (Docker, :5491) **76 passed, 0 failed** (48 skipped).

**Docs** — `docs/frontend.md` (Error messages section, auth flow, mock hooks),
`frontend/README.md` (e2e table, mock error hooks).

---

## 2 · Dataset upload: accepted types and limits checked before sending

**What** — The upload dialog's file input is `accept=".csv,.txt"` (the API's extension allow-list;
files without an extension stay accepted, as by the API). `checkUploadFile()`
(`src/pages/datasets/csv.ts`) refuses other extensions and files over the size limit before
anything is read or sent; after the header preview the row count is checked against
`MAX_ROWS` (1,000,000). The drop zone shows the limits (".csv or .txt · up to 50 MB and 1,000,000
rows"). Limits live in `UPLOAD_LIMITS` (`lib/constants.ts`, shared with the mock handler). The size
limit comes from `/system/info.max_upload_mb` when present, else 50 MB (the API's
`DRIFTWISE_MAX_UPLOAD_MB` default) — `SystemInfo.max_upload_mb?` is optional and **not sent by the
API yet**; exposing it there would make the client check follow a changed server setting.
Server-side refusals still show the mapped message (`Upload failed` + e.g. "…Split it into smaller
files or upload a sample.").

**Why** — RESUME.md §4 step 2: the input accepted only `.csv`/`text/csv` (so `.txt`, which the API
accepts, couldn't be picked) and the client size check was a hard-coded 50 with no row check.

**Tests / dry run** — new `csv.test.ts` (2), dataset page tests: accept attribute and limit text,
`.xlsx` refused, 60 MB refused, 1,000,001 rows refused, `.txt` accepted (name defaults to "ok"),
`max_upload_mb` from system info, API `too_many_rows` toast. `npm run lint` 0 · `typecheck` clean ·
`format:check` clean · `test:coverage` 20 files, **181 passed** (statements 88.76 %, branches
79.56 %, functions 83.84 %, lines 90.43 %) · `build` / `build:demo` OK · Playwright (Docker,
:5491) **76 passed, 0 failed** (48 skipped).

**Spec deviations** — `SystemInfo.max_upload_mb?` (optional, read only if the API sends it).

---

## 4 · Mobile: model tabs scroll inside their bar; compare table columns

**What**
- `components/ui/tabs.tsx`: underline `TabsList` is now a scrolling bar — hidden scrollbar,
  `overscroll-x-contain`, a CSS mask that fades whichever edge hides more tabs
  (`data-overflow-start` / `data-overflow-end`), and the active tab is scrolled into view when it
  changes or when the bar's layout changes (ResizeObserver on the bar and each tab,
  MutationObserver for `data-state`) — never in response to the user's own scrolling. Pill tabs
  are unchanged.
- `pages/models/compare.tsx`: the metrics table uses a fixed layout with a `<colgroup>` — label
  column `w-40 lg:w-56`, version columns equal — and a minimum width (10 rem + 10.5 rem per
  version), so labels no longer wrap to two lines ("F1 / (macro)") and the deltas no longer drop
  under the values at 390 px; the table scrolls inside its card instead. Parameter names don't
  wrap either.

**Why** — `docs/handoff/e2e.md` known gaps / RESUME.md §4 step 2: at 390 px the tab bar cut labels
off with no affordance and a deep link to `/policy` showed no selected tab; the compare table's
first column was squeezed.

**Tests / dry run**
- New `components/__tests__/tabs.test.tsx` (4): fades follow the scroll position, no fade when
  everything fits, active tab scrolled into view, pill variant untouched.
- e2e `navigation.spec.ts`: the no-sideways-scroll check now runs at **412 and 390 px** over 14
  routes (every model tab, version detail, compare, playground, jobs, monitoring, datasets,
  settings); new "model tabs scroll inside their bar with faded edges" (deep link to Policy is in
  view with a start fade; scrolling back flips the fade; a clicked tab stays visible).
- Visual check (390 and 1440 px captures of model detail, policy tab and compare, reviewed).
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 21 files,
  **185 passed** (statements 88.85 %, branches 79.65 %, functions 83.94 %, lines 90.55 %) ·
  `build` / `build:demo` OK · Playwright (Docker, :5491) **78 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (Tabs), `frontend/README.md` (e2e table).

---

## 5 · Screenshots regenerated; targeted optimisation

**What**
- Regenerated `docs/assets/screenshots/settings-system-{dark,light}.png` (the card now says
  "Object storage console" after `platform`'s rename) and `compare-{dark,light}.png` (fixed
  column layout from step 4). Sizes after optimisation: 43–46 KB each.
- Checked every other screenshot against the current UI: captured the whole docs set (42 shots)
  into a scratch directory and compared each with the committed PNG pixel by pixel
  (`/home/claude/fixweb-scripts/diff-shots.mjs`). Only those four differed materially; the rest
  were ≤ 0.1 % of pixels apart (quantisation, a running job's elapsed time / prediction latency;
  `jobs-light.png` 3.5 % = "just now" vs "45 seconds ago" for the running job, not stale). Opened
  and reviewed settings-system, compare and drift-report. The hero is the overview page
  (0 % changed), so it was left as is.
- `scripts/optimize-images.mjs --changed` re-encodes only PNGs git reports as modified/new under
  `docs/assets`; `npm run screenshots` (and `--optimize-only`) use it, `--all` re-optimises
  everything. Before, `npm run screenshots -- -g settings-system` re-encoded all 43 images.

**Tests / dry run** — capture in the Docker image (`-g "settings-system|compare"`, 4 passed),
`npm run screenshots -- --optimize-only` → only the 4 files (0.46 MB → 0.17 MB);
`node scripts/optimize-images.mjs --changed` on a clean tree → "no changed PNGs". `npm run lint` 0
· `typecheck` clean · `format:check` clean · `test:coverage` 21 files, **185 passed** (88.85 /
79.65 / 83.94 / 90.55 %) · `build` / `build:demo` OK · Playwright **78 passed, 0 failed**
(50 skipped). `docs/assets` total 4.6 MB.

**Docs** — `docs/assets/README.md` (regenerate section).

---

## 6 · Real-stack check and sign-in polish

**Real backend** — venv `/home/claude/venvs/fixweb` (uv, Python 3.12, `-e "backend[dev]"`);
`driftwise dev --demo --port 8493` in `/tmp/fixweb-real`, `vite` (real mode,
`DRIFTWISE_API_URL=http://127.0.0.1:8493`) on :5492, Playwright from the Docker image with
`E2E_REAL_STACK=1`: `real-stack.spec.ts` **2 passed** (sign in → model → drift report → predict;
every route renders without crash or error state). A throw-away probe against the same stack
(not committed) confirmed the login lockout end to end: five wrong passwords → the real
`429 rate_limited` with `Retry-After: 299` → "try again in 4:59" and a disabled "Try again in 4:59"
button. `curl` confirmed the real envelopes match the mock's wording (`rate_limited`,
`unsupported_file_type` "Only CSV files can be uploaded (got '.xlsx')"). Servers stopped.

**Sign-in polish** — the demo panel's admin tile read "Everything + us…" (truncated at the
sign-in column's width, also in the committed login screenshots); the hint is now "Full access".
Regenerated `login-{dark,light}.png` (88 / 87 KB) and reviewed them. The ~1 s of the sign-in page
in `demo.webp` still shows the old hint; re-recording the 2.3 MB tour for that was not worth the
binary churn.

**Tests** — login test asserts the tile hint. `npm run lint` 0 · `typecheck` clean ·
`format:check` clean · `test:coverage` 21 files, **185 passed** (statements 88.85 %, branches
79.62 %, functions 83.94 %, lines 90.55 %) · `build` / `build:demo` OK · Playwright **78 passed,
0 failed** (50 skipped).

---

## 7 · Playground: no placeholder inputs before the reference profile loads

**What** — The playground form now shows its skeleton until both the model's dataset list and the
reference profile have loaded (`datasets.isPending || (reference && dataset.isPending)`). Before,
while the dataset *list* was loading the form rendered with placeholder ranges (every input 1),
then swapped to a skeleton, then to the real form.

**Why** — Found by the final double e2e run: `playground.spec.ts` "code snippets reflect the
current inputs" failed once (1 of 128) under full-suite load — the snippet showed
`"sepal_length":1` then the medians, i.e. the test's `fill("6.1")` had gone into the placeholder
input just before it was swapped out. A fast user could lose an edit the same way. It did not
reproduce in isolation (25 repeats before the fix, 75 after with `--repeat-each=25`, all green);
the fix removes the window rather than retrying.

**Tests** — `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 21
files, **185 passed** (statements 88.85 %, branches 79.65 %, functions 83.94 %, lines 90.55 %) ·
`build` / `build:demo` OK · Playwright `playground.spec.ts --repeat-each=25` 75/75 · full suite
**78 passed, 0 failed** (50 skipped).

---

## Final verification (HEAD)

- Playwright full suite twice in a row (Docker, mock mode, :5491, `--retries=0`): **78 passed,
  0 failed, 50 skipped** both times. (Skipped = opt-in screenshot/tour/real-stack specs and
  desktop-only tests on the mobile project.) e2e went from 74 to 78 tests: lockout countdown,
  revoked session, 390 px no-sideways-scroll (split per width), scrolling tab bar.
- Unit suite under CPU stress at HEAD (`stress-tests.sh 3`, 4 busy loops, load 4.7–9.2):
  185/185 in all 3 runs.
- Real stack (`E2E_REAL_STACK=1`, `driftwise dev --demo`): 2 passed (see §6).
- All servers and containers started by this workstream were stopped.

## Spec deviations

- `SystemInfo.max_upload_mb?: number` (optional; the API doesn't send it yet). If `/system/info`
  gains it, the upload dialog follows a changed `DRIFTWISE_MAX_UPLOAD_MB` automatically.

## Known gaps / next

- **Backend (fix-platform):** expose `max_upload_mb` in `GET /system/info` so the client size check
  follows the server setting (today the UI assumes the 50 MB default; the server still enforces its
  own limit and the UI explains a refusal). The mock uses `schema_error` for missing columns where
  the API says `schema_mismatch`; both are mapped.
- **Docs (fix-docs):** `docs/testing.md` suite numbers are now frontend unit **185 tests / 21
  files** (statements 88.85 %, branches 79.65 %, functions 83.94 %, lines 90.55 %) and e2e **78**.
- `docs/assets/demo.webp` shows the old "Everything + us…" admin hint on the sign-in page for about
  a second; re-record with `npm run demo:record` if it matters.
