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

---

## 2 · R-07 / R-11 — change and reset passwords; session-only routes

**What**
- Settings → Profile → **Change password** card: current / new / confirm (react-hook-form + zod:
  ≥ 8 characters, differs from current, confirmation matches), a four-segment strength meter
  (`lib/password.ts` → `passwordStrength()`, guidance only), hidden `username` field so password
  managers pair it with the account. `useAuth().changePassword()` calls `POST /auth/password`
  (contract §1), stores the returned token and updates `qk.me`, so the session continues; a toast
  says other sessions were signed out. `400 invalid_password` is shown on the current-password
  field; other errors in an inline alert.
- Request client: a 401 for a token that has since been replaced no longer triggers the sign-out
  handler (an in-flight request with the pre-change token could otherwise log the user out).
- Settings → Users: per-row **Reset password** (admin) → dialog with a password field, a
  **Generate** button (`generatePassword()`, 16 random characters, shown in clear text) and a
  danger confirm → `PATCH /users/{id}` `{password}`. The admin's own row links to the profile
  form instead ("Change yours").
- Error map: `session_required` (R-11: API keys on `/api-keys`, `/users`, `/auth/password`),
  `invalid_password`, plus `dataset_in_use`, `invalid_dataset`, `invalid_params`,
  `invalid_reference`, `duplicate_columns` (server wording kept where it names the item).
- Mocks: `POST /auth/password` (400/422 like the contract, fresh token); per-user `tokenVersion`
  bumped by a password change or admin reset revokes older mock tokens with `token_revoked`;
  session-only routes answer API keys with `403 session_required`.

**Tests / dry run**
- New `lib/password.test.ts`; handler contract tests (change password, wrong current, too short,
  same as current, old token revoked, fresh token + new login work; admin reset revokes; API key
  gets `session_required` on the three route families but still reads `/models`); client test
  (401 for a replaced token is ignored); error-map test; settings page tests (full change-password
  flow incl. client validation, strength label, wrong current password, token swapped; admin reset
  with confirm + generator).
- e2e `settings.spec.ts`: change own password → sign out → old password refused → new password
  works; admin reset; an API key can't mint keys (403).
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 23 files,
  **212 passed** (statements 89.14 %, branches 80.15 %, functions 84.29 %, lines 90.78 %) ·
  `build` / `build:demo` OK · Playwright **82 passed, 0 failed** (50 skipped). (First run: 1
  failure in the new e2e test — it expected Overview after re-sign-in, but the login page returns
  to `next`; assertion fixed, spec re-run 5/5, full suite re-run green.)

**Docs** — `docs/frontend.md` (§4 passwords), `frontend/README.md` (e2e table).

---

## 3 · R-09 (UI) / R-37 / R-26 — guardrails, the gate's own verdict, honest mock events

**What**
- Types: `PromotionReason` adds `guardrail_failed`; `PromotionDecision.guardrails?:
  GuardrailCheck[]` (`{metric, candidate, champion, tolerance, passed}`, contract §7);
  `Policy.guardrail_metrics?: string[]`, `guardrail_tolerance?: number` (**assumed names** — see
  "Contract assumptions" below).
- `components/models/gate-decision.tsx` (new, shared): reason-code copy map, `GateDecisionCard`
  (headline, gate message, candidate vs champion — the champion labelled "re-scored on this
  candidate's hold-out" — change, outcome) and `GuardrailTable` (metric, candidate, champion,
  direction-aware change, allowed regression "≤ 0.050 higher" / "≤ 1.0 pp lower", Passed/Failed).
  Job detail uses it (replacing its private card).
- Version page (R-37): the gate verdict comes from the training job's `result.decision`
  (`useJobs({model, status: "succeeded", limit: 200})` — no comma-separated filters, which contract
  §9's enum validation might reject) with a link to the job; a separate **Promotion** card shows
  who promoted it and when, "after passing the gate" for automatic promotions, and "Reason
  given: …" for a manual reason. The API's `auto: ` prefix is stripped for display
  (`displayReason()`, also in the versions timeline and challenger banner).
- Policy tab: guardrail metrics (checkboxes, primary metric excluded) + "Allowed regression" slider,
  rendered only when the policy has `guardrail_metrics`; absent fields are never sent.
- Mocks: `decisionFor()` implements guardrails (default `log_loss` + `roc_auc_ovr`, tolerance
  0.05) for seeded and runtime training, with guardrail lines in the train log; iris v5 is now the
  R-09 scenario (accuracy beats v4 by +0.7 pp, log loss 0.413 vs ≈0.08 → `guardrail_failed`);
  rejected/auto-promoted versions get the gate's message as `reason` (auto ones prefixed `auto: `,
  like the API). R-26: removed the `drift.detected`/info "Feature drift below threshold" event
  (the backend emits nothing there) and the second "vN awaiting review" `model.trained` event (the
  single `model.trained` message now says it awaits review); static reasons that duplicated the
  gate were removed from the story.

**Tests / dry run**
- New `components/__tests__/gate-decision.test.tsx` (tolerance formatting, unknown reason code,
  card without/with guardrails); `db.test.ts` (iris v5 guardrail verdict + log line, `auto:` vs
  manual reasons, event semantics: every `drift.detected` is a warning, no "below threshold" /
  "awaiting review" titles, one `model.trained` per version); version page tests (gate card +
  "re-scored" label on v4, failed guardrail table on v5, manual reason kept apart on
  breast-cancer v2); policy guardrail edit + save, hidden when absent; job detail shows the
  guardrail table.
- e2e `models.spec.ts`: version detail asserts the gate card; new guardrail rejection test (version
  page → job link → same verdict and FAIL log line).
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 24 files,
  **222 passed** (statements 89.24 %, branches 80.60 %, functions 84.47 %, lines 90.86 %) ·
  `build` / `build:demo` OK · Playwright **83 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (Promotion gate decisions; mock event semantics),
`frontend/README.md` (story, e2e table).

---

## 4 · R-13 / R-15 / R-30 / R-31 — charts tell the truth about time and missing data

**What**
- R-13: `TrafficPoint.avg_latency_ms` / `p95_latency_ms` are `number | null` (contract §3). Latency
  lines use `connectNulls={false}` (gaps); new `LatencyTooltip` says "No traffic" for an empty
  hour; the requests tooltip shows "0 · no traffic"; overview p95 delta and sparkline skip nulls.
  Mocks return null latency for empty buckets (overview and per-model traffic) and only take p95
  from buckets that had requests.
- R-15: the Monitoring "Drift share by model · 14 days" chart and the model Monitoring tab's
  drift-share chart use epoch-ms x values with `type="number" scale="time"`; ticks from the new
  `dayTicks()` (local midnights, thinned to ≤ 7). The fleet chart's domain is the 14-day window.
- R-30: fleet table "Drifted features" shows `—` for a never-checked model (was `0 / 0`); a
  sparkline with one value draws only the latest-value dot (was empty).
- R-31: chart top margins ≥ 8 px (10 px on the class-mix bars) so the top tick isn't clipped.

**Tests / dry run**
- New `components/__tests__/charts.test.tsx` (latency tooltip with traffic / "No traffic" /
  inactive); `utils.test.ts` (`dayTicks`); handler test (empty buckets → null latency, busy ones
  never null); sparkline single-point test; monitoring em-dash test.
- e2e `monitoring.spec.ts`: the drift-share x-axis has ≥ 5 tick labels, all distinct (first run
  failed because Recharts 3 renders tick labels in a separate layer —
  `.recharts-xAxis-tick-labels`; locator fixed, spec 4/4, full suite re-run green).
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 25 files,
  **229 passed** (statements 89.36 %, branches 80.66 %, functions 84.65 %, lines 90.94 %) ·
  `build` / `build:demo` OK · Playwright **84 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (data-visualisation rules: time scales, missing ≠ zero, margins),
`frontend/README.md` (e2e table).

---

## 5 · R-20 / R-22 / R-24 (UI) / contract §4–6, §8 — datasets and references

**What**
- R-20: **Create model** now offers CSV uploads (`dataset:<id>`, grouped under "Your uploads")
  with a **Target column** picker (default `target`, else the last column, as the API does).
  If the response has `ignored_columns` (contract §5) a 12-second warning toast names them; the
  dataset page shows a note when `Dataset.ignored_columns` is present.
- R-22: the model header shows "reference <link to the current reference dataset>" (name from
  `useDatasets(model)`, origin dataset on hover) instead of the origin dataset; the dataset page
  decides "is the reference" from the model's `reference_dataset_id` (falls back to `kind`).
- R-24: admin **Delete** on the dataset page (capability `delete_datasets`, PermissionGate for
  others) → confirm dialog (warns when it's a reference) → `DELETE /datasets/{id}` → back to the
  list; `409 dataset_in_use` is a mapped toast.
- Contract §4: `max_upload_mb` was already honoured by the upload dialog (fix-web); the type note
  is updated and the mock now sends it. §6: `reference.changed` and `dataset.deleted` event types
  with icons.
- Mocks: `defFromUpload()` learns a dataset definition from an upload (numeric columns → features,
  per-class means/SDs; non-numeric → ignored; ≥ 2 classes), `createModel()` uses the upload as the
  model's reference; `POST /models` accepts `dataset:<id>` + `target` (404 unknown id,
  `422 invalid_dataset` unknown builtin) and returns `ignored_columns`; `DELETE /datasets/{id}`
  (admin, `409 dataset_in_use`, `dataset.deleted` event); reference switches emit
  `reference.changed` and no longer rewrite the dataset's `kind` (the API doesn't);
  `ModelDetail.reference_dataset_id` is returned.

**Tests / dry run**
- Handler contract tests: reference switch + event + id; model from an uploaded CSV
  (`ignored_columns: ["color"]`, 2 features, classes, reference id, dataset detail echoes the
  ignored columns, 404 / `invalid_dataset`); delete (409 for a reference, 403 for editors, 204 +
  404 after, `dataset.deleted` event); `max_upload_mb` in system info.
- Page tests: create from upload (target default, warning toast, features, header link); admin
  delete (navigates back), 409 explained, editor sees the gated button, ignored-columns note,
  "Drift reference for …" after switching; reference link on the model header.
- e2e `datasets.spec.ts`: upload → create model from it → "1 column ignored" + reference link;
  admin deletes an upload, deleting `iris-reference` fails with the mapped toast.
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 25 files,
  **237 passed** (statements 89.59 %, branches 80.94 %, functions 85.07 %, lines 91.13 %) ·
  `build` / `build:demo` OK · Playwright **86 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (Datasets and references), `frontend/README.md` (e2e table).

---

## 6 · R-27 / R-28 / R-29 — ways out of errors, viewer polish, a clean console

**What**
- R-27: `ErrorState` shows a primary "Back to …" link on detail pages, derived from the path by
  `backLinkFor()` (model → Back to models, version → Back to versions, compare → Back to model, job
  → All jobs, report → Back to monitoring, dataset → Back to datasets, run → Back to experiments);
  an explicit `back` prop overrides it (`null` inside model tabs; the invalid-tab state goes back to
  the model). Works outside a router too (isolated component tests).
- R-28: the playground footer says inline why Predict is disabled for viewers (also the button's
  `aria-describedby`) and when there's no champion; `useApiKeys(enabled)` — the API-keys page no
  longer fetches `/api-keys` for viewers (no 403 in the console).
- R-29: `hydrateFallbackElement` (the full-page loader) on both root routes removes React Router's
  "No HydrateFallback element provided" warning on every load; the playground's model `Select` is
  controlled from the first render (`""` until models load).
- New `e2e/console.spec.ts`: 29 routes (24 as admin, 5 as viewer) + a run detail + the sign-in page
  fail on any console error/warning or uncaught exception, with an explicit allow-list for tooling
  noise (`[vite]`, `[MSW]`, React DevTools hint). Verified it bites: with the HydrateFallback and
  the API-keys gating temporarily reverted, `/jobs` failed on the HydrateFallback warning and
  `/settings/api-keys` (viewer) on it plus the 403 "Failed to load resource" error; both restored.

**Tests / dry run**
- Unit: `backLinkFor` mapping; not-found job/model/version/tab pages show the right link (no retry
  for 404s); viewer Predict has the inline description; viewer API-keys page sends no
  `/api-keys` request (MSW `request:start` listener).
- e2e: console spec (31 tests); navigation "unknown model … with a way back" and "unknown job
  leads back to all jobs"; roles spec asserts the inline Predict note.
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 25 files,
  **241 passed** (statements 89.70 %, branches 81.17 %, functions 85.10 %, lines 91.22 %) ·
  `build` / `build:demo` OK · Playwright **118 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (error states, console guarantee), `frontend/README.md` (e2e table).

---

## 7 · R-32 — the production bundle carries no mock or dev artefacts

**What**
- `main.tsx` and `router.tsx` test `import.meta.env.VITE_API_MOCK` / `import.meta.env.DEV` inline
  (not the re-exported `IS_MOCK`/`IS_DEV` constants, which the bundler did not fold across
  modules), so production builds drop the dynamic imports: no `msw` chunk, no mock database, no
  `ui-gallery` chunk.
- `vite.config.ts`: a `driftwise:drop-mock-worker` plugin removes `mockServiceWorker.js` from
  non-mock output (it stays in `public/` for `msw init`); `sourcemap: mockMode` (demo builds keep
  maps, production has none); the `chunkSizeWarningLimit: 900` override is gone (largest chunk:
  lazily loaded `charts` vendor, 474 kB / 131 kB gzip < 500 kB); deprecated rolldown
  `advancedChunks` → `codeSplitting` (same groups), so the build log has no warnings.
- `scripts/check-dist.mjs`, run by `npm run build` and `npm run build:demo` (CI and the Docker image
  run these scripts): production fails on the worker, an MSW or gallery chunk, any `.map`, any JS
  mentioning `mockServiceWorker`, or a chunk > 500 kB; the demo build fails without the worker or
  MSW chunk.
- Result: production `dist/` 13 MB → **2.6 MB** (116 files, 94 JS chunks); demo unchanged (232
  files incl. 104 maps).

**Tests / dry run**
- `node scripts/check-dist.mjs` against the old-style demo `dist/` → fails with all five problems
  (worker, MSW chunk, gallery, 104 maps, worker reference) — the check bites; `npm run build` →
  "check-dist (production): OK"; `npm run build:demo` → "check-dist (demo): OK".
- Demo build served by `vite preview --mode demo` on :5692: `console.spec.ts` + `auth.spec.ts`
  in the Playwright image **39 passed** (the static demo still boots MSW and runs clean).
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 25 files,
  **241 passed** (statements 89.70 %, branches 81.19 %, functions 85.10 %, lines 91.22 %) ·
  Playwright **118 passed, 0 failed** (50 skipped).

**Docs** — `docs/frontend.md` (§6 production builds carry no mock code), `frontend/README.md`
(scripts table).

---

## 8 · Screenshots and demo tour regenerated; R-26 caption note

**What**
- Every page changed (the sidebar note alone is on all of them), so the whole docs set was
  re-captured in the Playwright image (`SCREENSHOTS=1`, `e2e/screenshots.spec.ts`, 43 shots: 20
  pages × 2 themes, 2 phone shots, hero) and optimised with `scripts/optimize-images.mjs --changed`
  (5.69 MB → 2.13 MB for the changed files). Reviewed: overview (derived autopilot "2 of 3 models",
  "3 models · every 6h"), version detail (gate card + guardrail table + Promotion card), model
  versions (v5 guardrail rejection), model detail (reference link, "drift checks every 6h"),
  monitoring (time axis), dataset detail (Delete), login ("Self-hosted").
- `docs/assets/demo.webp` re-recorded (`DEMO_TOUR=1` in the image, then
  `npm run demo:record -- --convert-only`): **2.02 MB** (≤ 3 MB); frames checked (sign-in tiles,
  overview badge, model monitoring time axis, drift report, playground, promote dialog).
- `docs/assets/README.md`: a "Captured in mock demo mode" note (R-26, docs side) explaining the
  three-model mock story vs `make demo`'s smaller real dataset, and asking captions to say "mock
  data"; demo size updated. `docs/assets` total 4.3 MB.

**Real-stack check (current backend, without the W4 changes)** — venv
`/home/claude/venvs/w4web` (uv, Python 3.12, `-e backend`), `driftwise dev --demo --port 8693`
in `/tmp/w4web-real`, `vite` real mode on :5693, Playwright image with `E2E_REAL_STACK=1`:
`real-stack.spec.ts` **2 passed**, plus a throw-away spec (not committed) that signed in and
visited 17 routes with a console listener: **0 console errors/warnings**. The UI tolerates the
missing W4 fields (no guardrails → card without table; policy without guardrail fields → no
guardrail settings; non-null latency); on real policies the badge reads "Autopilot on" and the
schedule "every 1h–2h". Servers stopped.

**Final verification (HEAD)**
- `npm run lint` 0 · `typecheck` clean · `format:check` clean · `test:coverage` 25 files,
  **241 passed** (statements 89.70 %, branches 81.17 %, functions 85.10 %, lines 91.22 %) ·
  `build` (check-dist production OK) / `build:demo` (check-dist demo OK).
- Playwright full suite (Docker, mock mode, :5691, `--retries=0`) twice in a row: **118 passed, 0
  failed, 50 skipped** both times (skipped = opt-in screenshot/tour/real-stack specs and
  desktop-only tests on the mobile project). e2e grew from 78 to 118 tests.
- All servers and containers started by this workstream were stopped.

---

## Contract assumptions the backend must match

| Item | Frontend assumes | Tolerates absence? |
|---|---|---|
| §1 `POST /auth/password` | body `{current_password, new_password}` → 200 `LoginResponse` with a fresh `access_token` + `user`; wrong current → **400 `invalid_password`**; 422 validation; old tokens → 401 `token_revoked` | n/a (form shows the mapped error) |
| §1 admin reset | `PATCH /users/{id}` `{password}` revokes that user's tokens | yes |
| §2 session-only | `403 {"error":{"code":"session_required"}}` | yes (falls back to 403 "Not allowed") |
| §3 traffic | `avg_latency_ms` / `p95_latency_ms` are `null` when `count` is 0 | yes (non-null numbers still draw) |
| §4 | `GET /system/info` → `max_upload_mb: number` | yes (50 MB default) |
| §5 | `POST /models` response `ignored_columns: string[]`; optionally `Dataset.ignored_columns` on list/detail; `POST /models` accepts `dataset: "dataset:<id>"` + `target` | yes |
| §6 | event type `reference.changed` (severity info) | yes (generic icon otherwise) |
| §7 | reason `guardrail_failed`; `PromotionDecision.guardrails: [{metric, candidate, champion, tolerance, passed}]` in the train/retrain **job result**; `tolerance` = largest allowed regression in the metric's own units (rise for losses, drop otherwise) | yes |
| §7 policy | **assumed names** `Policy.guardrail_metrics: string[]` and `guardrail_tolerance: number` (one tolerance for all guardrails), accepted by `PUT /models/{name}/policy` | yes: settings hidden and never sent when `guardrail_metrics` is absent |
| §8 | `DELETE /datasets/{id}` admin → 204; 409 `dataset_in_use`; event `dataset.deleted` | n/a |
| §9 | jobs list called with a single `status` (`succeeded`) and `model`; no comma lists | — |
| other | `ModelDetail.reference_dataset_id` (already in the API); automatic promotions keep the `auto: ` reason prefix (stripped for display) | yes |

## Spec deviations

- `Policy.guardrail_metrics?` / `guardrail_tolerance?` are assumed field names (see above); if the
  backend chooses others, only `lib/api/types.ts`, `policy-tab.tsx` and the mock need renaming.
- Mock `drift_check_interval_minutes` stays 360 for the story models (the mock's reports are 6 h
  apart); the UI derives the text from it rather than hard-coding it.

## Known gaps / next

- **Backend (w4-backend):** confirm the policy guardrail field names and the `tolerance` semantics,
  and that `guardrails` is present on job results; then re-run `E2E_REAL_STACK=1` against the new
  backend (and ideally the throw-away console route sweep) to verify contract §1–§8 end to end.
- **Docs (coordinator):** frontend numbers for `docs/testing.md` / README — unit **241 tests / 25
  files** (89.70 / 81.17 / 85.10 / 91.22 %), e2e **118**; production `dist/` 2.6 MB; README hero
  and screenshots now explicitly "mock data" (see `docs/assets/README.md`).
