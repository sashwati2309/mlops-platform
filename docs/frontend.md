# Frontend architecture — Driftwise console

The console is a static single-page app (`frontend/`) that talks to the control-plane API over
`/api/v1` (SPEC §7). It has no server of its own: in production nginx serves `dist/` and proxies
`/api`; in development Vite does the same. A complete MSW mock layer lets the console run with no
backend at all (mock mode, demo build, tests, Playwright).

For scripts, setup and conventions see [`frontend/README.md`](../frontend/README.md).

## 1. Layers

```mermaid
flowchart TB
  subgraph Browser
    Pages["pages/* (lazy route modules)"]
    Feature["components/{models,jobs,…} feature components"]
    UI["components/ui — design system primitives"]
    Hooks["lib/api/hooks.ts — TanStack Query hooks"]
    Endpoints["lib/api/endpoints.ts — one function per endpoint"]
    Client["lib/api/client.ts — fetch, auth header, ApiError, 401 handler"]
    MSW["mocks/ — MSW worker + in-memory MockDb (mock mode only)"]
  end
  API[(Driftwise API /api/v1)]
  Pages --> Feature --> UI
  Pages --> Hooks --> Endpoints --> Client
  Client -- "real mode" --> API
  Client -. "mock mode: intercepted" .-> MSW
```

| Layer | Responsibility | Rules |
|---|---|---|
| `lib/api/types.ts` | TypeScript mirror of SPEC §7 (snake_case) | Change it in the same commit as the SPEC |
| `lib/api/client.ts` | `request()`: base URL, bearer token, JSON/multipart bodies, error envelope → `ApiError`, 401 → logout | No React here |
| `lib/api/endpoints.ts` | `api.listModels()`, `api.promote()`, … | One function per endpoint, typed request/response |
| `lib/api/hooks.ts` | `useModels()`, `usePromote()`, … + query keys (`qk`) | Pages only use hooks; mutations invalidate what they change |
| `lib/auth.tsx` | `AuthProvider`: token in `localStorage`, `/auth/me`, `login`, `logout`, `can(capability)` | 401 anywhere → clear session → `/login?next=…&expired=1` |
| `lib/event-types.ts` | Runtime list of event types (mirror of the backend's `EVENT_TYPES`) and the alert channel groups | A new backend event type goes here too; `event-types.test.ts` compares the list with `services/events.py` and checks that each type has exactly one group |
| `lib/permissions.ts` | Role → capability matrix (viewer / editor / admin) | UI hides nothing silently: see `PermissionGate` |
| `components/ui` | Design-system primitives (Radix + Tailwind) | No data fetching, no app knowledge |
| `components/layout` | Shell: sidebar, top bar, breadcrumbs, ⌘K palette, theme, health dot | |
| `components/charts` | Recharts wrappers + SVG sparkline / heatmap / confusion matrix | Use tokens (`var(--chart-n)`), never hex |
| `pages/` | One module per route, lazy-loaded by the router | Loading, empty and error states are mandatory |
| `mocks/` | MSW handlers + `MockDb` | Every SPEC endpoint has a handler; mutations change state |

## 2. Routing

`src/router.tsx` builds a React Router v7 data router. Every page is a lazy route module
(`lazy: page(() => import(...))`), so the initial bundle only contains the shell. Routes follow SPEC §9:

| Path | Page |
|---|---|
| `/login` | Login (public) |
| `/` | Overview |
| `/map`, `/live` | System map, Live page (both take `?model=`) |
| `/models`, `/models/:name`, `/models/:name/:tab` | Models list, model detail (tabs `overview · versions · monitoring · predictions · policy`) |
| `/models/:name/versions/:version`, `/models/:name/compare?versions=3,4` | Version detail, version compare |
| `/models/:name/versions/:version/card` | Model card: print layout and Markdown download (feature `model_cards`) |
| `/models/:name/batch` | Batch predictions: upload, progress, download (feature `batch_scoring`) |
| `/map?layer=lineage` | System map with the lineage layer of the chosen model (feature `lineage`) |
| `/experiments`, `/runs/:runId` | Experiments & runs |
| `/jobs`, `/jobs/:id` | Jobs list, job detail (live logs) |
| `/monitoring`, `/monitoring/reports/:id` | Fleet monitoring, drift report |
| `/playground` | Prediction playground |
| `/connect` | Address, key and ready-to-copy code for calling the API (`connect`) |
| `/datasets`, `/datasets/:id` | Datasets |
| `/activity` | Event timeline |
| `/settings/{profile,appearance,api-keys,users,system}` | Settings |
| `/__ui` | Component gallery (dev and mock builds only) |
| `*` | 404 |

Breadcrumbs come from each route's `handle.crumb(params)`; the top bar reads them with `useMatches()`.
Each route subtree has an `errorElement` so a crashing page shows a recoverable error instead of a
blank screen (and a stale-chunk error after a deploy suggests a reload).

## 3. Data fetching

* **Query keys** live in `qk` (`hooks.ts`). Invalidate by prefix: `["models", name]` refreshes
  everything about one model.
* **Stale times** are tuned per resource: system info 10 min, models 30 s, version details 5 min.
* **Polling**: `useJobs` polls every 2 s while any job is queued/running (30 s otherwise); `useJob`
  polls every 1.5 s until the job finishes; system health every 30 s; overview every 60 s;
  `useLive` every 2 s until it is paused (ADR 0007). Nothing polls in a hidden tab.
* **Errors**: 4xx are not retried; network/5xx retry twice. A global `MutationCache.onError` toasts
  mutations without their own handler; see [Error messages](#error-messages) for the wording.
* **Placeholder data**: paginated tables keep the previous page visible (`keepPreviousData`) and dim
  it while the next page loads.

### Error messages

The API answers every failure with `{ error: { code, message, details } }`. `lib/api/errors.ts`
maps each known `code` to a short **title** and a friendly **message** (`describeError()`,
`errorMessage()`); unknown codes fall back to the HTTP status. Where the server's wording carries
the useful detail (a schema mismatch lists the columns, a 403 names the required role) it is kept;
developer-facing messages are replaced, for example:

| Code | Shown as |
|---|---|
| `rate_limited` (429) | "Too many attempts" — "Try again in 4 min 59 s" (from `Retry-After`); the login page counts down |
| `payload_too_large` (413), `file_too_large` | "Too large to send" / "File too large", with the server's MB limit |
| `unsupported_file_type`, `too_many_rows`, `invalid_csv`, `empty_file` | Upload problems, with what to do (export as CSV, split the file) |
| `token_revoked`, `token_expired`, `invalid_token` | No toast; the sign-in page explains (password changed / session expired) |
| `untrusted_model` (500) | "Model failed integrity checks" — the artifact was refused; ask an admin to check the API log |
| `registry_unavailable`, `network_error`, `internal_error` | What is down and where to look |

Use `toastError(err, { title })` (`lib/notify.ts`) for toasts: it uses the map, stays quiet on 401
and gives each error object one toast, so the global handler and a caller's own `catch` don't stack
two. Form and inline errors use `errorMessage(err)`; `ErrorState` shows the title and message.


Error states lead somewhere: `ErrorState` adds a primary "Back to …" link on detail pages,
derived from the path (`backLinkFor()`: model → all models, version → versions, job → all jobs,
report → monitoring, dataset → datasets, run → experiments); tabs pass `back={null}`. Viewers
never trigger requests they can't make (the API-keys list isn't fetched for them), and the
playground says inline why Predict is disabled. The root routes have a `hydrateFallbackElement`,
and selects start controlled; `e2e/console.spec.ts` fails on any console error or warning on
every route (admin and viewer), with an explicit allow-list for tooling noise.

## 4. Auth and roles

1. `POST /auth/login` → token stored in `localStorage` (`driftwise.token`) → `GET /auth/me` cached
   under `qk.me`.
2. `RequireAuth` guards the shell; unauthenticated users go to `/login?next=<path>`. `next` is
   validated to be an app-relative path (no open redirects).
3. Any 401 calls the handler registered by `AuthProvider` with the `ApiError`, which records why the
   session ended and clears it. `RequireAuth` then routes to `/login?next=<path>&expired=1` inside
   the SPA (no full page reload) — or `expired=revoked` when the API said `token_revoked` (the
   password was changed) — and the login page shows the matching notice.
4. `429 rate_limited` on sign-in (after `LOGIN_MAX_ATTEMPTS` failures) pauses the form: the login
   page counts down `Retry-After` (`ApiError.retryAfter`) on the disabled submit button and in the
   alert, then re-enables itself.
5. Passwords: Settings → Profile → **Change password** (`useAuth().changePassword()` →
   `POST /auth/password` with the current and new password). The API answers with a fresh token
   and revokes every older one, so the console stores the new token straight away and stays
   signed in; a wrong current password (`400 invalid_password`) is shown on its field. The request
   client ignores a 401 whose token has since been replaced, so a request still in flight with
   the old token can't sign the user out. Admins reset other users' passwords from Settings →
   Users (`PATCH /users/{id}` with `password`, confirm dialog with a generator); that revokes the
   user's sessions. Strength hints come from `lib/password.ts` (guidance only — the API enforces
   ≥ 8 characters). `/api-keys`, `/users` and `/auth/password` only accept a signed-in session:
   an API key gets `403 session_required`, which the error map explains.
6. Role-aware UI: `useAuth().can("promote")`, or wrap a control in
   `<PermissionGate capability="promote">`. Denied controls stay visible and focusable, are marked
   `aria-disabled`, swallow activation and explain the missing role in a tooltip.

## 5. Design system

### Tokens

All colours are CSS custom properties defined twice in `src/styles/globals.css` — `:root` (light) and
`.dark` (dark, the hero theme) — and exposed to Tailwind through `@theme inline`, so `bg-card`,
`text-muted-foreground`, `border-border-strong`, `bg-brand-soft` etc. work in both themes. The
theme preference defaults to **System** (follows `prefers-color-scheme`); Light and Dark are
explicit choices stored in `localStorage["driftwise.theme"]` and applied before first paint by the
inline script in `index.html`.

| Group | Tokens |
|---|---|
| Surfaces | `background`, `card`, `popover`, `muted`, `subtle`, `accent`, `sidebar` |
| Text | `foreground`, `muted-foreground`, `brand` (accent text) |
| Lines | `border`, `border-strong`, `input`, `ring` |
| Brand | `primary` (violet fill, AA with white text), `primary-hover`, `brand-soft` |
| Semantic | `success`, `warning`, `danger`, `info` + `*-soft` backgrounds |
| Charts | `chart-1…6` — a CVD-validated categorical order with separate light/dark steps; `seq-low`/`seq-high` for sequential heatmaps; `chart-grid`, `chart-axis` |
| Shape | `radius-sm/md/lg/xl`, `shadow-xs/sm/md/lg` (shadow colour is themed) |
| Density | `--row-height` (comfortable 2.75 rem, compact 2.25 rem via `data-density="compact"`) |

Typography: Inter Variable (UI, with `cv11`/`ss01` features) and JetBrains Mono Variable (ids, code,
logs), self-hosted. Numbers in tables and KPIs use `tabular-nums` (`.tabular`).

Motion: page transitions and dialogs use short (160–260 ms) ease-out transitions; everything is
disabled under `prefers-reduced-motion` (CSS media query + `useReducedMotion()` for motion components).

### Components

`src/components/ui` contains Button (variants `primary · secondary · outline · ghost · danger ·
danger-ghost · link`, sizes, `loading`), Card, Badge, Input/Textarea, Label/Field, Select, Switch,
Slider, Checkbox, Tabs (underline and pill; underline tabs that don't fit scroll inside their bar
with faded edges and keep the active tab in view, so phones never scroll the page sideways),
Dialog/AlertDialog, Sheet, DropdownMenu, Tooltip,
Popover, ScrollArea, Separator, Skeleton, Progress, Kbd, Avatar, Table (+ `SortableHead` with
`aria-sort`), DataTable (filter, sort, paginate), Pagination, Segmented, EmptyState, StatCard
(with sparkline and direction-aware delta), PageHeader/SectionHeader, Breadcrumbs, CodeBlock/CopyButton
and Toaster. The `/__ui` route renders all of them in both themes.

### Data visualisation rules

* Categorical colours are assigned in the fixed `chart-1…6` order, never cycled; status colours
  (success/warning/danger) are reserved for state and always paired with an icon and label.
* Never two y-axes: traffic shows requests and latency as two stacked charts with a synced crosshair.
* Sequential data (drift heatmap, confusion matrix) uses one hue from `seq-low` to `seq-high`.
* Every chart has an `aria-label`, a hover tooltip (`TooltipCard`) and a legend when it has ≥ 2 series.
* Time is a time scale: x values are epoch ms with `type="number" scale="time"` and day ticks from
  `dayTicks()` (local midnights, thinned to ≤ 7–8), so spacing follows time rather than the number
  of data points (drift-share charts on Monitoring and the model's Monitoring tab).
* Missing is not zero: an hour without requests has `null` latency (W4 contract §3); latency lines
  don't connect nulls, so they show a gap, and the tooltip says "No traffic". A fleet row with no
  drift check shows `—`, a single check is a lone dot (no fake flat trend), and drift-alert chips
  only list checked models.
* Charts keep ≥ 8 px top margin so the highest tick label is never clipped.

### Live accuracy (feature `accuracy_alerts`)

`components/models/accuracy-card.tsx` holds the pieces: `AccuracyBadge` (state `ok`/`low`/`unknown`
as a status badge, with what it means in a tooltip), `ModelAccuracyBadge` (the model header; nothing
while the part is off) and `AccuracyCard` (Monitoring tab: latest check, threshold, labels, "Check
now", and `charts/accuracy-check-chart.tsx`, which draws each check against the threshold it used as
a step line; checks with too few labels are hollow). The Overview tab passes the current threshold
to `AccuracyChart` as a red dashed line. `useAccuracy(name, days, enabled)` is called with
`enabled: false` while the part is off, so no request is made that would answer `403`. The policy
form shows its **Live accuracy** card only when the part is on and the policy has `accuracy_*`
fields, and leaves those fields out of a save while the part is off. Floor and drop are a checkbox
plus a slider each, because `null` means "rule off". The mock (`mocks/db.ts`) builds checks every
six hours from the story's expected accuracy, so the demo's state follows the story instead of
flickering around the threshold: wine is low, iris shows a dip and the recovery.

### Promotion gate decisions

`components/models/gate-decision.tsx` renders the gate's verdict everywhere it appears (job
detail, version detail): headline per reason code (`DECISION_COPY`, incl. `guardrail_failed`), the
gate's own message, the primary metric — the champion value is labelled "re-scored on this
candidate's hold-out", because the gate re-evaluates the champion on the candidate's split — and,
when the API sends them, the guardrail checks (metric, candidate, champion, change, allowed
regression, passed). The version page reads the verdict from the training job's `result.decision`
(`GET /jobs?model=…&status=succeeded`), so a later manual promotion reason (`version.reason`) is
shown separately as "Reason given: …" instead of replacing it; the API's `auto: ` prefix on
automatic promotions is stripped for display (`displayReason()`). The policy form shows guardrail
settings (metrics + allowed regression) only when the policy has `guardrail_metrics`, so older
APIs keep working.

### Shadow tests

`components/models/shadow-panel.tsx` (feature `shadow`, wrapped in `<IfFeature>`): `ShadowPanel`
sits at the top of a model's Overview tab and on a version page (filtered to that version). It shows
the running or newest test as `ShadowTestCard` — agreement, accuracy of champion → shadow on labelled
rows, latency mean/p95 of both, requests scored with drops and failures, the policy's checks and the
verdict sentence — plus earlier tests as chips and a **Start shadow test** button
(`StartShadowDialog`: version, share of requests, optional request budget, duration). It renders
nothing when there is no test and nothing to start (no champion, or only the champion). The list
polls every 5 s while a test runs (`useShadowTests`, `refetchInterval` off when none runs) and **Show
disagreements** reads `…/rows?disagreements=true`. The model page's arrow menu has **Start shadow
test…**, and the waiting-challenger banner says when the challenger is in a shadow test. The gate
card shows `shadow_not_passed` as "Waiting for a shadow test" with the test's number; the policy form
shows the shadow requirement only when the policy has `require_shadow`. Capability `shadow` (editor)
guards start and stop.

### Datasets and references

* **Create model** offers builtin datasets and CSV uploads (`dataset:<id>`, with a target-column
  picker defaulting like the API: `target`, else the last column). When the `POST /models`
  response lists `ignored_columns` (non-numeric or unused, W4 contract §5) a warning toast names
  them; the dataset page repeats the note when the API exposes `ignored_columns` there.
* The model header links the **current** reference dataset (`reference_dataset_id` → name from
  `GET /datasets?model=…`), not the dataset the model was created from (shown on hover). The
  dataset page decides "is this the reference" from the model's `reference_dataset_id` (an upload
  switched in keeps `kind: "upload"`), falling back to `kind` on older APIs.
* Admins can delete a dataset (`DELETE /datasets/{id}`, capability `delete_datasets`) after a
  confirm dialog; `409 dataset_in_use` (still a model's reference) is explained by the error map.
* The upload dialog's size check uses `/system/info.max_upload_mb` (contract §4), else 50 MB.

### Lineage, data checks and tuning

* `lib/lineage.ts` turns `GET /models/{name}/lineage` into one **lane** per version (data → job →
  run → version → predictions → drift reports). `components/lineage/lineage-view.tsx` draws the
  lanes as rows of linked boxes from `md` up and as ordered lists below it; a *Boxes / List* toggle
  switches on wide screens. Only one of the two is displayed, so screen readers never read both.
  The version page shows it in a **Lineage** card; the system map adds it under the loop with the
  **Lineage layer** switch (`?layer=lineage`, kept next to `?model=`). Both need `lineage`.
* `components/data-checks/data-checks-card.tsx` shows a `DataCheckReport` on the job page (failed
  jobs too) and on the dataset page, where editors can run `POST /datasets/{id}/checks`. The policy
  tab offers `data_check_policy` when the API sends it. All behind `data_checks`.
* The launch dialog offers **Try all algorithms** (`tune`, behind `tuning`).
  `components/jobs/tuning-leaderboard.tsx` renders `result.tuning`: trials in run order while the
  job runs (the job polls every 1.5 s), ranked when it ends, with the winner marked.
* The mock API mirrors all three: `mocks/data-checks.ts` is a port of `core/data_checks.py`, and
  `MockDb.lineage()`, `planTuning()` and `planChecks()` build graphs, trials and reports from the
  demo story (a drift retrain warns about ranges; `block` fails the job early).

## 6. Mock mode

`VITE_API_MOCK=true` (or `--mode mock` / `--mode demo`) makes `main.tsx` start the MSW worker before
rendering. The same handlers run in Vitest through `msw/node` (`src/mocks/server.ts`).

* `mocks/data/datasets.ts` — per-class means/SDs of the real iris, breast-cancer and wine datasets;
  row sampling and a Gaussian naive-Bayes `predictProba` so the playground responds realistically.
* `mocks/data/drift.ts` — analytic KS/PSI/JS, quantiles and histograms for a given shift
  (memoised), matching the shape of `core/drift.py`'s output.
* `mocks/data/story.ts` — the scripted 14-day narrative (drift episode → retrain → recovery, a
  candidate rejected by the log-loss guardrail, a challenger awaiting review, a job running now).
  Events follow the backend's semantics: `drift.detected` (warning) only on a transition into
  dataset drift, `drift.cleared` on the way out, nothing for sub-threshold feature drift, and one
  `model.trained` event per version.
* `mocks/db.ts` — `MockDb`: users, API keys, models, versions, runs, jobs, drift reports, datasets,
  events, traffic buckets. Generated predictions are derived lazily from hashes, so 14 days of
  traffic cost almost nothing. A job engine advances queued/running jobs on every request using
  wall-clock time and applies their effects (new versions, promotions, reports, traffic). A
  `demo_story` job mirrors `services/demo_story.py` (traffic, a simulated report, the retrain), and
  `MockDb.demoStory()` builds the same four steps as the API. `notebookUrl` is `null` (no JupyterLab in
  the mock); tests set it.
* `mocks/live.ts` — the answer of `GET /live`: a steady stream worked out from the clock, separate from
  the 24-hour counts, and now and then a scheduled drift check so that the static demo stays alive.
* `mocks/handlers.ts` — auth (role checks, `X-API-Key`), validation errors with the SPEC error
  envelope, pagination, filters, and the API's limits: login throttling (5 failures in 300 s →
  `429 rate_limited` + `Retry-After`) and upload checks (extension, size, rows).
* `mocks/errors.ts` — the API's error responses for any code (`mockErrorResponse(code)`, used with
  `server.use(...)` in tests). Mock-mode test hooks: a token ending in `.revoked` / `.expired`
  (e.g. `mock.1.revoked`) gets `token_revoked` / `token_expired`, and
  `localStorage["driftwise.mock.fail"] = '{"POST /predict": "untrusted_model"}'` forces a code for
  matching requests (method + path suffix).

Only the mock build may say its data is simulated: copy that is true of mock mode alone (the
sidebar's "Simulated in your browser, resets on reload.") is gated on `IS_MOCK`, never on the
API's `demo_mode`, because a real demo stack persists everything. Status copy that depends on
configuration is derived from the API rather than written in: the drift-check schedule comes from
each policy's `drift_check_interval_minutes` (`checkSchedule()` / `formatInterval()` in
`lib/domain.ts` — fleet views show "every 6h", a range or "paused"), and the overview's autopilot
badge from `enabled` + `auto_retrain` + `auto_promote` (`autopilotStatus()`: on, "n of m models"
or off).


**Production builds carry no mock code.** `main.tsx` and the router check
`import.meta.env.VITE_API_MOCK` / `import.meta.env.DEV` inline, so Vite replaces them with literals
and drops the MSW chunk, the mock database and the `/__ui` gallery from `npm run build`; a small
Vite plugin removes `public/mockServiceWorker.js` from non-mock output, and source maps are only
emitted for the demo build. `scripts/check-dist.mjs` (run by both build scripts) fails the build
if any of that leaks into production, if the demo build lacks the worker, or if a JavaScript chunk
exceeds Vite's default 500 kB warning limit (the override was removed; the largest chunk is the
lazily loaded `charts` vendor chunk at ≈ 474 kB / 131 kB gzip). Production `dist/` went from 13 MB
to 2.6 MB.

## 7. How to…

### Add an endpoint

1. Add/adjust types in `lib/api/types.ts` (mirror the SPEC exactly).
2. Add a function to `lib/api/endpoints.ts`.
3. Add a hook (and a key in `qk`) to `lib/api/hooks.ts`; for mutations, invalidate affected keys.
4. Add an MSW handler in `mocks/handlers.ts` (back it with `MockDb` state if it mutates).
5. Add a contract test in `mocks/handlers.test.ts`.

### Add a page

1. Create `src/pages/<area>/<page>.tsx` with a default-exported component.
2. Register it in `src/router.tsx` with `lazy: page(() => import(...))` and a `handle.crumb`.
3. Add it to `components/layout/nav.ts` if it belongs in the sidebar (the ⌘K palette picks it up).
4. Use `PageHeader`, and render skeleton / `EmptyState` / `ErrorState` for each query.
5. Add a page test in `src/pages/__tests__/` using `renderApp(path, { as: role })`.

### Add a mock scenario

Edit `mocks/data/story.ts` (versions, drift function, accuracy curve, policy). Everything else —
reports, events, jobs, traffic and predictions — is derived from it. `mocks/db.test.ts` asserts the
story stays coherent.

## 8. Accessibility & responsiveness

* Keyboard: skip link, visible focus rings (`--ring`), every dialog/menu/select is a Radix primitive
  with focus management; ⌘K/Ctrl+K palette; tables are real `<table>`s with `aria-sort`.
* Screen readers: icon-only buttons have `aria-label`s, status badges pair icon + text, charts carry
  `aria-label`s, logs are a `role="log"` live region, toasts are announced by sonner.
* Contrast: text tokens are ≥ 4.5:1 in both themes (enforced by `contrast.test.ts`).
* Motion: `prefers-reduced-motion` disables animations globally and in `motion` components.
* Layout: mobile-first; sidebar becomes a sheet below `lg`, tables scroll horizontally, multi-column
  grids collapse at `md`/`xl`. Target widths: 375, 768, 1280 and 1440 px.

## 9. Testing

| Kind | Where | Notes |
|---|---|---|
| Unit | `lib/**/*.test.ts` | formatters, utils, permissions, API client |
| Contract | `mocks/handlers.test.ts`, `mocks/db.test.ts` | every endpoint through the typed client |
| Component | `components/__tests__` | primitives, DataTable, charts, app shell, palette |
| Page | `pages/__tests__` | full app at a route against MSW: login flow, promote, launch job, predict, API keys, policy… |
| Accessibility | `pages/__tests__/a11y.test.tsx`, `styles/contrast.test.ts` | axe-core on every main page (colour contrast excluded in jsdom); token contrast ≥ 4.5:1 computed from the OKLCH values in both themes |
| E2E | `e2e/` (Playwright) | 10 specs (auth, navigation, models, jobs, playground, monitoring, datasets, settings, roles, axe a11y) against the mock-mode dev server; `@mobile` tests also run on a Pixel 7 project; opt-in `screenshots.spec.ts` (docs screenshots) — see `frontend/README.md` |

`npm run test:coverage` enforces global thresholds (lines/statements 70 %, functions 65 %,
branches 60 %).

## Optional parts (feature switches)

The list lives in `backend/src/driftwise/services/features.py`. To add a part:

1. Backend: set `available=True` for its entry and put `dependencies=[require_feature("key")]` on its
   router or routes.
2. Console: wrap its routes with `gated("key", …)` in `router.tsx`, set `feature: "key"` on its entry in
   `nav.ts`, and wrap buttons, cards and tabs elsewhere in `<IfFeature feature="key">`.
3. Mock API: add it to `FEATURES` in `src/mocks/db.ts`.
4. Docs: add a row to the table in the user guide under *Features*.

## AI insights and assistant

* `components/ai/insight-notes.tsx` — `<InsightNotes target={…} />` on the overview, the model
  overview tab and the drift report. It asks for notes only while `ai_insights` is on, renders
  nothing when off or failing, and labels them with the API's `label` ("Rule-based" or "AI"; the
  badge's tooltip says why rule-based notes are shown although an AI is connected).
* `components/ai/assistant-panel.tsx` — the **Ask** button in the top bar (only while
  `ai_assistant` is on) and the side panel (a right `Sheet`): chat history with rename and delete,
  streamed answers, the tool that is running, and **Data used** links. Links are only rendered for
  console paths (`/…`, never `//…`); the answer itself is plain text with paragraphs and `- ` lists,
  never HTML or Markdown, so text from the AI or from data cannot inject markup.
* `lib/api/stream.ts` — `askAssistant()` posts the question with the session token and reads the
  Server-Sent Events from the `fetch` body (`EventSource` can only GET and can't send headers).
  `parseSSE()` is unit-tested. It works through the Vite dev proxy and nginx because the API sends
  `X-Accel-Buffering: no` and `Cache-Control: no-transform`.
* `pages/settings/ai.tsx` — Settings → AI (admins): provider, model, address, key or `service.json`
  (read in the browser and sent as text), token limit, the data-sharing switch, **Test connection**
  with the unsaved form, usage. The key field is always empty: the API only returns `key_hint`. A
  save remounts the form (`key` = `updated_at`).
* Mock API: `src/mocks/ai.ts` holds the connection, usage and chats, rule notes like the backend's
  and a canned, streamed answer built from the demo data. In the demo, a key that contains `bad`
  fails the connection test.
