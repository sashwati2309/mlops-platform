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
| `/models`, `/models/:name`, `/models/:name/:tab` | Models list, model detail (tabs `overview · versions · monitoring · predictions · policy`) |
| `/models/:name/versions/:version`, `/models/:name/compare?versions=3,4` | Version detail, version compare |
| `/experiments`, `/runs/:runId` | Experiments & runs |
| `/jobs`, `/jobs/:id` | Jobs list, job detail (live logs) |
| `/monitoring`, `/monitoring/reports/:id` | Fleet monitoring, drift report |
| `/playground` | Prediction playground |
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
  polls every 1.5 s until the job finishes; system health every 30 s; overview every 60 s.
* **Errors**: 4xx are not retried; network/5xx retry twice. A global `MutationCache.onError` toasts
  the API message for mutations without their own handler.
* **Placeholder data**: paginated tables keep the previous page visible (`keepPreviousData`) and dim
  it while the next page loads.

## 4. Auth and roles

1. `POST /auth/login` → token stored in `localStorage` (`driftwise.token`) → `GET /auth/me` cached
   under `qk.me`.
2. `RequireAuth` guards the shell; unauthenticated users go to `/login?next=<path>`. `next` is
   validated to be an app-relative path (no open redirects).
3. Any 401 calls the handler registered by `AuthProvider`, which marks the session as expired and
   clears it. `RequireAuth` then routes to `/login?next=<path>&expired=1` inside the SPA (no full page
   reload), and the login page shows a "session expired" notice.
4. Role-aware UI: `useAuth().can("promote")`, or wrap a control in
   `<PermissionGate capability="promote">`. Denied controls stay visible and focusable, are marked
   `aria-disabled`, swallow activation and explain the missing role in a tooltip.

## 5. Design system

### Tokens

All colours are CSS custom properties defined twice in `src/styles/globals.css` — `:root` (light) and
`.dark` (dark, the hero theme) — and exposed to Tailwind through `@theme inline`, so `bg-card`,
`text-muted-foreground`, `border-border-strong`, `bg-brand-soft` etc. work in both themes.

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
Slider, Checkbox, Tabs (underline and pill), Dialog/AlertDialog, Sheet, DropdownMenu, Tooltip,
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

## 6. Mock mode

`VITE_API_MOCK=true` (or `--mode mock` / `--mode demo`) makes `main.tsx` start the MSW worker before
rendering. The same handlers run in Vitest through `msw/node` (`src/mocks/server.ts`).

* `mocks/data/datasets.ts` — per-class means/SDs of the real iris, breast-cancer and wine datasets;
  row sampling and a Gaussian naive-Bayes `predictProba` so the playground responds realistically.
* `mocks/data/drift.ts` — analytic KS/PSI/JS, quantiles and histograms for a given shift
  (memoised), matching the shape of `core/drift.py`'s output.
* `mocks/data/story.ts` — the scripted 14-day narrative (drift episode → retrain → recovery, a
  challenger awaiting review, a job running now).
* `mocks/db.ts` — `MockDb`: users, API keys, models, versions, runs, jobs, drift reports, datasets,
  events, traffic buckets. Generated predictions are derived lazily from hashes, so 14 days of
  traffic cost almost nothing. A job engine advances queued/running jobs on every request using
  wall-clock time and applies their effects (new versions, promotions, reports, traffic).
* `mocks/handlers.ts` — auth (role checks, `X-API-Key`), validation errors with the SPEC error
  envelope, pagination, filters.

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
