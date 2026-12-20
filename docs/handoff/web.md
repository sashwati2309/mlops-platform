# Handoff log — workstream `web` (frontend console)

Branch `wip/web`. Owns `frontend/`, `docs/frontend.md` and this file. Contract: SPEC §7 (REST API) and §9.

## Environment notes
- Node 22 / npm 10. Versions pinned exactly in `frontend/package.json` (checked with `npm view` on 2026-12-20).
- **TypeScript 6.0** (not 7): typescript-eslint 8.76 supports `<6.1`. **ESLint 9.39**: eslint-plugin-jsx-a11y
  6.10 declares peer `eslint <=9`. **React Router 7.18** and **MSW 2.15** as required by SPEC §9 / the brief
  (v8 / v3 exist upstream).
- Playwright browsers cannot be downloaded here: `PLAYWRIGHT_DOWNLOAD_HOST` points at `127.0.0.1:1`
  (deliberately blocked), and the sandbox browser tool cannot open localhost. Visual screenshot review
  was therefore not possible in this environment; see the final entry for what was done instead.

---

## P3-01 – P3-05 · Scaffold, design system, app shell, API layer, mock mode

**What**
- P3-01: Vite 8 + React 19 + TS 6 strict scaffold in `frontend/` with `@/` alias, Tailwind v4
  (`@tailwindcss/vite`), ESLint 9 flat config (typescript-eslint, react-hooks, jsx-a11y,
  react-refresh), Prettier + Tailwind plugin, Vitest + Testing Library + jsdom + V8 coverage
  (thresholds 70/70/65/60), scripts `dev`, `dev:mock`, `build`, `build:demo`, `preview`, `lint`,
  `typecheck`, `test`, `test:coverage`, `test:e2e`, `format`. Dev server :5173 proxies `/api`,
  `/healthz`, `/readyz`, `/metrics` to `DRIFTWISE_API_URL` (default `http://localhost:8000`).
- P3-02: design tokens for light + dark (`src/styles/globals.css`), Inter/JetBrains Mono via
  `@fontsource-variable`, ~30 primitives in `src/components/ui`, charts kit (sparkline, heatmap,
  confusion matrix, importance bars, histogram overlay, traffic/accuracy/drift-share charts).
- P3-03: app shell — collapsible persisted sidebar with SVG logomark, nav groups, running-jobs badge,
  environment/demo badge, top bar with route-driven breadcrumbs, ⌘K/Ctrl+K command palette (pages,
  models, actions, theme), theme menu (light/dark/system, persisted, no flash on load), health dot
  (`/system/health`), user menu, mobile sheet nav, skip link, page transitions (reduced-motion aware),
  route error boundary and 404.
- P3-04: `src/lib/api` — `types.ts` mirrors SPEC §7 1:1 (snake_case), `client.ts` (base URL,
  bearer token, multipart, error envelope → `ApiError`, network errors, 401 → logout + redirect),
  `endpoints.ts` (one function per endpoint), `hooks.ts` (TanStack Query hooks, query keys, polling
  for running jobs/health). `AuthProvider` (login, `/auth/me`, logout), role matrix + `PermissionGate`.
- P3-05: MSW handlers for every §7 endpoint (`src/mocks/handlers.ts`) over a deterministic in-memory
  `MockDb` built from a scripted 14-day story (iris drift → autopilot retrain → recovery; clinical
  challenger awaiting review; wine warning + running job). Jobs progress in wall-clock time with
  streaming logs and apply side effects; mutations change state.

**Why** — foundation every page builds on; the mock layer lets the console be developed, tested and
demoed independently of the backend that is being built in parallel.

**Tests / dry run**
- `npm run lint` → 0 problems · `npm run typecheck` → clean · `npm run build` → OK (MSW and charts are
  lazy chunks, not in the initial load).
- `npm run test:coverage` → 7 files, **68 tests passed**; coverage statements 81.2 %, lines 82.4 %,
  functions 69.7 %, branches 73.7 % (pages not yet built are stubs at this commit).
- Contract tests drive every endpoint through the typed client against the handlers
  (`src/mocks/handlers.test.ts`), plus story-coherence tests (`src/mocks/db.test.ts`).

**Docs** — `frontend/README.md`, `docs/frontend.md` (architecture, tokens, how-tos).

**Next / caveats** — pages are stubs at this commit (filled in by the following commits).

---

## P3-06 – P3-11 · Login, overview and model management

**What**
- P3-06 Login: split layout with an animated mesh-gradient brand panel and closed-loop illustration,
  zod-validated form, password reveal, API error and "session expired" banners, safe `next` redirect,
  demo-account picker when `system/info.demo_mode` is true.
- P3-07 Overview: KPI stat cards with sparklines and deltas vs the previous 24 h, closed-loop status
  strip (Train → Promote → Serve → Monitor → Retrain with last-run times), traffic as two synced charts
  (requests / latency — no dual axis), recent activity feed, model health grid with 14-day live
  accuracy sparklines.
- P3-08 Models list: cards/table toggle (persisted), search, drift-status filter with counts, create
  model dialog (display name → slug, dataset, algorithm, train now) that navigates to the new model.
- P3-09 Model detail: header (badges, Try it / Run drift check / Train / promote / rollback / compare),
  challenger review banner, routed tabs — Overview (champion metrics, live accuracy vs offline, traffic,
  predicted-class distribution, schema), Versions (timeline + table, compare selection, promote with
  confirm + reason, rollback), Monitoring (drift share timeline, feature × time PSI heatmap, latest
  check, reports table), Predictions (server-paginated log, labelled filter, inline labelling,
  correctness), Policy (react-hook-form + zod, sliders/switches with threshold tooltips, sticky save bar,
  read-only for viewers).
- P3-10 Version detail: metric strip, promotion decision, confusion matrix heatmap, feature importance
  bars, lineage (run link, trigger, reference vs production rows), params, promotion trail.
- P3-11 Compare: pick 2–3 versions (URL state), metrics with best-value highlight and direction-aware
  deltas, param diff highlighting, overlaid importance, confusion matrices.

**Tests / dry run** — isolated tree (later pages stashed): `npm run lint` 0 problems, `npm run
typecheck` clean, `npm run test:coverage` **88 passed** (10 files; statements 84.0 %, lines 85.2 %,
functions 75.9 %, branches 75.4 %), `npm run build` OK. Page tests cover the login flow (redirect +
`next`, validation, bad credentials, demo picker), overview content and viewer gating, models
search/filter/table/create/validation, promote with reason, rollback, monitoring heatmap, inline
labelling, policy save and read-only, 404 model, version detail and compare.

**Docs** — `frontend/README.md` unchanged in scope; `docs/frontend.md` already documents the patterns.

---

## P3-12 – P3-17 · Experiments, jobs, monitoring, playground, datasets, activity, settings

**What**
- P3-12 Experiments: experiment selector cards, metric-vs-time scatter (selectable metric, click to
  open), sortable/filterable runs table; run detail with metric-history charts, params, tags, artifacts.
- P3-13 Jobs: server-paginated table with live status/progress (2 s polling while active), status /
  type / model filters, launch dialog deep-linkable via `?launch=<type>` (type-specific forms:
  algorithm + hyper-parameter sliders, feedback/auto-promote, drift window, retrain force, simulate
  n/drift/features/label fraction); job detail with terminal-style streaming logs (follow toggle,
  copy, colour-coded levels), progress, promotion-gate decision card, result summary, params, cancel,
  and cache invalidation + toast when a watched job finishes.
- P3-14 Monitoring: fleet KPIs and table with drift sparklines, drift share by model chart; drift
  report with summary, per-feature cards (PSI/KS/p/JS with threshold tooltips, reference vs current
  histogram, stats comparison), drifted-only filter, prediction drift and an explainer.
- P3-15 Playground: model picker (URL state), schema-driven sliders + numeric inputs with ranges from
  the reference dataset profile, presets (random reference row, drifted sample, reset), animated
  probability bars, confidence/latency/version, correct/incorrect feedback, live recent-predictions
  stream, curl/Python/JavaScript snippets built from the current inputs.
- P3-16 Datasets: list with model filter; upload dialog with drag-and-drop, client-side CSV header
  preview, schema validation (missing/extra columns) before upload; dataset detail with target
  distribution, per-feature histograms + stats, preview table, "set as reference" confirmation.
- P3-17 Activity timeline grouped by day with severity/type/model filters and "load older"; Settings:
  profile + role cards, appearance (theme previews, density), API keys (create → copy-once dialog that
  can't be dismissed by clicking outside, revoke with confirm), users (admin only: add, role change,
  deactivate, self-protection), system (component health, build info, MLflow/MinIO/API docs links).

**Tests / dry run** — `npm run lint` 0 problems, `npm run typecheck` clean, `npm run test:coverage`
**111 passed** (13 files; statements 87.5 %, lines 89.3 %, functions 83.0 %, branches 77.1 %),
`npm run build` OK. New page tests: job filters, launch simulate/train jobs, job decision/logs,
streaming + cancel, failed job; fleet monitoring and drift report filter; playground predict +
feedback, snippets, viewer gating; experiments filter and run detail; dataset upload validation and
set-reference; activity filters; settings profile/appearance/API key copy-once + revoke/users/system.

**Note** — while verifying this group in isolation an earlier `git stash pop` briefly applied another
workstream's stash (the shared stash list) to this worktree. It was undone immediately with
`git reset --hard HEAD` on this branch; that stash (`WIP on wip/api`) is untouched and still in the
list. Later commits avoid `git stash` entirely.

---

## P3-18 · Polish: brand, accessibility, gallery, e2e harness

**What**
- Logomark redesigned (reference vs drifted wave — the first draft read as a smiley at small sizes),
  `public/favicon.svg`, generated PNG favicon / apple-touch / 192 / 512 icons and a 1200×630 Open Graph
  image (`scripts/generate_brand_assets.py`, Pillow), `site.webmanifest`, `robots.txt`, meta + OG tags.
- Accessibility: axe-core audit of every main page (`a11y.test.tsx`) — fixed heading order (card
  titles are `h2`), tab panels for routed tabs, no interactive content inside chart `img` roles, labelled
  checkboxes, focusable scrollable log; token contrast test (`styles/contrast.test.ts`) — light-theme
  success/warning/info were darkened to clear 4.5:1 on their soft badge backgrounds.
- `/__ui` component gallery (dev + mock builds) showing tokens, typography and every primitive.
- Playwright: `playwright.config.ts` (desktop 1440×900 + Pixel 7, webServer = `dev:mock`),
  `e2e/smoke.spec.ts` (sign-in, model → versions → drift report, playground, ⌘K) and opt-in
  `e2e/screenshots.spec.ts` (all pages, dark + light) for Phase 5.

**Tests / dry run** — `npm run lint` 0, `npm run typecheck` clean, `npm run test:coverage` **136 passed**
(15 files; statements 87.6 %, lines 89.3 %, functions 83.0 %, branches 77.3 %), `npm run build` and
`npm run build:demo` OK, `npx playwright test --list` → 8 tests in 1 file (+ screenshots spec, skipped
by default). `npm run dev:mock` dry run: server ready on :5173, `/mockServiceWorker.js` served,
`VITE_API_MOCK` = "true" in mock mode.

**Caveat** — Playwright browsers could not be installed in this environment (download host blocked:
`PLAYWRIGHT_DOWNLOAD_HOST=127.0.0.1:1`), so the e2e specs and the screenshot review were not executed
here; run `npx playwright install chromium && npm run test:e2e` locally or in CI.

## P3-19 · Test hardening and coverage

**What**
- `src/lib/providers.test.tsx`: session expiry (stale token → `/login?next=…&expired=1` with notice),
  signed-in users bounced off `/login`, unsafe `next` (`//evil.example.com`) ignored, API outage shows
  the recoverable error state, query-client retry policy (no retry on 4xx, max 2 on 5xx), global
  mutation-error toast, `invalidateAfterJob`, theme "system" mode following `prefers-color-scheme`,
  persisted theme/density, provider guard.
- **Bug fixed while writing them**: a 401 used to trigger `window.location.assign(...)` (full reload)
  and the `expired=1` flag was lost on first load because the token was already cleared when
  `RequireAuth` rendered. `AuthProvider` now keeps a `sessionExpired` flag and `RequireAuth` builds the
  redirect from it — the expiry notice now appears reliably and no reload happens.

**Tests / dry run** — `npm run lint` 0 warnings, `npm run typecheck` clean, `npm run format:check`
clean, `npm run test:coverage` **144 passed** (16 files; statements 88.0 %, branches 78.1 %,
functions 83.3 %, lines 89.7 %; thresholds 70/60/65/70), `npm run build` and `npm run build:demo` OK.

**Docs** — `docs/frontend.md` §4 (auth flow) updated.

## Spec deviations

- **Overview traffic window**: the mock `GET /overview` returns 48 hourly `traffic` points; the UI
  renders whatever length the backend returns, so a 24-point backend works unchanged.
- **Library versions**: React Router 7 (data router, lazy routes) and MSW 2 are used as the contract
  names them; TypeScript is pinned to 6.0.x (not 7) and ESLint to 9.x because typescript-eslint 8.76
  supports TS < 6.1 and eslint-plugin-jsx-a11y 6.10 peers on ESLint ≤ 9 (npm prints a deprecation
  notice for ESLint 9 on install; harmless).
- **External links**: the Settings → System page links to `/api/docs`
  (FastAPI OpenAPI UI) and `/metrics`; these are assumed to exist on the backend as the SPEC describes,
  and are proxied by the Vite dev server together with `/api`, `/healthz`, `/readyz`.
- **Session expiry** is signalled with `?expired=1` on `/login` (UI-only convention, not in the SPEC).

## Known gaps

- No visual screenshot review was possible: Playwright browsers cannot be downloaded here and no
  system Chromium exists. Only the generated brand assets (`public/og-image.png`, `icon-512.png`,
  `icon-192.png`) were reviewed as images. Run `SCREENSHOTS=1 npx playwright test e2e/screenshots.spec.ts`
  locally (writes `/tmp/web-shots` by default) and review before publishing the demo.
- The e2e smoke spec (`e2e/smoke.spec.ts`, 4 tests × 2 projects) is listed but was never executed.
- Charts are exercised by render tests only; there is no pixel-level visual regression suite.
