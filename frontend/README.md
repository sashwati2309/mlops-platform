# Driftwise console

The web console for [Driftwise](../README.md) — a React + TypeScript single-page app that drives the
control-plane API described in [`docs/design/SPEC.md`](../docs/design/SPEC.md) §7. Architecture,
design tokens and "how to add a page" live in [`docs/frontend.md`](../docs/frontend.md).

## Stack

| Concern | Choice                                                                                        |
| ------- | --------------------------------------------------------------------------------------------- |
| Build   | Vite 8 (Rolldown), TypeScript 6 (strict)                                                      |
| UI      | React 19, Tailwind CSS v4, Radix primitives in shadcn-style components (`src/components/ui`)  |
| Data    | TanStack Query v5, typed fetch client (`src/lib/api`)                                         |
| Routing | React Router v7 (data router, lazy route modules)                                             |
| Charts  | Recharts 3 + small dependency-free SVG components (sparkline, heatmap)                        |
| Forms   | react-hook-form + zod                                                                         |
| UX      | cmdk command palette, sonner toasts, motion (respects `prefers-reduced-motion`), lucide icons |
| Fonts   | Inter + JetBrains Mono, self-hosted via `@fontsource-variable` (no CDN)                       |
| Mocks   | MSW v2 — one handler set shared by the browser (mock/demo mode) and Vitest                    |
| Tests   | Vitest + Testing Library + jsdom, axe-core, Playwright e2e + `@axe-core/playwright`           |
| Quality | ESLint 9 flat config (typescript-eslint, react-hooks, jsx-a11y), Prettier + Tailwind plugin   |

## Quick start

```bash
cd frontend
npm install
npm run dev:mock      # fully populated console, no backend needed → http://localhost:5173
```

Sign in with any demo account (password `driftwise`): `admin@driftwise.dev`, `editor@driftwise.dev`
or `viewer@driftwise.dev`. The login page fills them in for you in demo mode.

Against a real backend (`driftwise dev` on port 8000):

```bash
npm run dev           # proxies /api, /healthz, /readyz and /metrics to http://localhost:8000
```

Set `DRIFTWISE_API_URL` to proxy somewhere else, or `VITE_API_BASE_URL` to call an absolute API origin
directly (CORS must allow the console origin).

## Scripts

| Script                            | What it does                                                                                                                                             |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `npm run dev`                     | Dev server on :5173 with the API proxy                                                                                                                   |
| `npm run dev:mock`                | Dev server with MSW mock mode (`--mode mock`)                                                                                                            |
| `npm run build`                   | Type-check + production build into `dist/`, then `scripts/check-dist.mjs` (no mock worker, MSW chunk, `/__ui` gallery or source maps; no chunk > 500 kB) |
| `npm run build:demo`              | Static demo build with mocks baked in (`--mode demo`, with source maps); for any static host (see [Static demo](../docs/deployment.md#static-demo))      |
| `npm run test:static`             | Build the demo for a sub-path and test it the way GitHub Pages serves it                                                                                 |
| `npm run preview`                 | Serve `dist/` on :4173                                                                                                                                   |
| `npm run lint`                    | ESLint, zero warnings allowed                                                                                                                            |
| `npm run typecheck`               | `tsc -b --noEmit`                                                                                                                                        |
| `npm run test` / `test:watch`     | Vitest unit, component and page tests                                                                                                                    |
| `npm run test:coverage`           | Tests with V8 coverage (thresholds enforced in `vite.config.ts`)                                                                                         |
| `npm run test:e2e`                | Playwright end-to-end suite (incl. axe) against the mock-mode dev server                                                                                 |
| `npm run format` / `format:check` | Prettier                                                                                                                                                 |
| `npm run screenshots`             | Regenerate `docs/assets` screenshots + hero and optimise them (see `docs/assets/README.md`)                                                              |
| `npm run demo:record`             | Record the README demo tour and convert it to `docs/assets/demo.webp` (needs ffmpeg)                                                                     |

## Environment

| Variable            | Default                 | Purpose                                                                               |
| ------------------- | ----------------------- | ------------------------------------------------------------------------------------- |
| `VITE_API_MOCK`     | `false`                 | `true` starts MSW in the browser (set automatically by `--mode mock` / `--mode demo`) |
| `VITE_API_BASE_URL` | empty (same origin)     | Absolute API origin, e.g. `https://driftwise.example.com`                             |
| `VITE_BASE`         | `/`                     | Public base path for the build (e.g. `/driftwise/` for a sub-path deployment)         |
| `DRIFTWISE_API_URL` | `http://localhost:8000` | Dev-server proxy target                                                               |

## Mock mode

`src/mocks` contains MSW handlers for **every** endpoint in SPEC §7, backed by an in-memory database
(`src/mocks/db.ts`) generated deterministically from a seeded PRNG and a scripted story
(`src/mocks/data/story.ts`):

- **iris-classifier** — petal features drifted ~4 days ago, live accuracy dipped, the scheduled drift
  check fired, autopilot retrained on labelled production data and promoted v4; drift has since cleared.
  A later v5 beat v4's accuracy but was badly calibrated, so the log-loss guardrail rejected it.
- **breast-cancer-screening** — stable; challenger v4 waits for human review (auto-promote is off).
- **wine-cultivar-classifier** — mild drift on colour intensity and hue (warning) and a training job
  running right now; it finishes a couple of minutes after load and promotes v3.

Mutations (promote, rollback, launch jobs, predict, feedback, API keys, policies, uploads…) change the
in-memory state, and jobs progress in wall-clock time with streaming logs. Reloading the page resets
the demo.

## Testing

```bash
npm run test:coverage   # unit, contract, component, page and accessibility tests (Vitest + MSW)
npm run test:e2e        # Playwright end-to-end suite; starts `dev:mock` automatically
```

- Page tests render the whole app at a route against the same MSW handlers the browser uses
  (`renderApp(path, { as: "editor" })` in `src/test/utils.tsx`).
- `src/pages/__tests__/a11y.test.tsx` runs axe-core on every main page in jsdom;
  `src/styles/contrast.test.ts` checks that the design tokens meet WCAG AA contrast in both themes.

### End-to-end tests (Playwright)

The suite in `e2e/` drives the real console in a real browser against mock mode:

| Spec                 | Covers                                                                                                                                                                                                                                                                                  |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auth.spec.ts`       | sign in, wrong password, validation, demo tiles, `?next=` redirect, sign out, `Retry-After` lockout countdown, revoked-session notice                                                                                                                                                   |
| `navigation.spec.ts` | every sidebar link, ⌘K palette, breadcrumbs, 404, not-found states with a way back, theme persistence and System default, derived autopilot/schedule copy, collapsed sidebar, phone drawer, no horizontal overflow at 412 and 390 px (14 routes), model tabs scrolling inside their bar |
| `models.spec.ts`     | overview KPIs, models list → detail → tabs, promote with reason (toast, badge, audit trail), rejected-override needs a reason, rollback, compare, version detail with the gate decision, guardrail rejection on version and job pages                                                   |
| `jobs.spec.ts`       | launch a training job and follow its live log to success, status filter, deep-linked launch dialog                                                                                                                                                                                      |
| `playground.spec.ts` | predict + "correct" feedback, "incorrect" with the actual class, code snippets                                                                                                                                                                                                          |
| `monitoring.spec.ts` | fleet view, drift-share chart on a real time axis (unique day ticks), drift report statistics + histograms + drifted filter, on-demand drift check                                                                                                                                      |
| `datasets.spec.ts`   | CSV upload (`e2e/fixtures/iris-sample.csv`) validated against a schema; missing-column error; model from an uploaded CSV with the ignored-columns warning; admin deletes a dataset, a reference can't be deleted                                                                        |
| `settings.spec.ts`   | API key copy-once dialog, prefix-only listing, revoke, key authenticates the API but can't mint keys (`session_required`); change own password then sign in with it; admin password reset; appearance/system                                                                            |
| `roles.spec.ts`      | viewer sees disabled actions with an explanation (inline on Predict), no keys, read-only policy                                                                                                                                                                                         |
| `a11y.spec.ts`       | `@axe-core/playwright` on 16 pages × 2 themes; serious/critical violations fail                                                                                                                                                                                                         |
| `console.spec.ts`    | no console errors/warnings on 30 routes as admin and viewer (incl. no 403s, HydrateFallback, controlled selects), sign-in page, run detail                                                                                                                                              |

Tests tagged `@mobile` also run on the `mobile` project (Pixel 7). The mock API runs jobs in
wall-clock time; a test can speed them up with `startSignedIn(page, role, theme, { jobSpeed: 4 })`,
which sets `localStorage["driftwise.mock.jobSpeed"]` (mock mode only). To exercise error handling,
`localStorage["driftwise.mock.fail"]` forces an API error code for matching requests and a token
ending in `.revoked` gets `401 token_revoked` (see `src/mocks/errors.ts`).

`real-stack.spec.ts` is an opt-in smoke test against a **real** backend (no mocks): it signs in,
browses a model, opens a drift report, predicts, and visits every route checking that nothing
crashes or shows an error state:

```bash
cd backend && driftwise dev --demo          # API on :8000 with two weeks of seeded history
cd frontend && npm run dev                   # console on :5173, proxied to the API
E2E_REAL_STACK=1 PW_BASE_URL=http://localhost:5173 npx playwright test real-stack --project=chromium
```

Run against a server that is already up (e.g. `npm run preview` of `build:demo`, or another port):

```bash
PW_BASE_URL=http://localhost:4173 npx playwright test
```

If Playwright's browsers can't be installed on your machine, run them from the official image —
the app runs on the host and the browser in the container:

```bash
npm run dev:mock -- --host 0.0.0.0 --port 5173 &
docker run --rm --network host --ipc=host -e PW_BASE_URL=http://localhost:5173 \
  -v "$PWD":/work -w /work mcr.microsoft.com/playwright:v1.66.1-noble npx playwright test
```

(`--network host` works on Linux; on Docker Desktop use
`-e PW_BASE_URL=http://host.docker.internal:5173` instead.) Install browsers locally once with
`npx playwright install chromium`.

## Brand assets

The logomark lives in `src/components/common/logo.tsx` and `public/favicon.svg`. Raster icons and the
Open Graph image (`public/*.png`) are generated by `python scripts/generate_brand_assets.py`
(Pillow; uses Inter if installed).

## Project structure

```text
src/
├── App.tsx, main.tsx, router.tsx   # providers, bootstrap (starts MSW in mock mode), routes
├── components/
│   ├── ui/          # design-system primitives (Button, Dialog, Table, DataTable, StatCard, …)
│   ├── layout/      # app shell: sidebar, top bar, command palette, theme toggle, health dot
│   ├── charts/      # Recharts wrappers + SVG sparkline/heatmap/confusion matrix
│   ├── common/      # status badges, permission gate, error states, event items, logo
│   ├── models/ jobs/ # feature components shared across pages (promote dialog, launch job)
├── lib/
│   ├── api/         # types.ts (SPEC §7), client.ts (fetch + ApiError), endpoints.ts, hooks.ts
│   ├── auth.tsx, theme.tsx, permissions.ts, format.ts, utils.ts, constants.ts
├── mocks/           # MSW handlers, in-memory db, deterministic fixtures
├── pages/           # one module per route (lazy-loaded)
├── styles/globals.css  # Tailwind v4 + design tokens for both themes
└── test/            # Vitest setup and render helpers
```

## Conventions

- **Types mirror the API exactly** (snake_case). No mapping layer; `src/lib/api/types.ts` is the
  single source of truth on the client.
- **Pages never call `fetch`.** Use a hook from `src/lib/api/hooks.ts`; add the endpoint to
  `endpoints.ts`, a query key to `qk`, and an MSW handler in `src/mocks/handlers.ts`.
- **Every data view has three states**: skeleton while loading, `EmptyState` when empty,
  `ErrorState` (with retry) on failure.
- **Role-aware UI**: wrap write actions in `<PermissionGate capability="…">` — viewers see the
  control disabled with a tooltip explaining why.
- **Colours come from tokens** (`bg-card`, `text-muted-foreground`, `var(--chart-1)`…), never raw hex
  in components, so both themes stay in sync.
- **Accessibility**: every control has a label, focus rings are visible, charts carry `aria-label`s and
  status is never conveyed by colour alone (badges pair icon + text).
- Commit only when `npm run lint`, `npm run typecheck`, `npm run test:coverage` and `npm run build`
  are clean.
