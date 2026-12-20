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
| Tests   | Vitest + Testing Library + jsdom, axe-core, Playwright (e2e smoke)                            |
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

| Script                            | What it does                                                                             |
| --------------------------------- | ---------------------------------------------------------------------------------------- |
| `npm run dev`                     | Dev server on :5173 with the API proxy                                                   |
| `npm run dev:mock`                | Dev server with MSW mock mode (`--mode mock`)                                            |
| `npm run build`                   | Type-check + production build into `dist/`                                               |
| `npm run build:demo`              | Static demo build with mocks baked in (`--mode demo`); deploy anywhere with SPA fallback |
| `npm run preview`                 | Serve `dist/` on :4173                                                                   |
| `npm run lint`                    | ESLint, zero warnings allowed                                                            |
| `npm run typecheck`               | `tsc -b --noEmit`                                                                        |
| `npm run test` / `test:watch`     | Vitest unit, component and page tests                                                    |
| `npm run test:coverage`           | Tests with V8 coverage (thresholds enforced in `vite.config.ts`)                         |
| `npm run test:e2e`                | Playwright smoke test against the mock-mode dev server                                   |
| `npm run format` / `format:check` | Prettier                                                                                 |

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
- **breast-cancer-screening** — stable; challenger v4 waits for human review (auto-promote is off).
- **wine-cultivar-classifier** — mild drift on colour intensity and hue (warning) and a training job
  running right now; it finishes a couple of minutes after load and promotes v3.

Mutations (promote, rollback, launch jobs, predict, feedback, API keys, policies, uploads…) change the
in-memory state, and jobs progress in wall-clock time with streaming logs. Reloading the page resets
the demo.

## Testing

```bash
npm run test:coverage   # unit, contract, component, page and accessibility tests (Vitest + MSW)
npm run test:e2e        # Playwright smoke test; starts `dev:mock` automatically
SCREENSHOTS=1 npx playwright test screenshots --project=chromium   # every page, dark + light, 1440×900
```

- Page tests render the whole app at a route against the same MSW handlers the browser uses
  (`renderApp(path, { as: "editor" })` in `src/test/utils.tsx`).
- `src/pages/__tests__/a11y.test.tsx` runs axe-core on every main page; `src/styles/contrast.test.ts`
  checks that the design tokens meet WCAG AA contrast in both themes.
- Playwright needs its browsers once: `npx playwright install chromium`.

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
