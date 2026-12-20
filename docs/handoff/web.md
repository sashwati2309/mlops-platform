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
