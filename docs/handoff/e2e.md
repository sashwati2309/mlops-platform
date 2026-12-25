# Handoff log — workstream `e2e` (visual QA, Playwright, docs assets)

Branch `wip/e2e`. Owns `frontend/` (except the `minio_console_url` field and the Settings → System
page, which `platform` renames), `docs/assets/` and this file.

## Environment notes

- Playwright browsers still cannot be downloaded in this sandbox. Everything browser-based ran inside
  the official image **`mcr.microsoft.com/playwright:v1.66.1-noble`** (matches `@playwright/test`
  1.66.1) with `--network host`, against a Vite server started on the host:

  ```bash
  # host: mock-mode dev server on a port no other agent uses
  npx vite --mode mock --host 0.0.0.0 --port 5391 --strictPort &
  # container: the browsers live in the image; the config skips its own webServer when
  # PW_BASE_URL is set
  docker run --rm --network host --ipc=host -e PW_BASE_URL=http://localhost:5391 \
    -v "$PWD":/work -w /work mcr.microsoft.com/playwright:v1.66.1-noble npx playwright test
  ```

  (The screenshot runs also mount `../docs` so the spec can write `docs/assets/`.)
- `ffmpeg` is available on the host (`/usr/bin/ffmpeg`), used for the demo GIF.

---

## Visual review — three capture → review → fix passes (Task 1)

Every route was captured in mock mode at 1440×900 in dark and light, plus 390×844 (@2x) for overview,
model detail, playground, drift report and the mobile nav drawer, with
`SCREENSHOTS=1 SCREENSHOT_SET=review` (the review set adds full-page captures and extra states:
promote dialog, launch-job dialog, ⌘K palette, model monitoring/predictions/policy tabs, settings
profile/appearance/users, 404). Every image was opened and reviewed.

### Pass 1 — what I saw

| Area | Problem |
| --- | --- |
| All Recharts charts | Y-axis labels clipped on the left ("00%" instead of "100%") — negative chart margins plus a fixed axis width. |
| All time-series | The current, partially filled hour plotted as a cliff at the right edge (traffic "collapse", Predictions sparkline dropping to ~0, "3 req in the last hour" on the closed-loop strip). |
| Sparklines | The end dot was an ellipse (SVG stretched with `preserveAspectRatio="none"`); lines were jagged polylines. |
| KPI cards | Cards without a sparkline reserved an empty 34 px gap; footnotes did not line up across a row (Monitoring KPIs looked hollow). |
| Live accuracy chart | Odd ticks (74 / 81 / 87 / 94 %); the "offline" reference label sat on top of the latest data point. |
| Run detail | Metric-history x-axis was categorical (10, 20 … 80, 100, 120 unevenly spaced); y ticks 0.70 / 0.77 / 0.84; tag values overflowed the card. |
| Experiments | Runs table wrapped run names onto 4 lines and clipped "Started"; experiment cards truncated `driftwise/breast-cancer-screeni…`; scatter x-axis had 4 ticks bunched on the right. |
| Versions timeline | Accuracy, delta, Compare checkbox and action drifted horizontally row to row (action width varied: Promote / Roll back / none). |
| Compare | Values with deltas didn't line up under their column headers. |
| Job detail | Progress shown twice (header mini-bar + card); log area ended half-way with a second background; parameters JSON overflowed its card; Duration said "In progress". |
| Playground | **Mobile bug**: the page scrolled horizontally (an implicit grid column grew to the width of the curl snippet) so the Predict button was off-screen; preset buttons wrapped awkwardly; recent-predictions rows overflowed the card. |
| Login | Demo-account tiles showed truncated `admin@…`. |
| Mobile top bar | No brand at all — just icons. |
| Overview closed loop | "3 models checked every …" truncated. |
| Model detail | Predicted-classes chart y-axis had tick marks but no labels; latency chart had no legend; champion-metrics card had a large empty bottom. |
| Drift report | Histogram y ticks unevenly spaced (0 / 8 / 15 / 30 %); window header "Dec 17 18:00 → 18:00" looked like a zero-length window. |

### Pass 1 → 2 — what I changed

- `components/charts/*`, monitoring, experiments, run detail, model overview tab: margins `left: 0`,
  `right: 12`; Y axes sized to fit their labels.
- `lib/utils.ts`: `completeBuckets()` drops in-progress trailing buckets (overview KPIs, traffic
  charts, closed-loop "Serve" count, model traffic and class-mix chart); `evenTicks()` and
  `niceScale()` give round axis ticks (1 / 2 / 2.5 / 5 × 10ⁿ). Unit-tested.
- `Sparkline`: monotone-cubic smoothing (no overshoot) and an HTML end dot that stays round.
- `StatCard`: no reserved space without a sparkline; footnote pinned to the bottom (`mt-auto`) so
  rows align; new `tone` (coloured icon) and `children` slot. Monitoring KPIs got icons + tones;
  the overview drift card shows linked status chips per model.
- `AccuracyChart`: 5 %/10 % ticks and a legend (live vs dashed offline) instead of the on-line label.
- `TrafficCharts`: latency legend (p95 solid, average dashed).
- Experiments: short experiment names (`driftwise/` prefix dropped, full name in `title`), colour dot
  per run instead of an Experiment column, no-wrap columns, evenly spaced date ticks, nice y scale.
- Run detail: numeric step axis, nice y scale, fixed-layout key/value tables that truncate.
- Versions timeline: fixed-width metric and action columns; the champion shows "● Serving".
- Compare: delta slot reserved in every column so numbers line up under headers.
- Job detail: header shows only the status badge; elapsed time ticks live ("48s so far");
  parameters rendered as a flattened key/value list with a copy-as-JSON button.
- Playground: `grid-cols-1` on small screens (fixes the horizontal overflow), stacked card header on
  mobile, full-width model picker on mobile, fixed-width source/time columns.
- Login: demo tiles show what each role can do (full e-mail in `title`).
- Top bar: logo on phones. Overview: closed-loop copy shortened; page-header text uses
  `text-pretty` (no orphans).
- Model overview tab: champion card footer ("Promoted 4 days ago · Version details →").
- Report detail + model monitoring tab: `formatWindow()` shows "Dec 17 18:00 → Dec 18 18:00".
- `CodeBlock`: optional `wrap`. `JobStatusCell`: optional `showProgress`.

### Pass 2 — what I saw

- `width="auto"` on Recharts Y axes (tried first) measured 0 px in some charts → labels reduced to
  "%". Reverted to a fixed 44 px with zero left margin (labels fit in both themes).
- Overview "Predictions" delta disappeared: with the partial hour dropped the earlier window had 23
  points and the old code required 48. Deltas now compare hourly means of both windows.
- Drift histograms still had uneven ticks; class-mix chart showed 0 / 15 / 30 / 60.
- Models list: a lot of empty space under three cards.
- Job log panel: fixed height left a big empty terminal for a job with 7 lines.

### Pass 2 → 3 — what I changed

- Histogram and class-mix axes use `niceScale` with `interval={0}`.
- Model cards show a 14-day live-accuracy sparkline (warning/drift coloured) and "Checked … ago".
- Log panel sizes to its content (`min-h` 260 px, `max-h` 480 px) and the log/parameters grid
  aligns to the top.

### Pass 3 — result

Targeted re-captures after the last fixes confirmed round 0 / 10 / 20 / 30 % histogram ticks, the
content-sized log panel and labelled class-mix axis. All 63 review captures rendered (blank-image check over every PNG: none). Remaining observations,
judged acceptable: model-detail tabs scroll horizontally on a 390 px phone (the scroll affordance is
the cut-off tab label); the compare table's base column is narrower than the others (auto layout).

The review screenshot spec also surfaced a flake source: routes are lazy-loaded, so "network idle"
can fire before the page renders. `settle()` now waits for a heading first.

**Tests / dry run (polish commit)** — `npm run lint` 0 problems · `npm run typecheck` clean ·
`npm run test:coverage` 16 files, **147 passed** (statements 88.25 %, branches 78.24 %, functions
83.52 %, lines 89.97 %) · `npm run build` and `npm run build:demo` OK · Playwright (container)
`e2e/smoke.spec.ts` **4 passed** — the smoke spec had never run before and needed two selector fixes
(`getByLabel("Password", { exact: true })` — the reveal button is also labelled "Show password";
"Closed loop" matched two elements).

---

## P5-01 · Playwright e2e suite with axe checks (Task 2)

**What** — `frontend/e2e/` replaces the 4-test smoke spec with 10 specs / 72 tests (+2 `@mobile`
tests on the Pixel 7 project), listed in `frontend/README.md` → "End-to-end tests". Shared helpers
in `e2e/support.ts` (`startSignedIn` seeds a mock token + theme + optional job speed,
`signInWithForm`, `navTo`, `api`, `settle`). Fixture `e2e/fixtures/iris-sample.csv` (30 rows).
`@axe-core/playwright` 4.14.1 added (dev). `tsconfig.node.json` gains the DOM lib for
`page.evaluate` callbacks.

**Product fixes the suite surfaced** (real browser + axe found what jsdom could not):
- Contrast: sidebar group labels, closed-loop details, event meta lines and ⌘K group headings used
  `text-muted-foreground/70–80` (below 4.5:1 in light theme); revoked API keys / deactivated users
  were dimmed with `opacity-60`. All now use the full muted token.
- `label-content-name-mismatch`: the search button, account menu and health link had aria-labels
  that didn't contain their visible text — replaced with visible text + `sr-only` text /
  `aria-keyshortcuts`.
- Playground: in-text link now underlined (`link-in-text-block`); code blocks are keyboard
  focusable (`scrollable-region-focusable`).
- Mock API: `localStorage["driftwise.mock.jobSpeed"]` (1–100) multiplies job wall-clock time. The
  single mock worker is busy with the seeded 2.5-minute wine job, so a launched job would otherwise
  wait ~100 s. Unit-tested in `src/mocks/db.test.ts`.

**Why** — P5-01 acceptance: login, overview, train → promote, predict + feedback, drift report,
settings in mock mode, green in CI with traces on failure.

**Tests / dry run**
- Playwright in `mcr.microsoft.com/playwright:v1.66.1-noble` (`--network host`) against
  `vite --mode mock` on :5391: **74 passed, 0 failed** (45 skipped = the opt-in screenshot spec and
  desktop-only tests on the mobile project). Repeated 3× (workers 4, 2, 2; `--retries=0`): 74/74
  each time, no flakes.
- CI path: `CI=true` with Playwright's own `webServer` (`npm run dev:mock`, `PW_PORT=5392`) inside
  the container: auth + navigation specs 16 passed.
- `npm run lint` 0 · `npm run typecheck` clean · `npm run format:check` clean ·
  `npm run test:coverage` 16 files, **149 passed** (statements 88.24 %, branches 78.30 %,
  functions 83.53 %, lines 89.96 %) · `npm run build` / `build:demo` OK.

**CI** — `.github/workflows/ci.yml` (owned by `platform`) already matches: `npm ci`,
`npx playwright install --with-deps chromium`, `npm run test:e2e` with `CI=true` (config: 2
workers, 2 retries, `github` + `html` reporters, traces retained on failure; the Pixel 7 project
is Chromium too). No change needed.

**Docs** — `frontend/README.md` (testing section rewritten), `docs/frontend.md` (testing table).

---

## P5-03 · Screenshots and demo tour for docs (Task 3)

**What**
- `npm run screenshots` (`frontend/scripts/screenshots.mjs`, cross-platform Node): runs
  `e2e/screenshots.spec.ts` with `SCREENSHOTS=1`, then `scripts/optimize-images.mjs` (sharp
  0.35.6, palette PNG via libimagequant; per-file budget for the hero). Writes exactly
  `docs/assets/screenshots/{page}-{theme}.png` for the 20 required pages × dark/light,
  `overview-mobile-dark.png`, `playground-mobile-dark.png` and `docs/assets/hero-dark.png`
  (1600×1000 @2x = 3200×2000).
- The browser clock is pinned (`page.clock.install`, default `2026-12-18T14:20:00Z`, override
  `SCREENSHOT_CLOCK`) so relative times / greetings / charts are identical between runs.
- `npm run demo:record` (`scripts/demo-tour.mjs`): `e2e/demo-tour.spec.ts` (`DEMO_TOUR=1`) records
  a 1280×800 video with an injected visible cursor — sign in → overview → models → iris detail →
  monitoring → drifted report → playground "drifted sample" + predict → ⌘K → breast-cancer →
  review & promote with a reason → toast. ffmpeg (host `/usr/bin/ffmpeg`, libwebp) speeds it up
  1.55× to ~33 s at 960 px and writes both WebP and GIF, keeping the smaller:
  **`demo.webp` 2.3 MB** (the GIF was 17 MB).
- `docs/assets/README.md` documents regeneration (incl. the Docker variant).
- Small UI fixes made while reviewing the recording: the model-monitoring "Latest check" card
  flashed "No reports yet" while loading (now a skeleton); model-card titles wrap to two lines
  instead of truncating at 1280 px.

**Assets** (committed, after optimisation) — 42 screenshots 2.1 MB total (30–90 KB each; 5.6 MB
before optimisation), `hero-dark.png` 148 KB (budget 900 KB), `demo.webp` 2.3 MB; folder total
≈ 4.5 MB (limit 15 MB). All images opened and reviewed; a blank-image check over every PNG found
none.

**Tests / dry run** — screenshot spec 43 passed; demo tour 1 passed (51.7 s raw video);
`node scripts/demo-tour.mjs --convert-only` and `node scripts/screenshots.mjs --optimize-only` ran
on the host. Full e2e suite 74 passed / 0 failed (`--retries=0`). `npm run lint` 0 ·
`typecheck` clean · `format:check` clean · `test:coverage` 149 passed (statements 88.24 %, branches
78.30 %, functions 83.53 %, lines 89.96 %) · `build` / `build:demo` OK. One coverage run had a
single failing test that did not reproduce in six further runs (3 × `test`, 3 × `test:coverage`);
it looks timing-related under load — see "Known gaps".

**Caveat** — `settings-system-*.png` show the "MinIO console" label; when `platform` lands the
`object_store_console_url` rename, regenerate those two shots (`npm run screenshots -- -g
settings-system`).

---

## Real-backend check (Task 4)

**What** — venv `/home/claude/venvs/e2e` (uv, Python 3.12, `pip install -e "backend[dev]"`);
`driftwise dev --demo --port 8391` in a temp dir (SQLite + local MLflow, in-process worker, seeded),
`npm run dev` with `DRIFTWISE_API_URL=http://127.0.0.1:8391` on :5393, Playwright from the Docker
image. New opt-in spec `frontend/e2e/real-stack.spec.ts` (`E2E_REAL_STACK=1`): sign in through the
real JWT flow → model detail → the most-drifted report → playground predict, plus a sweep over
every route (overview, models + 5 tabs, version, compare, experiments, run, jobs, job, monitoring,
report, playground, datasets, dataset, activity, 5 settings pages) asserting no crash, no
`pageerror` and no ErrorState. Captures in `/tmp/e2e-real/` (overview, model-detail,
drift-report, playground, dark) were reviewed: same quality as mock mode.

**Contract mismatch found and fixed (frontend)** — the real API sends the *prediction* drift as a
categorical distribution: `reference_stats`/`current_stats` are class → proportion maps and the
histogram has `labels`. The UI assumed numeric stats and the drift report **crashed**
(`Cannot read properties of undefined (reading 'toPrecision')`) whenever the model query hadn't
resolved yet. Now: `FeatureDrift` stats are `DriftStats | CategoricalStats` and the histogram has
optional `labels` (`src/lib/api/types.ts`); `isNumericStats()` (`src/lib/domain.ts`) guards the
statistics table; labels come from the payload first. The mock `predictionDrift()` now emits the
same shape as the backend, and a page test renders a categorical card without class names.

**Observations (no change needed)** — `GET /overview` returns 24 hourly traffic points, so the
Predictions KPI shows no "vs previous 24 h" delta against the real API (the mock returns 48); the
UI handles both. Backend access log: 70/70 requests 200 during the visual run.

**Tests** — real-stack spec 2 passed (31 s). Servers stopped afterwards.

---

## Spec deviations

- `FeatureDrift.reference_stats` / `current_stats` are typed `DriftStats | CategoricalStats` and
  `histogram.labels?` was added, matching what the backend actually returns for the prediction
  distribution (SPEC §7.8 doesn't spell out the categorical shape).
- Demo tour is `docs/assets/demo.webp` (allowed alternative): the GIF of the same tour was 17 MB.
- Mock-only `localStorage["driftwise.mock.jobSpeed"]` test hook (no effect outside mock/demo mode).

## Known gaps / next

- `settings-system-{dark,light}.png` show the "MinIO console" label. After `platform`'s
  `object_store_console_url` rename lands, regenerate them:
  `npm run screenshots -- -g settings-system` (then commit the two PNGs).
- One `test:coverage` run showed a single failing unit test that didn't reproduce in six further
  runs (3 × `test`, 3 × `test:coverage`); likely a timing-sensitive page test under CPU load (15 s
  timeout). Worth watching in CI.
- The `docs` workstream can embed `docs/assets/hero-dark.png`, `docs/assets/demo.webp` and any
  `docs/assets/screenshots/*.png` (names listed in `docs/assets/README.md`).
- Remaining minor visual observations: model-detail tabs scroll horizontally on 390 px phones; the
  compare table's base column is narrower than the others.
