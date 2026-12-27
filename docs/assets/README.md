# Documentation assets

Everything in this folder is **generated** from the web console in mock mode — don't edit the
images by hand; regenerate them.

> **Captured in mock demo mode.** The screenshots and the tour show the console running on its
> in-browser mock API (`npm run dev:mock`): three seeded models (iris, breast-cancer screening and
> wine cultivars) with a scripted 14-day history. The mock follows the backend's API contract and
> event semantics, but `make demo` seeds a smaller real dataset (two models), so names, numbers and
> times differ there. Captions that reuse these images should say "mock data".

| File                                                                 | What                                                                                                                                   | Size                     |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ |
| `hero-dark.png`                                                      | Overview page, dark theme, 1600×1000 at 2× (3200×2000) — README hero                                                                   | ≈ 150 KB (budget 900 KB) |
| `demo.webp`                                                          | ~33 s animated tour: sign in → overview → model detail → drift report → playground prediction → promote a challenger (960×600, 12 fps) | ≈ 2.0 MB                 |
| `screenshots/{page}-{theme}.png`                                     | 20 pages × `dark`/`light` at 1440×900                                                                                                  | 30–90 KB each            |
| `screenshots/overview-mobile-dark.png`, `playground-mobile-dark.png` | Phone layout, 390×844 at 2×                                                                                                            | ≈ 100 KB                 |
| `screenshots/v11/{name}-{theme}.png`                                 | 1.1 user guide: 12 features × `dark`/`light` at 1440×900 (see below)                                                                   | 35–70 KB each            |

Pages: `login`, `overview`, `models`, `model-detail`, `model-versions`, `version-detail`, `compare`,
`experiments`, `run-detail`, `jobs`, `job-detail`, `monitoring`, `drift-report`, `playground`,
`datasets`, `dataset-detail`, `activity`, `settings-api-keys`, `settings-system`,
`command-palette`.

1.1 user guide (`screenshots/v11/`): `map` (system map), `live` (Live page), `connect` (Connect
page), `ai-settings` (Settings → AI with Claude filled in and a passed connection test),
`assistant` (assistant panel with a streamed demo answer and "Data used"), `insights` (overview
with AI insight notes), `accuracy` (model monitoring: live accuracy card and threshold), `lineage`
(version v4's lineage boxes), `tuning` (a finished "Try all algorithms" job with its leaderboard),
`demo-story` (the Simulate drift steps panel once the story is complete), `notebooks` ("Open in
notebook" dialog on a model) and `shadow` (a running shadow test with its live numbers). Parts that
are off by default (Insights, AI assistant, Notebooks) are switched on in the mock under Settings →
Features before the capture, the AI service is connected through the mock's `PUT /ai/settings`
(demo answers; no service is called) and the mock is given a JupyterLab address — nothing in the
app's defaults changes. Those shots then move inside the app instead of reloading, because the
mock's state lives in the page. Refresh just this set with `npm run screenshots -- -g v11/`.

## Regenerate

From `frontend/` (Playwright starts the mock-mode dev server itself):

```bash
npx playwright install chromium     # once
npm run screenshots                 # capture every screenshot + hero, then optimise in place
npm run demo:record                 # record the tour and convert it (needs ffmpeg with libwebp)
```

- `npm run screenshots` runs `e2e/screenshots.spec.ts` with `SCREENSHOTS=1`, then
  `scripts/optimize-images.mjs --changed` re-encodes the PNGs it wrote (those git reports as
  modified or new here) as quantised palette PNGs with [sharp](https://sharp.pixelplumbing.com/)
  (≈ 60 % smaller; `hero-dark.png` is re-encoded with fewer colours until it fits its 900 KB
  budget). Extra arguments go to Playwright, so one page can be refreshed without touching the
  rest: `npm run screenshots -- -g settings-system`. `npm run screenshots -- --optimize-only`
  only optimises (again just the changed files); add `--all` to re-optimise every image.
- `npm run demo:record` runs `e2e/demo-tour.spec.ts` with `DEMO_TOUR=1` (1280×800 video with a
  visible cursor), then `scripts/demo-tour.mjs` converts it with ffmpeg — sped up 1.55×, 960 px
  wide — to both an animated WebP and a GIF and keeps the smaller one (the WebP: ~2.0 MB vs
  ~17 MB for the GIF). `npm run demo:record -- --convert-only` reuses the last recording.
  Set `FFMPEG=/path/to/ffmpeg` if it isn't on `PATH`.
- The browser clock is pinned to `2026-12-18T14:20:00Z` (override with `SCREENSHOT_CLOCK`), so
  relative times, greetings and charts are identical between runs and regenerated files diff
  cleanly. The mock data are deterministic.
- No local browser? Run Playwright from the official image against a server on the host:

  ```bash
  npm run dev:mock -- --host 0.0.0.0 --port 5173 &
  docker run --rm --network host --ipc=host -e PW_BASE_URL=http://localhost:5173 -e SCREENSHOTS=1 \
    -v "$PWD":/work -v "$PWD/../docs":/docs -w /work \
    mcr.microsoft.com/playwright:v1.66.1-noble npx playwright test e2e/screenshots.spec.ts --project=chromium
  npm run screenshots -- --optimize-only   # optimises the files the container just wrote
  ```

  (`/work/../docs` resolves to the mounted `/docs`. Keep the dev server on port 5173: the Connect
  page and the `v11/connect` shot print the address the console runs at. Use `DEMO_TOUR=1` and
  `e2e/demo-tour.spec.ts` for the tour, then `npm run demo:record -- --convert-only`.)

For visual QA there is also a review set with full-page captures and extra states (dialogs, tabs,
404, phone drawer) that is written outside the repo:
`SCREENSHOTS=1 SCREENSHOT_SET=review SCREENSHOT_DIR=/tmp/shots npx playwright test e2e/screenshots.spec.ts --project=chromium`.

`.gitattributes` marks `*.png`, `*.gif` and `*.webp` as binary.
