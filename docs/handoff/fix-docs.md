# Handoff log — workstream `fix-docs` (wave 3: docs consolidation)

Branch `wip/fix-docs`, based on the fully integrated product (`duet/05-docs-demo` @ `e3bf2f3`:
all wave-1 and wave-2 work). Owns `README.md`, `SECURITY.md`, `CHANGELOG.md`,
`docs/HANDOFF.md`, `docs/ROADMAP.md` (consolidation is this workstream's job in wave 3),
`docs/README.md`, the user-facing guides (`setup-guide`, `user-guide`, `use-cases`,
`architecture`, `testing`, `glossary`, `api`, `ml-core`) and `docs/showcase/`.

**Verification tools (not committed, in `/tmp/fix-docs-tools/`):**
- `check_links.py <root>` — every relative link, image (`![]()`, `<img src>`, `<source srcset>`),
  reference definition and `#anchor` in every Markdown file outside `node_modules`/`.git`, using
  GitHub's heading-slug rules and explicit `<a id>` anchors. Unlike the wave-2 version it has **no
  allow-list of expected-missing files**: every target must exist. Self-test on a crafted file
  reported all 5 planted breakages (missing anchor, image, `<img>`, `srcset`, linked file).
- `check-mermaid.mjs` — the wave-2 docs tool (`mermaid@11` `mermaid.parse` under jsdom).

---

### FD-01 — Demo asset is `docs/assets/demo.webp`  (2026-12-25)
**What:** The README hero now renders `docs/assets/demo.webp` in an `<img>` (GitHub renders
animated WebP), with alt text that describes what the tour actually shows (it was written for a
drift → retrain → recovery GIF that was never recorded). `docs/README.md` and `docs/testing.md`
name the WebP tour and how it is produced (`npm run demo:record`, see `docs/assets/README.md`).
`docs/showcase/linkedin-post.md` points at `demo.webp` and explains how to export the raw
recording (`frontend/test-results/demo-tour.webm`) as an MP4 for LinkedIn, which plays video
reliably but not animated WebP.
**Why:** Every `demo.gif` reference was a broken image: the e2e workstream kept the 2.3 MB WebP
and dropped the 17 MB GIF.
**Tests / dry run:** `grep -rn 'demo\.gif'` over the owned files → none left (only history in
`docs/handoff/docs.md`); `python3 /tmp/fix-docs-tools/check_links.py .` → 387 links checked in
46 files, **0 broken** (no expected-missing allow-list any more, so the README hero, `hero-dark.png`
and all 12 gallery screenshots are verified to exist). The ffmpeg command uses the recording path
from `frontend/e2e/demo-tour.spec.ts` and `outputDir` in `frontend/playwright.config.ts`.
**Docs updated:** `README.md`, `docs/README.md`, `docs/testing.md`, `docs/showcase/linkedin-post.md`.
**Next / caveats:** none.
