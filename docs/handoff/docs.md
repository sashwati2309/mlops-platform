# Handoff log — workstream `docs` (Phase 5 documentation)

Branch `wip/docs`. Owns `README.md`, `docs/setup-guide.md`, `docs/user-guide.md`,
`docs/use-cases.md`, `docs/architecture.md`, `docs/testing.md`, `docs/glossary.md`,
`docs/README.md`, `docs/showcase/` and `docs/assets/logo.svg`. Task IDs refer to
[`docs/ROADMAP.md`](../ROADMAP.md) Phase 5.

**Environment for every entry:** Python 3.12 venv at `/home/claude/venvs/docs`
(`uv pip install -e "backend[dev]"`), Node 22 / npm 10, PowerShell 7.7, Docker not used (the
platform workstream runs the stack). Dry runs of the no-Docker path used a throw-away directory
(`/tmp/docs-devrun`) and port 8791 so nothing touched the repository or other agents' ports.

**Naming.** The docs are written against the platform workstream's object-store rename
(RustFS default; compose services `objectstore` / `objectstore-init`; variables
`DRIFTWISE_OBJECT_STORE_*`, console at `http://localhost:9001/rustfs/console/`), which is not
merged into this branch yet. Screenshots, the hero image and the demo GIF are referenced at the
paths the e2e workstream produces (`docs/assets/screenshots/{page}-{theme}.png`,
`docs/assets/hero-dark.png`, `docs/assets/demo.gif`); they are missing in this worktree by design.

**Tools used for verification (not committed):**
- `/tmp/docs-tools/check_links.py` — every relative link, image and `#anchor` in every Markdown
  file, with GitHub's heading-slug rules and explicit `<a id>` anchors.
- `/tmp/docs-tools/check-mermaid.mjs` — parses every ```` ```mermaid ```` block with
  `mermaid@11` (`mermaid.parse`) under jsdom; verified to reject malformed flowchart and sequence
  blocks. The mermaid-cli headless browser cannot run here, so this is a syntax check, not a render.

---
### P5-05 — Setup guide (`docs/setup-guide.md`)  (2026-12-20)
**What:** Per-OS prerequisites with versions and the built-in `doctor` check; Docker setup for
Windows (Docker Desktop + WSL 2, `.wslconfig` memory, line endings via `.gitattributes`,
execution policy, PowerShell 5.1/7, no `make`), macOS (Apple Silicon, AirPlay Receiver on port
5000, memory) and Linux (Engine + Compose v2.24+, docker group); first run with demo data (what
starts, in which order, what the seed creates); no-Docker mode via scripts and by hand (incl.
seeding demo data next to `make dev`, `driftwise dev` options, console proxy, mock mode, where
state lives); verifying with the smoke scripts; service URLs and default credentials and how to
change them; stop/reset/upgrade; a troubleshooting section grouped by ports, Docker/WSL, start-up
/MLflow/storage, browser, and legacy checkouts (links `deployment.md#legacy-troubleshooting`);
a command cheat sheet.
**Why:** ROADMAP P5-05 and the owner's request for "a proper guide to set up and use it".
**Tests / dry run:**
- `make help`, `make -n demo` (→ `./scripts/dev.sh demo`), `scripts/dev.sh help`,
  `pwsh -NoProfile -File scripts/dev.ps1 help` → output matches the documented commands.
- `driftwise --help` and `--help` of `dev`, `seed`, `simulate`, `drift`, `train`, `promote`,
  `create-user`, `worker`, `api` → options documented as printed (`dev` binds `127.0.0.1` by default).
- No-Docker path end to end in `/tmp/docs-devrun`: `driftwise dev --port 8791` (background) →
  banner as documented, `/healthz` 200 → `driftwise seed --demo` in the same directory while the
  server runs → finished in 17.7 s (20.5 s wall) → login (admin and viewer) → `GET /models`:
  iris-classifier `drifting` (champion v3, 3 versions), breast-cancer-screening `warning`
  (champion v2, 3 versions) → predict with a bearer token and with a fresh API key → feedback →
  `POST /models/iris-classifier/drift/check` → job succeeded with `dataset_drift=true` and queued
  drift retrain job 37 (succeeded) → viewer promote → `403 forbidden` → `/system/health` healthy
  (worker up), `/readyz` ready → server stopped cleanly.
- `scripts/smoke.sh --base-url http://127.0.0.1:8791` → 6/6 passed;
  `pwsh -File scripts/smoke.ps1 -BaseUrl http://127.0.0.1:8791` → 6/6 passed (documents that the
  smoke test also works against the no-Docker API).
- Console against the dev API: `DRIFTWISE_API_URL=http://127.0.0.1:8793 npx vite --port 5199` →
  `/api/v1/system/info` proxied (200 JSON), deep link `/models/iris-classifier` 200; mock mode
  (`vite --mode mock`) serves the app and `/mockServiceWorker.js` (200).
- Link and anchor check → 0 broken (screenshot assets expected missing).
**Docs updated:** `docs/setup-guide.md`, this file.
**Next / caveats:**
- The Docker path itself was documented from the Makefile, `scripts/dev.*`, compose and the
  infra/platform handoffs, not run here (the platform workstream runs the stack).
- `scripts/dev.sh dev` starts an empty workspace; the guide documents seeding with
  `backend/.venv/bin/driftwise seed --demo` from the repository root.
- Double-check after the platform merge: object-store variable names, the RustFS console URL and
  credentials, and the `objectstore-init` re-run command.
