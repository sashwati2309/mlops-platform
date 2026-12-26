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

### FD-02 — SECURITY.md matches the hardened code  (2026-12-25)
**What:** Rewrote the *Security model* of `SECURITY.md` from the wording proposed in
[`hardening.md`](hardening.md#proposed-securitymd-wording-for-workstream-platform), checking
each claim in the code: bcrypt cost 12 + SHA-256 pre-hash + dummy check for unknown e-mails
(`services/security.py`); login limiter 5 / 300 s → `429` + `Retry-After`
(`config.py`, `services/ratelimit.py`); HS256-only JWTs with required `exp`/`iat`/`sub` and
`password_changed_at` revocation (`security.decode_access_token`, `api/deps.py`,
`services/users.py`, migration `0002`); API keys as SHA-256 digests re-checked with
`hmac.compare_digest`, owner's current role; RBAC incl. editors managing their own API keys
(`api/routers/*`); the exact public routes (`PUBLIC_ROUTES` in
`tests/integration/test_security_auth.py`); streaming body limits (`BodySizeLimitMiddleware`,
`MAX_REQUEST_MB` 10, `MAX_UPLOAD_MB` 50 + 1); upload rules (`services/datasets.py`: extensions,
1,000,000 rows, 500 columns); API security headers and docs CSP (`SecurityHeadersMiddleware`);
CORS without credentials (`api/app.py`); skops allow-list loading (`core/registry.py`
`load_trusted_sklearn_model`, `SKOPS_TRUSTED_TYPES`); production refusals (`config.py`
`secret_key_problem`, admin password ≥ 8, no `*` CORS); non-root `USER` in the backend and
MLflow Dockerfiles plus `nginx-unprivileged`. Corrected three old claims: uploads were said to be
limited by `DRIFTWISE_MAX_UPLOAD_SIZE` (that is only nginx's cap; the API enforces
`MAX_UPLOAD_MB`), "all containers" run as non-root (only the Driftwise images are guaranteed),
and "user changes" are audited (only user creation is). New sections: *Model artifacts*,
*Known limitations* (token in `localStorage`, Swagger from jsDelivr, 1 s revocation granularity),
*Supply chain*. `/metrics` and `/readyz` are described in the intended wave-3 state (not proxied
by the web container — `fix-platform` is making that change — internal network only).
Updated the matching security table in `docs/architecture.md` §9 and one "MinIO" mention in
`docs/ml-core.md` §9.2.
**Why:** Wave 2 hardened the backend, but `SECURITY.md` still described the pre-hardening state.
**Tests / dry run:** every claim traced to the code paths above (grep/read, listed);
`python3 /tmp/fix-docs-tools/check_links.py .` → 391 links in 47 files, 0 broken (incl. the new
anchors `architecture.md#9-security-model`, `ml-core.md#92-logging-a-training-run`,
`hardening.md#proposed-securitymd-wording-for-workstream-platform`). No Mermaid block changed.
**Docs updated:** `SECURITY.md`, `docs/architecture.md`, `docs/ml-core.md`.
**Next / caveats:** if `fix-platform` keeps `/readyz` on the web port, drop "and `/readyz`" from
SECURITY.md's operator section and `architecture.md` §9 *Network*.

### FD-03 — CHANGELOG `[1.0.0]` completed  (2026-12-25)
**What:** Rebuilt the `[1.0.0]` entry from every handoff log (core, api, web, infra, platform,
e2e, docs, hardening) with *Added*, *Changed*, *Security*, *Performance*, *Removed* and
*Fixed* sections. New in *Added*: CLI, demo seed, migrations `0001`–`0003`, Evidently extra,
worker cancellation/orphan recovery, test suites (500+ backend, 150 frontend, 74 Playwright with
axe), CI matrix incl. PowerShell smoke, benchmarks, generated screenshots and demo tour.
*Changed* gained the `127.0.0.1` API default, MLflow job runner off and slower demo simulator
(platform PL-03), UTF-8/LF files and portable SQLite URLs (P6-03). *Security* summarises the 13
hardening findings plus the dependency floors and route guard tests; *Performance* gives the
measured deltas from `docs/performance.md` / hardening P6-02; *Removed* lists the legacy `src/`,
`requirements.txt`, `data/reference/` and `reports/` (api legacy removal, platform PL-02).
Bugs found and fixed during the build that never shipped (e.g. predict's `source` default, the
seed/scheduler race, the categorical drift crash) are deliberately not listed as *Fixed*.
**Why:** The entry predated wave 2 and omitted security, performance and removals.
**Tests / dry run:** each line traced to a handoff entry; numbers re-checked: 41 paths /
49 operations (`docs/api/openapi.json`), `MLFLOW_ENABLE_JOB_EXECUTION=false` and
`--n 20 --interval 10` (`docker-compose.yml`), `recover_orphans` (`worker/runner.py`), dependency
floors (`backend/pyproject.toml`, hardening P6-01g). Link check → 0 broken.
**Docs updated:** `CHANGELOG.md`.
**Next / caveats:** wave-3 fixes (fix-platform, fix-web) should add their user-visible changes
under `[1.0.0]` (e.g. `/metrics` no longer proxied by the web container, new upload error toasts)
when they land.

### FD-04 — Consolidated `docs/HANDOFF.md`  (2026-12-25)
**What:** Appended one consolidated entry per wave-1/wave-2 workstream (core, api, web, infra,
platform, e2e, docs, hardening) in the log's template (what / why / tests / docs / caveats), each
linking its detailed `docs/handoff/<name>.md`, plus an entry for the wave-2 integration
(`duet/04-platform`, `duet/05-docs-demo`, integrated numbers) and one for wave 3 in progress
(fix-platform, fix-web, fix-docs, review, commercial — planned scope).
**Why:** The coordinator's log only had the Phase 0 entry; the detailed logs lived in eight
separate files.
**Tests / dry run:** every number copied from the corresponding handoff file's final entry;
branch composition checked with `git log polish/04-platform..duet/04-platform` (7 commits) and
`git log duet/04-platform..duet/05-docs-demo` (23 commits); link check → 405 links, 0 broken
(anchors `core.md#spec-deviations`, `hardening.md#spec-deviations` resolved).
**Docs updated:** `docs/HANDOFF.md`.
**Next / caveats:** `docs/RESUME.md` exists only on `wip/resume` (not part of the product
branches), so `HANDOFF.md` does not link it.

### FD-05 — Roadmap statuses and the real PR plan  (2026-12-25)
**What:** `docs/ROADMAP.md`: every task table gained a *Status* column naming the branch/PR the
task lives in (✅ for Phases 0–6, ⬜ for Phase 7); phase headings carry branch, PR, workstream
and status. Cross-phase placements: P5-02 (smoke scripts) and P5-10 (configuration/deployment)
live in PR 4, P5-09 (API reference + OpenAPI) in PR #2. P5-02 notes honestly that the smoke
scripts check health, readiness, login, models and predict, while drift checks are covered by the
closed-loop and e2e tests. New *Wave 3* table (W3-01..W3-10, 🟦 for the fix workstreams and
review, ⬜ for the coordinator's re-verify/push step). The PR plan uses the real branches:
#1–#3 `polish/01-foundation`, `polish/02-backend`, `polish/03-frontend` (open as drafts),
4 `duet/04-platform`, 5 `duet/05-docs-demo`, 6 `duet/06-commercial`, with a *State* column and a
note that `polish/04-platform` is superseded. P5-03/P5-04 and P0-07 wording updated (demo tour
is WebP; ADR 0005 storage).
**Why:** Statuses still showed only Phase 0 as done and the PR plan named branches that no
longer match the integration.
**Tests / dry run:** table structure checked with `/tmp/fix-docs-tools/check_tables.py` (GFM splits cells on every unescaped `|`, even inside code spans): it found the P2-16 row, whose CLI list `api|worker|…` split into 14 cells — now escaped as `\|`;
`git log polish/04-platform..duet/04-platform` confirms PR 4 contains wave-1 infra + platform;
link check → 0 broken (the `use-cases.md` link to `ROADMAP.md#post-v10-backlog-` still resolves).
**Docs updated:** `docs/ROADMAP.md`.
**Next / caveats:** flip W3 rows to ✅ as the wave-3 branches are integrated.

### FD-06 — Accuracy pass with fresh numbers  (2026-12-25)
**What:**
- Measured the integrated tree myself (venv `/home/claude/venvs/fix-docs`, `pip install -e
  "backend[dev]"`; `npm ci` in `frontend/`): backend `pytest -q --cov=driftwise` → **526 passed,
  2 skipped**, total **96.9 %** (5,300 statements / 1,076 branches), 5 min 20 s at load ≈ 15;
  collected 201 core unit + 100 API unit + 227 integration. Frontend `npm run test:coverage` →
  first run **149 passed, 1 failed** (the known load-sensitive `models.test.tsx` create-model
  test, load average 15), second run **150 passed**, statements 88.25 %, branches 78.32 %,
  functions 83.53 %, lines 89.96 %. Playwright not re-run here (74 passed per the e2e handoff).
- `docs/testing.md`: §2 table re-dated 2026-12-25 with the numbers above (Postgres 325 passed
  from hardening; e2e 74 from e2e), a note on the flaky test, the CI matrix (3.11/SQLite,
  3.12/SQLite, 3.12/Postgres, `--cov-fail-under=85`), the layer table (route guards, trust
  boundary, aggregates, 10 Playwright specs with axe), three new notable tests, `PW_BASE_URL` +
  the real-stack spec for e2e against a running stack, `npm run screenshots`, the CI Mermaid
  diagram (database matrix, `smoke.ps1`), and the example `Tests:` section.
- README: "more than 700 automated tests", testing table with "500+" backend (exact numbers stay
  in `testing.md`), 150 frontend, 74 e2e; a service table (console :3000, Swagger :8000/api/docs,
  MLflow :5000, RustFS console :9001/rustfs/console/ with `driftwise` / `driftwise-dev-password`),
  smoke/stop commands; the scripts path for a seeded no-Docker start (`make dev` + `driftwise seed
  --demo`, since `make dev-demo` is not on `wip/fix-platform` yet — only `314032d fix(api): parse
  dataset uploads off the event loop` was committed there when checked); security highlights in
  the feature grid; the license line no longer promises `docs/commercial/` ("not chosen yet").
- Showcase kit: 411/144/550+ → 500+ backend, 150 frontend, 74 Playwright, 700+ total; a
  *Security review* row in `project-summary.md` and a line in the interview numbers.
**Why:** The docs quoted wave-1 numbers (411 / 144) and an e2e "smoke spec" that no longer exists.
**Tests / dry run:**
- README no-Docker block: `driftwise dev --demo --port 8797` in an empty temp dir → `/readyz`
  ready after ~24 s (seed included), banner as documented, `/api/docs` 200;
  `scripts/smoke.sh --base-url http://127.0.0.1:8797` → 6/6 passed; server stopped, temp dir
  removed.
- Service URLs: `docker compose -p fixdocs-check --profile demo config --format json` → ports
  127.0.0.1:8000, 5000, 9000, 9001, 3000→8080; `DRIFTWISE_OBJECT_STORE_CONSOLE_URL` =
  `http://localhost:9001/rustfs/console/`, RustFS access key `driftwise` (secret from
  `.env.example`). `make clean` asks first (Makefile help text).
- `node /tmp/fix-docs-tools/check-mermaid.mjs $(git ls-files '*.md')` → 15/15 blocks parse
  (self-test: a malformed block fails). Link check → 0 broken; table check → 0 bad rows.
**Docs updated:** `README.md`, `docs/testing.md`, `docs/showcase/{interview-talking-points,linkedin-post,resume-bullets,project-summary}.md`.
**Next / caveats:** when `fix-platform` lands `make dev-demo`, replace the `make dev` + seed
sentence in the README and `docs/setup-guide.md` §7.1; when `fix-web` fixes the flaky test,
drop the note in `docs/testing.md` §2.

### FD-07 — Link check, docs index completeness, Windows notes  (2026-12-25)
**What:** Ran the strict link checker over all Markdown (0 broken throughout this branch; every
commit was checked). A reachability check of `docs/**/*.md` against `docs/README.md` found five
unlinked documents: `performance.md` (now in *Reference*, and in the README docs matrix) and the
wave-2/3 handoffs `platform`, `e2e`, `hardening`, `fix-docs` (now listed by wave). The *Images*
paragraph names `npm run screenshots` / `npm run demo:record` and links `assets/README.md`.
`docs/setup-guide.md` gained §7.5 *Windows notes* from the text the hardening workstream proposed
for P6-03 (PowerShell env vars, forward-slash SQLite URLs, UTF-8/LF output, Excel CSV UTF-8
uploads, client paths), which the roadmap's P6-03 acceptance criterion ("documented in setup
guide") required.
**Why:** Task 7 (0 broken links) and discoverability of every document.
**Tests / dry run:** `python3 /tmp/fix-docs-tools/check_links.py .` → 0 broken (counts in the
final summary below); docs-index reachability script → every `docs/**/*.md` linked;
`check_tables.py` → 0 bad rows in the touched files; claims in §7.5 checked against
hardening P6-03 (`to_csv(..., lineterminator="\n")`, `export-openapi` with `newline="\n"`,
`upload_basename()` via `PureWindowsPath`, `utf-8-sig` reads) and `ci.yml` (`smoke.ps1` in
compose-smoke).
**Docs updated:** `docs/README.md`, `README.md`, `docs/setup-guide.md`.
**Next / caveats:** if `fix-platform` renames `docs/adr/0005-postgres-and-minio.md` (rather than
only retitling it), update the links in `docs/README.md` and `docs/architecture.md`.

### FD-08 — User guide reflects the hardened behaviour  (2026-12-25)
**What:** `docs/user-guide.md` now tells users what they will meet after hardening: sign-in pauses
after five wrong passwords for an email within five minutes, a password change signs the user
out everywhere, and uploads must be CSV text (`.csv`/`.txt`/no extension, ≤ 1,000,000 rows,
≤ 500 columns, 50 MB default via `DRIFTWISE_MAX_UPLOAD_MB`).
**Why:** These are user-visible changes from P6-01 that the guide did not mention.
**Tests / dry run:** values checked in `config.py` (`login_max_attempts` 5,
`login_window_seconds` 300, `max_upload_mb` 50) and `services/datasets.py`
(`ALLOWED_EXTENSIONS`, `MAX_ROWS`, `MAX_COLUMNS`); link check → 0 broken.
**Docs updated:** `docs/user-guide.md`.
**Next / caveats:** Settings → System links to Prometheus metrics; once `fix-platform` stops
proxying `/metrics` on the web port that link only works where the API port is reachable —
`fix-web` / `fix-platform` should decide whether to keep it (then adjust this guide's Settings
table).

## Spec deviations
None (documentation only).

## Summary for the coordinator
- Commits (one per task, `docs: …`): FD-01 demo.webp · FD-02 SECURITY.md · FD-03 CHANGELOG ·
  FD-04 HANDOFF consolidation · FD-05 ROADMAP · FD-06 fresh numbers/URLs · FD-07 link check,
  index, Windows notes · FD-08 user guide.
- Final checks on the branch tip: strict link check 414 links/images/anchors in 47 files,
  **0 broken**; 15/15 Mermaid blocks parse; 0 malformed table rows in owned files (two
  pre-existing ones remain in files I do not own: `docs/design/SPEC.md:423`,
  `docs/handoff/hardening.md:103` — unescaped `|` inside code spans in a table).
- Measured: backend 526 passed / 2 skipped, 96.9 %; frontend 150 passed (lines 89.96 %) on the
  second run — the first run hit the known `models.test.tsx` flake under load 15.
- Follow-ups when other wave-3 branches land: `make dev-demo` (README no-Docker paragraph,
  `setup-guide.md` §7.1); `/readyz` wording if it stays proxied; Settings → System metrics link
  (`user-guide.md`); `testing.md` §2 flaky-test note and §8 integration-marker sentence
  (`wip/fix-platform` `f901bc8` marks every integration module); CHANGELOG lines for wave-3
  user-visible changes; ROADMAP W3 rows → ✅; a HANDOFF entry per wave-3 workstream.
