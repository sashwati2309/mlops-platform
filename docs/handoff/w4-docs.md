# Handoff log — workstream `w4-docs` (wave 4: docs for waves 3 and 4)

Branch `wip/w4-docs`, based on the fully integrated product after waves 1–4
(`duet/05-docs-demo` @ `fe28fad`). Documentation only: `CHANGELOG.md`, `README.md`,
`SECURITY.md`, `CONTRIBUTING.md`, `docs/HANDOFF.md`, `docs/ROADMAP.md`, the resolution section of
`docs/handoff/review.md` (append-only), the user-facing guides and `docs/showcase/`.

**Numbers used everywhere** (from the coordinator's re-verification run of this commit, which
was running in parallel; not re-run here, as instructed): backend **629 passed, 2 skipped,
97 %** coverage; frontend unit **241 tests in 25 files, 91 % lines**; Playwright **118** e2e tests
(axe on 16 pages in both themes, a console-clean sweep over 29 routes); Postgres subset **153
passed** (w4-backend).

**Verification tools** (reused from fix-docs, not committed, in `/tmp/fix-docs-tools/`):
`check_links.py` (every relative link, image and anchor; no allow-list), `check_tables.py`
(GFM cell counts), `check-mermaid.mjs` (`mermaid.parse` under jsdom).

---

### W4-16 — CHANGELOG `[1.0.0]` gains the wave-3 and wave-4 changes  (2026-12-25)
**What:** Folded every user-visible change from fix-platform, fix-web, w4-backend and w4-web into
the existing sections: *Added* (password management, guardrail metrics, dataset lifecycle and
models from uploads, `reset-password` and `--forwarded-allow-ips` in the CLI, migration `0004`,
console copy and chart changes, `make dev-demo`, new test numbers, the CI security job, 42 paths /
51 operations), *Changed* (`/readyz` and `/metrics` off the public port, derived nginx body limit
and `max_upload_mb`, hardening settings reach containers, rolling-window traffic and null
latency, alias-derived status with serialised promotions, locked dependencies, lean production
bundle 13 MB → 2.6 MB, seed timeline), *Security* (session-only routes, real client IPs, the
validation fixes, SRI-pinned docs assets, CI audits), *Performance* (off-loop upload parsing
3.9 s → 65 ms, `percentile_cont`).
**Why:** The wave-3/4 handoffs listed these lines for the docs workstream. Following fix-docs'
rule, changes are described as properties of 1.0.0 rather than as fixes of bugs that never
shipped.
**Tests / dry run:** each line traced to a handoff entry and spot-checked in the code (42 paths /
51 operations counted in `docs/api/openapi.json`; `0004_policy_guardrails.py`; `reset-password`
in `cli.py`; the `security` job in `ci.yml`; `guardrail_failed` in `core/promotion.py`); link
check 0 broken; table check 0 bad rows.
**Docs updated:** `CHANGELOG.md`.
**Next / caveats:** none.

### W4-18 — Resolution of the review findings  (2026-12-25)
**What:** Appended *Resolution (2026-12-25)* to `docs/handoff/review.md`: a table of all 39
findings with status, how each was resolved and the commit(s) on the integrated branch.
36 fixed, 2 partly fixed (R-01 licence choice, R-24 model archiving), 1 owner decision (R-02).
**Why:** The coordinator asked for a verifiable record of what became of every finding.
**Tests / dry run:** every status checked in the code, not only in the handoffs: `ls LICENSE*`
(none), the login footer (`Self-hosted`), `git log --format='%an' fe28fad | sort | uniq -c`
(111 Claude, 1 Saswati), `RegistryClient.model_lock` and its use in `services/models.py`,
`_encode_one` (names first), `MIN_REFERENCE_ROWS = 20` / `MIN_ROWS_PER_CLASS = 2`,
`MAX_FEATURE_MAGNITUDE`, `duplicate_columns`, `StrictStr | StrictInt`, `invalid_filter` and
`invalid_params` (`validate_hyperparams` via `POST /jobs`), path-free job logs
(`worker/context.py`), `percentile_cont`, `ignored_columns`, `reference.changed` /
`dataset.deleted` / `user.password_changed`, SRI in `api/docs.py`, no `LOWER_IS_BETTER` left,
`_final_scheduled_check`, the requirements locks; frontend: `IS_MOCK`-gated sidebar note,
`autopilotStatus()`, theme default `"system"`, `hydrateFallbackElement`, `connectNulls={false}`,
`scale="time"`, `backLinkFor`, `useApiKeys(can(...))`, viewer note in the playground, chart top
margins, `check-dist.mjs` in the build scripts, `sourcemap: mockMode`. Commit hashes taken from
`git log --oneline e3bf2f3..duet/05-docs-demo`. `check_tables.py` → 0 bad rows (the R-02 command
keeps its `\|` escapes).
**Docs updated:** `docs/handoff/review.md` (append-only section).
**Next / caveats:** R-01 and R-02 need the owner; R-24 (archive models) is open for a later
release.
