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

### W4-19 — Accuracy pass over the README, guides, policies and showcase  (2026-12-25)
**What:**
- **Numbers** everywhere (README testing table and "nearly 1,000 automated tests", testing guide
  §2 and §9, CHANGELOG, showcase kit): 629 / 2 skipped / 97 %, 241 in 25 files / 91 % lines,
  118 e2e, Postgres subset 153; 42 REST paths (51 operations); codebase size re-counted
  (`git ls-files` of `backend/src/*.py` ≈ 13.3k lines, `frontend/src/*.ts(x)` ≈ 26k lines).
- **`make dev-demo`** (+ `.\scripts\dev.ps1 dev-demo`) in the README no-Docker section, setup
  guide (mode table, §7.1 rewritten, cheat sheet), user guide intro and CONTRIBUTING; manual
  installs use `-c requirements-dev.lock` like `backend/README.md`.
- **Internal-only `/readyz` and `/metrics`:** setup guide (smoke description, `curl` example now
  on `:8000`, service table), `docs/api.md` §3 note, `architecture.md` container diagram node and
  the user guide's Settings → System row (the metrics link works in dev mode, `404` behind the web
  container). Testing guide: smoke reads readiness from `/api/v1/system/health`.
- **413 troubleshooting** → raise `DRIFTWISE_MAX_UPLOAD_MB` (nginx follows it).
- **SECURITY.md:** password changes (self-service, admin, CLI), session-only routes for API keys,
  unauthenticated routes vs what the web port exposes, nginx body limit derived from
  `DRIFTWISE_MAX_UPLOAD_MB`, upload/predict validation, path-free job logs, the fix-platform
  forwarded-IP wording (`DRIFTWISE_FORWARDED_ALLOW_IPS`, `DRIFTWISE_TRUSTED_PROXIES`, never `*`),
  SRI-pinned docs assets, supply chain (lock files, CI audits, the one Pillow ignore).
- **testing.md:** marker commands (`-m integration` / `-m "not integration"` partition the suite,
  the conftest hook and its guard test), the flaky-test note dropped, layer table and notable
  tests (promotion race, guardrail case, `/healthz` during uploads, proxy IPs), CI diagram and
  table gain the `security` job and the production-bundle check.
- **CONTRIBUTING:** CI job list incl. `security` (and the rule for ignoring an advisory),
  `make dev-demo`, a unit-only test command, a *Dependencies* note on the lock files.
- **User guide:** change password (Profile), admin reset and `driftwise reset-password`,
  guardrails in the gate table and the policy table, the version page's gate verdict and
  Promotion card, rollback toggling, create model from an upload with the target picker and
  ignored columns (and the trainable-reference rules), current reference and schedule in the
  model header, overview schedule and autopilot badge, dataset delete and `reference.changed`,
  duplicate headers, `schema_error` detail keys, session-only routes for keys, label matching,
  path-free job logs and enqueue-time hyperparameter checks, viewer notes; tutorial step 5 now
  expects the retrain on a fresh demo (R-16) and step 6 mentions `guardrail_failed`.
- **README:** guardrails in *Why* and the feature grid, models from uploads, password management,
  internal-only probes, locked dependencies and CI audits; a note that the screenshots and tour
  come from the built-in demo data (three-model mock story vs two models in `make demo`); no
  "open source" claim about Driftwise (the only "open-source" words describe other tools).
- **Also:** `ml-core.md` §8 (guardrails, six reason codes, `core/metrics.py`), glossary
  (*Guardrail metrics*, gate codes, policy), `use-cases.md` (models from uploads in the console),
  `docs/README.md` (wave-3/4 handoffs listed), showcase (guardrail design decision and interview
  answer, security answer, review numbers, `#OpenSource` dropped from the LinkedIn draft plus tips
  on "demo data" captions and not claiming open source before a licence exists).
**Why:** The doc follow-ups listed in the fix-platform, fix-web, fix-docs, w4-backend and w4-web
handoffs, review findings R-01 (docs), R-07 (docs), R-16 (docs), R-25, R-26 (docs), R-36.
**Tests / dry run:** every new claim checked in code or config: `Makefile`/`dev.ps1` `dev-demo`,
`scripts/smoke.sh` (`/api/v1/system/health`), `frontend/vite.config.ts` (dev proxy still forwards
`/readyz`, `/metrics`), `pages/settings/system.tsx` (`/metrics` link), `a11y.spec.ts` (15 app
pages + sign-in = 16), `frontend/e2e/` (11 core specs + 3 opt-in), UI strings (`Change password`,
`Reset password`, `Generate`, `Your uploads`, `Target column`, `Guardrail metrics`,
`Allowed regression`, `Autopilot on/off/· n of m`, the viewer note "sending predictions needs the
Editor role"), `core/promotion.py` (order of checks, defaults `log_loss`/`roc_auc_ovr`, 0.05),
`services/datasets.py` (20 rows, 2 per class), `test_security_auth.py` `PUBLIC_ROUTES`, the
`--ignore-vuln` in `ci.yml`. `grep` for stale numbers (`526`, `150`, `74`, `500+`, `700+`,
`41 paths`, `49 operations`, "five decision codes") outside handoff logs → none.
`check_links.py .` → 0 broken; `check_tables.py` over every touched file → 0 bad rows;
`check-mermaid.mjs $(git ls-files '*.md')` → 15/15 blocks parse (changed: `architecture.md`
container diagram, `testing.md` CI diagram; self-test `bad.md` still fails as it should).
**Docs updated:** `README.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md` (two wording
fixes), `docs/README.md`, `docs/api.md`, `docs/architecture.md`, `docs/glossary.md`,
`docs/ml-core.md`, `docs/setup-guide.md`, `docs/testing.md`, `docs/use-cases.md`,
`docs/user-guide.md`, `docs/showcase/*`.
**Next / caveats:** `make setup` / `scripts/dev.sh setup` / `dev.ps1 setup` still install
`backend[dev]` without the lock file (scripts are not docs; worth a one-line change by a platform
workstream). `docs/api.md` was reviewed only for the `/readyz`/`/metrics` note (w4-backend
updated the rest).

### W4-17 — HANDOFF entries for waves 3 and 4; roadmap statuses  (2026-12-25)
**What:** `docs/HANDOFF.md`: the "Wave 3 — in progress" entry is replaced by a section
*Consolidated workstream entries (waves 3 and 4)* with one entry per workstream (fix-platform
W3-01..04, fix-web W3-05..07, fix-docs W3-08, review W3-09, w4-backend W4-01..08, w4-web
W4-09..15, w4-docs W4-16..19), each linking its detailed handoff file. `docs/ROADMAP.md`: W3-01..09
→ ✅ PR 5, W3-10 moved to the new W4-20 (coordinator: re-verify, push to a new branch, open draft
PRs 4 and 5, ⬜); a *Wave 4 — Review fixes* table W4-01..W4-20 with the review IDs each task
fixed; Phase 7 stays ⬜; the PR table names `duet/04-platform`, `duet/05-docs-demo` (now including
waves 3 and 4) and `duet/06-commercial` (not started).
**Why:** The coordinator consolidates per wave; fix-docs left "flip W3 rows" and "one HANDOFF
entry per wave-3 workstream" as follow-ups.
**Tests / dry run:** workstream composition from `git log --format='%h %s' e3bf2f3..duet/05-docs-demo`
(47 commits: fix-platform 9, fix-web 8, fix-docs 9, review 1, w4-backend 12, w4-web 8); every
number copied from the final entry of the corresponding handoff file; review severities counted
from its table (1 blocker, 10 major, 15 minor, 13 polish); link check 0 broken (incl.
`review.md#resolution-2026-12-25` and `w4-backend.md#spec-deviations`); table check 0 bad rows.
**Docs updated:** `docs/HANDOFF.md`, `docs/ROADMAP.md`.
**Next / caveats:** the coordinator flips W4-20 after pushing.

---

## Final checks (branch tip)

- `python3 /tmp/fix-docs-tools/check_links.py .` → 0 broken (counts in the commit bodies).
- `python3 /tmp/fix-docs-tools/check_tables.py` over every file this workstream touched → 0 bad
  rows.
- `node /tmp/fix-docs-tools/check-mermaid.mjs $(git ls-files '*.md')` → 15/15 blocks parse.
- No test suite was run here (the coordinator was running them on the same commit); the numbers
  are the coordinator's.

## Spec deviations

None (documentation only).

## Summary for the coordinator

| Task | Commit subject |
|---|---|
| W4-16 | docs(changelog): add the wave-3 and wave-4 changes to 1.0.0 |
| W4-18 | docs(review): record the resolution of every review finding |
| W4-19 | docs: refresh guides, policies and showcase for waves 3 and 4 |
| W4-17 | docs: consolidate the wave-3/4 handoffs and roadmap statuses |

Open items for the owner or later workstreams:
- **R-01** choose a licence (then add `LICENSE`, `license` in `backend/pyproject.toml` and
  `frontend/package.json`, and update the README licence line); **R-02** commit authorship.
- **R-24** models cannot be archived or deleted yet.
- `make setup` installs the backend without `requirements-dev.lock`.
- If the coordinator's re-verification produces different numbers, update README (testing table,
  "nearly 1,000"), `docs/testing.md` §2/§9, CHANGELOG *Tests*, the showcase kit and the review's
  R-25 row.
