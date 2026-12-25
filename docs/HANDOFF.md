# Handoff log

One entry per task, newest at the bottom. Each entry says what changed, how it was tested,
and what the next person needs to know. Task IDs refer to [`ROADMAP.md`](ROADMAP.md).

Template:

```markdown
### <ID> — <title>  (<date>, branch `<branch>`)
**What:** ...
**Why:** ...
**Tests / dry run:** commands run and results
**Docs updated:** ...
**Next / caveats:** ...
```

---

### P0-01..P0-07 — Research, spec, roadmap, foundation  (2026-12-20, branch `polish/01-foundation`)
**What:** Audited the legacy code, researched comparable products, defined the product (Driftwise),
wrote the technical spec and API contract, the roadmap, ADRs 0001–0006 and repo hygiene files.
**Why:** Parallel workstreams (core, API, UI, platform) need one shared contract to build against.
**Tests / dry run:** Docs-only change. Markdown checked for broken relative links; Mermaid blocks
validated by rendering syntax review. Legacy code untouched, so existing behaviour is unchanged.
**Docs updated:** `docs/research.md`, `docs/design/SPEC.md`, `docs/ROADMAP.md`, `docs/adr/*`, this file.
**Next / caveats:** Legacy `src/` and `docker/` stay until PR 2 / PR 4 replace them.

### P4-01..P4-08 — Platform, one-command setup and CI  (2026-12-25, branch `release/04-platform`)
**What:** Docker images, the compose stack, `make demo` / `scripts/dev.*`, smoke tests, CI and the
release workflow (`polish/04-platform`), followed by the second wave from `wip/platform`: RustFS
instead of MinIO as the default object store, removal of the last legacy files, fixes found by
running the real stack, and CI aligned with the integrated project. Details per task:
[`handoff/infra.md`](handoff/infra.md) and [`handoff/platform.md`](handoff/platform.md).
**Why:** One command has to take a new user from a clone to a working console with data.
**Tests / dry run:** in a cloud container, on the tree of this branch before this entry was added.
Backend: ruff, format and mypy clean, 413 passed, 2 skipped, 97 % coverage. Frontend: ESLint,
Prettier and tsc clean, 144 passed, both builds OK. `make demo` healthy with seeded data;
`make smoke` 6 of 6. Playwright: this branch only has the small smoke spec, 6 passed, 6 skipped (opt-in
screenshots and desktop-only flows on the phone project); the full
end-to-end suite arrives with PR 5.
**Docs updated:** `docs/ROADMAP.md`, this file.
**Fixes found by this run:** the browser smoke spec had never been run and used two ambiguous
selectors; on phones the playground was twice as wide as the screen; unit tests gave lazily loaded
pages only one second.
**Next / caveats:** building images behind a TLS-intercepting proxy needs the `extra_ca` build
secret for every service that has a `build:` section.
