# Handoff log

> **Paused 2026-12-20.** Start with [`RESUME.md`](RESUME.md) for branch state and the exact next steps.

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
