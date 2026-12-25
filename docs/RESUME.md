# RESUME HERE: Driftwise build status (2026-12-25, 12:15 UTC)

Replaces the notes on `wip/resume` and `duet/resume`. Read this before touching git.

## Rules
- Never push to `master` or to an existing branch of another session. Push to new branches.
- Before every push run, on exactly what you push: backend ruff, mypy, pytest; frontend lint, types,
  unit tests, builds; Playwright; `make demo && make smoke`.
- Conventional Commits with a `Tests:` section. Never merge PRs, the owner does. Publish nothing.

## State

Two sessions worked on this project on the same day. The `duet/*` stack went further, so the
`release/*` work was put on top of it instead of beside it.

| Merge order | PR | Branch | State |
|---|---|---|---|
| 1 | #1 | `polish/01-foundation` | Draft |
| 2 | #2 | `polish/02-backend` | Draft |
| 3 | #3 | `polish/03-frontend` | Draft |
| 4 | #4 | `duet/04-platform` | Draft. Its end-to-end job is red: playground too wide on phones. Fixed in #5 |
| 5 | #5 | `duet/05-docs-demo` | Draft. Its SQLite backend jobs are red. Fixed in #7 |
| 6 | #7 | `release/05-docs-demo` | Draft. Reliability fixes on top of #5 |
| none | #6 | `release/04-platform` | Closed: duplicate of #4. Don't merge |

Phase 7 (commercial notes) is written and tested but **not pushed**. The repository is public, and the
notes list weak points and price ideas, so the owner decides first. The owner received the files as
a zip and as a git bundle that applies on top of `release/05-docs-demo`:
`git fetch release-06-commercial.bundle local/r06:release/06-commercial`.

## Verified on `release/05-docs-demo`
Backend 637 passed, 2 skipped, 97 % coverage. Frontend 241 passed, 91 % lines, both builds OK.
Playwright 118 passed, 50 opt-in specs skipped. `make demo` healthy, `make smoke` 6 of 6.
Documentation links: 0 broken.

## Next steps
1. Check CI on #7. Fix a red job at its cause.
2. If the owner agrees, push `release/06-commercial` and open a draft PR on `release/05-docs-demo`.
3. Fix the race conditions listed at the end of `docs/HANDOFF.md`, each with a test.
4. Optional backlog, not started: hosted static demo build, alerting webhooks, Helm chart, model
   archive and delete (R-24).

## Owner decisions
- Licence: none chosen. Product name: "Driftwise" is a placeholder, no name search done.
- Whether the commercial notes may be public, and how to present AI-assisted authorship (R-02).
- Accepted advisory CVE-2026-137940 (Pillow, no fix released): remove the CI exception once fixed.

## Sandbox notes
- Image builds need the proxy CA as build secret `extra_ca` for **every** service with `build:`
  (api, worker, seed, simulator, mlflow, objectstore-init, web), through a compose file outside the
  repository, plus `network: host` and the current `HTTPS_PROXY`. The proxy port changes on restart.
- Playwright: `mcr.microsoft.com/playwright:v1.66.1-noble` with `--network host`.
- Run the backend suite with `pytest -n 4` (pytest-xdist); it takes about 4 minutes.
