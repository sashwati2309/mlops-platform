# ADR 0006: Monorepo with backend/ and frontend/

* Status: Accepted
* Date: 2026-12-20

## Context
Scripts were spread across `src/<concern>/` with one Dockerfile each.

## Decision
One Python package (`backend/src/driftwise`) with `core` (pure ML), `db`, `services`, `api` and
`worker` layers, one backend image run in different modes (`api`, `worker`, `seed`), and a separate
`frontend/` app.

## Consequences
Shared code, one version, simpler images. `core` stays free of web/DB imports so it can be reused.
