# RESUME HERE — Driftwise 1.1 status (2026-12-27, 20:00 UTC)

Read [`STATUS.md`](STATUS.md) on the highest `duet/2x-*` branch first; it has the action list.
Plan: [`PLAN-v1.1.md`](PLAN-v1.1.md). Step-by-step log: [`HANDOFF.md`](HANDOFF.md).

## Branches (all pushed; each passed the full check list on exactly its tip before pushing)

| Order | Branch | Tip | Adds | DB |
|---|---|---|---|---|
| 1.0 | `release/v1.0-candidate` | c6f7c92 | Version 1.0 (draft PR 12, waiting for the owner's test) | 0006 |
| 11–15 | `release/11` … `release/15-model-insight` | 9b835c9 | UX fixes, switches, map/live, connect+MCP, model insight (pushed by the Claude Code session) | 0009 |
| 16 | `duet/16-ai` | 2345f18 | AI connection (Claude, OpenAI, Gemini, Vertex AI service.json, OpenAI-compatible), insights, assistant | 0010 |
| 17 | `duet/17-accuracy-alerts` | 53d6f44 | Alert or retrain when live accuracy falls | 0011 |
| 18 | `duet/18-lineage-tuning` | c3687c9 | Lineage, data checks, try-all-algorithms tuning | 0012 |
| 19 | `duet/19-demo-notebooks` | f861408 | "Simulate drift" demo story, optional JupyterLab | 0012 |
| 20 | `duet/20-shadow` | 9be38f7 | Shadow testing of a challenger | 0013 |
| 21 | `duet/21-guide` | 564d10d | Full user guide + 24 screenshots, alert groups for every event, Helm encryption key, notebooks lock. **Draft PR 13** → `release/v1.0-candidate` | 0013 |
| — | `duet/resume-21` | this | `duet/21-guide` + this file. Not for merging | 0013 |

The Claude Code session never pushed its own 16–21; these were rebuilt from its plan. Do not resume
that session for 16–21: it would push duplicates under `release/*`.

## Checks on `duet/21-guide` @ 564d10d (each earlier branch has its own numbers in HANDOFF.md)
Backend 1195 passed / 3 skipped (94.8 %), Postgres 768 passed, Python client 24, frontend 377,
Playwright 187 passed / 0 failed, static demo 4, `make demo` + `make smoke` 6/6 (+ smoke.ps1), real-stack
browser spec 2/2, notebooks image built and token-protected, nginx 29, mlflow 4, lint/types/builds clean.
Not run here: Helm on kind (CI runs it), real AI provider calls (no key), Evidently extra, executing the
example notebooks with a key.

## Not started
Nothing: every row of the 1.1 action list is ✅ (see STATUS.md).

## Open items
- CI on draft PR 13 had not reported when this was written; check it first.
- Owner decisions: licence, final product name, how AI help is presented, testing PR 12 and merging.
- Draft PR 13 holds all of 1.1 against `release/v1.0-candidate`; merge PR 12 first, then PR 13.
