# Handoff log — workstream `w4-backend` (branch `wip/w4-backend`, wave 4)

Scope: the backend findings of the fresh-eyes review (`docs/handoff/review.md`) and the
coordinator-approved wave-4 API contract (`W4_CONTRACT.md`, recorded in `docs/design/SPEC.md`
§11). The parallel workstream `w4-web` builds the console side of the same contract.

Environment: `/home/claude/venvs/w4b` (uv, Python 3.12, `-e "backend[dev,postgres]"`), commands
run from `backend/` with `MLFLOW_DISABLE_AGENT_HINT=1`. Baseline before any change:
`pytest -q --cov=driftwise` → **531 passed, 2 skipped, 97 %** (259 s).

Every commit ran `ruff check src tests`, `ruff format --check src tests`, `mypy` and the full
`pytest --cov=driftwise` suite first (on a snapshot copy of the tree, so editing could continue);
the numbers are in each entry.

---

### R-03 — Concurrent promotions left two "champions"  (2026-12-25)
**What:** `RegistryClient` gets a process-wide re-entrant lock per (registry, model)
(`model_lock(name)`); `promote`, `rollback` and `reject` run under it, and the service layer holds
the same lock around "read the old champion → move the alias → emit `model.promoted`", so racing
promotions in one process tell one consistent `v_a → v_b` story each. Independently, a version's
`status` is now **derived from the `champion` alias** (`_derived_status`): the alias holder is
always `champion`, and a version still *tagged* champion without the alias reads as `archived`.
The tag can therefore never contradict the alias, even when two processes (API and a separate
worker) race.
**Why:** eight concurrent promote calls ended with one alias holder but two versions with
`status=champion` (and, as the new test showed, sometimes a 500 from an MLflow tag
`IntegrityError`).
**Tests:** written first and seen failing (`IntegrityError`, missing `model_lock`):
`test_concurrent_promotions_leave_exactly_one_champion` (8 threads, registry),
`test_status_is_derived_from_the_champion_alias`, `test_promotion_lock_is_per_model_and_reentrant`,
`test_concurrent_promotions_keep_one_champion_and_a_consistent_trail` (8 threads through the API:
one champion, alias == status, unbroken `previous_version → version` event chain).
Full run: ruff/format/mypy clean (77 files); `pytest --cov` → 535 passed, 2 skipped, 97 %.
**Caveats:** the lock is per process. Across processes the outcome is still correct (status comes
from the alias, MLflow moves the alias atomically); only the order of two cross-process
`model.promoted` events can interleave.
