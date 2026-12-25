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

### R-04 (+ R-17 labels) — Integer class labels other than 0..k-1  (2026-12-25)
**What:** labels are matched **by name first** everywhere. `core.schema.canonical_label`
normalises a label (`1`, `1.0`, `"1"`, `" 1 "` → `"1"`); `encode_labels` looks that up among the
class names and reads a bare integer as a *position* only when no class name is a number
(`DatasetSchema.accepts_indices`). So a CSV with targets `1/2` or wine-quality `3..8` works, the
built-in datasets (word class names, integer targets) keep working, and `0` against classes
`("1","2")` is a clear error (`expected one of 1, 2` — no `0..k-1` hint where indices are not
accepted). Already-encoded positions go through the new strict `validate_indices` /
`indices_of` (model predictions, stored `class_index`, prediction drift). Frames that leave a
public core function now carry class **names** in the target (`build_training_frame`,
`generate_traffic(include_target=True)`, `TrainResult.train_df/test_df`), and a model's reference
snapshot from an upload is stored with names, so a frame can be validated again without
"1" meaning both class "1" and index 1. `infer_schema` names classes canonically and sorts numeric
classes numerically (`3, 9, 10`), `True/False` targets become classes `"False"/"True"`. Feedback
labels are `StrictStr | StrictInt`, and booleans are rejected (R-17: `true` used to be stored as
class 1).
**Why:** review R-04 — `POST /models {"dataset":"dataset:21"}` with labels {1,2} answered
`unknown labels ... 2 (expected one of 1, 2 or 0..1)`; R-17 for the label half.
**Tests:** written first and seen failing: `TestDataLabels` (`{0,1}`, `{1,2}`, `3..8`, strings,
mixed names, booleans, strict indices), `test_canonical_label`, `test_class_names_from_data`,
`test_numeric_class_names_survive_a_second_validation`,
`test_labels_from_data_train_and_evaluate[(1,2) (0,1) strings (3,5)]`, and the end-to-end
`test_model_from_integer_labels_trains_serves_and_takes_feedback` (upload → model → train →
predict returns `"1"` → feedback `2` stored as `"2"`; `0`, `3`, `true`, `"0"` → 422 → retrain on
merged feedback succeeds). Existing tests that asserted integer targets in
`build_training_frame`/`generate_traffic` output now assert class names.
Full run: ruff/format/mypy clean; `pytest --cov` → 568 passed, 2 skipped, 97 %.
**Docs:** `docs/api/openapi.json` regenerated (feedback `label` description).
