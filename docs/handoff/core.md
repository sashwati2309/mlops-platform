# Handoff log — workstream `core` (branch `wip/core`)

Scope: roadmap Phase 1 (P1-01 … P1-09), the pure ML library `backend/src/driftwise/core/`.
Conceptual documentation lives in [`docs/ml-core.md`](../ml-core.md).

Environment used for every entry: Python 3.12.16 venv (`uv`), MLflow 3.18.2,
scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1. Commands run from `backend/`.

---

### P1-01, P1-02, P1-03 — Scaffold checks, schema, built-in datasets  (2026-12-20)
**What:**
- `core/schema.py`: `SchemaError` (with structured `missing`, `non_numeric`,
  `invalid_labels` lists and `to_dict()`), `FeatureSpec`, `DatasetSchema` with
  `feature_names`, `to_dict`/`from_dict`, `validate_frame`, `encode_labels`,
  `decode_labels`, plus helpers `n_classes` and `feature(name)`.
- `core/datasets.py`: `BUILTIN_DATASETS`, `load_builtin` (iris / wine / breast_cancer with
  snake_case features, descriptions, units, human class names), `split` (stratified with a
  safe fallback), `build_training_frame` (reference + labeled feedback, `_source` column,
  `max_feedback_fraction` cap keeping the newest rows), `profile`; extras
  `describe_builtin`, `infer_schema`, `snake_case`, `SOURCE_*` constants.
- Unit-test fixtures in `tests/unit/core/conftest.py`.
- P1-01: verified the scaffold toolchain (ruff check, ruff format --check, mypy, pytest)
  runs clean with the new code; no new dev dependencies were needed.

**Why:** Everything else in the core (training, drift, registry, simulator) and the API's
validation of uploads and predictions works against these types.

**Tests / dry run:**
- `ruff check .` → All checks passed; `ruff format --check .` → clean; `mypy` → Success, no
  issues in 10 source files.
- `pytest -q tests` → 71 passed in 1.5 s. Coverage: `schema.py` 100 %, `datasets.py` 100 %
  (line + branch).

**Docs updated:** `docs/ml-core.md` (schemas, datasets, profiles, training-frame maths).

**Next / caveats:**
- `validate_frame` encodes the target column to integer indices when present; unlabeled rows
  give a nullable `Int64` column unless `require_target=True`.
- `build_training_frame` returns `_source` as **strings** `"reference"`/`"production"` (the
  SPEC text says "boolean column" but gives string values; strings were used).
- Feedback age: rows are assumed chronological unless `created_at`/`label_at` exists.

## Spec deviations
- Additive only so far: `SchemaError.missing/non_numeric/invalid_labels/to_dict()`,
  `DatasetSchema.n_classes`, `DatasetSchema.feature()`, `datasets.describe_builtin`,
  `datasets.infer_schema`, `datasets.snake_case`, `datasets.BuiltinDatasetInfo`,
  `SOURCE_COLUMN/SOURCE_REFERENCE/SOURCE_PRODUCTION`, and a keyword-only `bins` argument on
  `profile()`.
