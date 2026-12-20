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

### P1-04 — Training and evaluation  (2026-12-20)
**What:**
- `core/training.py`: `Algorithm`, `ALGORITHMS`, `ALGORITHM_LABELS`, `DEFAULT_HYPERPARAMS`,
  `TrainConfig`, `TrainResult` (+ `algorithm` property), `train`, plus `build_pipeline` and
  `resolve_hyperparams` (rejects unknown hyperparameters).
  RandomForest / GradientBoosting / LogisticRegression (StandardScaler only for LogReg),
  final pipeline step is always named `model`.
- `core/evaluation.py`: `evaluate`, `compute_confusion_matrix`, `feature_importance`,
  `predict_proba_full`, `METRIC_DIRECTIONS`.
**Why:** Deterministic, well-described training runs are what the registry logs and the
promotion gate compares.
**Tests / dry run:**
- Dry run: trained all 3 algorithms on all 3 builtin datasets (accuracy 0.90–1.00,
  ROC AUC ≥ 0.987) with `-W error::FutureWarning` to catch sklearn deprecations.
- `ruff check .` clean, `ruff format --check .` clean, `mypy` → no issues (12 files).
- `pytest -q tests/unit/core -W error::FutureWarning` → 99 passed in 2.7 s;
  coverage of `driftwise.core` 100 % (line + branch) so far.
**Docs updated:** `docs/ml-core.md` §5 Training, §6 Evaluation.
**Next / caveats (for the API agent):**
- Params are flat (`algorithm`, hyperparameters, `seed`, `test_size`, `n_features`,
  `n_classes`, `n_train`, `n_test`, `n_production_rows`, `n_production_rows_test`).
- A model trained on a subset of classes returns fewer `predict_proba` columns. Use
  `predict_proba_full(model, X, schema.n_classes)` in serving to always get one column per
  schema class.
- scikit-learn 1.10 deprecates `LogisticRegression(C=...)` in favour of `alpha=1/C`; the
  default hyperparams use whichever the installed version supports and `C` is translated.
- Training drops rows with NaN features (no imputation in v1.0).

### P1-05, P1-09 — Drift engine and optional Evidently export  (2026-12-20)
**What:** `core/drift.py` with `DriftThresholds` (validated, `is_drifted()`, `to_dict()`),
`FeatureDrift`, `DriftResult` (`to_dict()` JSON-safe, `from_dict()`, `drifted_features`,
`thresholds` field), `psi`, `js_distance`, `compute_drift` (per-feature KS / PSI / JS,
stats, 20-bin overlay histograms as proportions, prediction drift), `to_json_safe`, and
`export_evidently_html` behind the optional extra.
**Why:** Drift checks are what trigger automatic retraining; the output feeds the
monitoring pages directly (overlay charts, heatmaps).
**Tests / dry run:**
- Hypothesis property tests: PSI ≥ 0 and finite for arbitrary samples, identical samples
  give PSI ≈ 0 and JS ≈ 0, JS in [0, 1]. Known-shift fixtures (1.5 σ shift on 3 of 4 iris
  features) are detected; identical and resampled data are not flagged. JS matches
  `scipy.spatial.distance.jensenshannon(base=2)`.
- Evidently is not installed: the "missing extra gives install hint" test runs, the real
  export test is skipped via `pytest.importorskip`, and the wrapper is exercised with a
  stubbed module.
- `ruff check .`, `ruff format --check .` clean; `mypy` → no issues (13 files).
- `pytest -q tests/unit/core` → 137 passed, 1 skipped (Evidently) in 3.8 s;
  `driftwise.core` coverage 100 %.
**Docs updated:** `docs/ml-core.md` §7 (formulas, thresholds, output format).
**Next / caveats (for the API agent):**
- Store `DriftResult.to_dict()` in `drift_reports.result`; it already contains
  `thresholds` and `drifted_features`. The timeline endpoint can read
  `features[i]["psi"]` per feature.
- Prediction drift entry: `feature == "prediction"`, `ks_statistic` = total variation
  distance, `p_value` = chi-square p-value, stats are class proportions keyed by class
  name, histogram has an extra `labels` list.
- Prediction drift needs *both* sequences; for reference predictions either predict the
  reference frame with the champion or pass the reference labels.

### P1-06 — Promotion gate  (2026-12-20)
**What:** `core/promotion.py`: `PromotionPolicy` (validated; `for_metric()` infers the
direction), `PromotionDecision` (+ `to_dict()`), `decide`, `REASON_CODES`,
`PromotionReason` literal.
**Why:** Protects production: a retrained candidate only replaces the champion when it is
measurably better, for higher- and lower-is-better metrics alike.
**Tests / dry run:** every reason code exercised (including a test asserting the set of
reasons seen equals `REASON_CODES`), float-boundary case (0.95 vs 0.945 with
`min_delta=0.005`), strict improvement at `min_delta=0`, lower-is-better deltas and
ceilings, NaN/None/non-numeric metrics, policy validation, JSON round trip.
`ruff`/`mypy` clean (14 files); `pytest -q tests/unit/core` → 162 passed, 1 skipped in
4.5 s; `driftwise.core` coverage 100 %.
**Docs updated:** `docs/ml-core.md` §8.
**Next / caveats:** a champion that lacks the policy metric yields `metric_missing`
(no automatic promotion); the API should surface the message and allow manual promotion.
Map policy fields: `promotion_metric` → `metric`, `promotion_min_delta` → `min_delta`,
direction via `PromotionPolicy.for_metric(...)`.

### P1-07 — MLflow registry wrapper using aliases  (2026-12-20)
**What:** `core/registry.py`: `RegistryClient` with every SPEC §5.6 method, plus
`rollback`, `get_version_artifacts`, `get_version_schema`, `list_run_artifacts`;
`ModelVersionInfo` / `RunInfo` (+ convenience properties such as `algorithm`,
`promoted_at`, `n_production_rows`, `duration_s`, `model_name`, `model_version`);
exceptions `RegistryError`, `RegistryNotFoundError`, `RegistryUnavailableError`;
constants for aliases, tags and statuses. `driftwise.core` exports registry names lazily
(importing the package no longer imports MLflow; covered by a subprocess test).
**Why:** Replaces the legacy stage-based `evaluate_promote.py` with an alias-based
lifecycle that the API, worker and console share.
**Tests / dry run:**
- Dry run against a real `mlflow server` (sqlite backend, `--artifacts-destination`):
  log → promote → load → artifacts, verified by hand, then automated as
  `test_remote_server_round_trip` (the fixture starts `python -m mlflow server` on a free
  port and stops it afterwards).
- Integration tests (`tests/integration/test_registry.py`, marked `integration`, temp
  sqlite store): train → log → challenger → promote → idempotent promote → second version
  → promote → `previous` + `archived` → load champion and predict (matches the in-memory
  model) → rollback (twice) → reject flow → runs/experiments/metric history (boosting
  `train_loss` curve) → artifact JSON, nested artifacts, run-less versions, deleted
  experiment restore, creation race, not-found errors, unreachable server fails fast.
- `ruff check .`, `ruff format --check .` clean; `mypy` → no issues (15 files).
- `pytest -q tests --cov=driftwise.core` → 197 passed, 1 skipped (Evidently) in 39 s;
  core coverage 99 % (registry.py 97 %, all other modules 100 %).
**Docs updated:** `docs/ml-core.md` §9.
**Next / caveats (for the API agent):**
- Rollback endpoint: `registry.rollback(name, actor=..., reason=..., version=None)`.
- Version detail: `registry.get_version_artifacts(name, v)` returns
  `confusion_matrix`, `class_names`, `feature_importance`, `schema`.
- `ModelVersionInfo.params` values are strings (MLflow params). Use the typed properties
  (`n_train`, `n_production_rows`, `algorithm`, `trigger`, `promoted_at`, `promoted_by`,
  `reason`) for the `ModelVersion` payload.
- `list_runs(..., model_name=...)` filters by the `driftwise.model_name` run tag.
- `list_experiments()` returns `last_run_at` as `datetime | None` and hides an empty
  `Default` experiment.
- MLflow resolves `models:/` URIs with its **global** tracking URI; `RegistryClient` sets it
  temporarily under a lock (`_fluent()`), so concurrent API + worker threads are safe.
- Infra: set `MLFLOW_DISABLE_TELEMETRY=true` (MLflow 3.18 phones home; the proxy blocks
  it) and `MLFLOW_HTTP_REQUEST_MAX_RETRIES=2`, `MLFLOW_HTTP_REQUEST_TIMEOUT=10` for the
  api/worker containers.
- The registry is synchronous and each `log_training_run` takes ~1 s locally.

### P1-05 follow-up — Tie-robust PSI bin edges  (2026-12-20)
**What:** `_quantile_cuts` now places each decile edge at the midpoint between neighbouring
distinct reference values.
**Why:** While dry-running the simulator, undrifted iris traffic flagged `petal_width`
(PSI ≈ 0.23 on every seed) because 20 % of its values tie at 0.2 cm and the quantile edge
sat exactly on that value. After the fix, 10 seeds × 3 builtin datasets of undrifted
traffic produce 0 drifted features (max PSI 0.10), and the known-shift tests still pass.
**Tests / dry run:** new regression test (30 % ties: old edges give PSI 1.28, new 0.002);
`pytest -q tests/unit` → 198 passed, 1 skipped; ruff/mypy clean.
**Docs updated:** `docs/ml-core.md` §7.1.
**Next / caveats:** none.

### P1-08 — Traffic simulator and core closed-loop test  (2026-12-20)
**What:** `core/simulate.py`: `generate_traffic` (bootstrap + 0.1 σ jitter, drift shifts
mean by `drift·2σ` and scales spread by `1+drift`, non-negative features clipped,
reproducible with `seed`, optional `include_target`) and `label_with_noise` (oracle model
or the frame's own target when `true_model=None`). New
`tests/integration/test_closed_loop.py` runs SPEC §8 end to end with only the core.
**Why:** The demo seed, the `simulate_traffic` job and the closed-loop tests need
realistic, controllable traffic. `include_target` models measurement drift so that
retraining on labeled production data visibly helps (the oracle approach labels drifted
inputs with the old decision boundary, so retraining would never win).
**Tests / dry run:**
- Dry run: 10 seeds × 3 datasets of undrifted traffic → 0 drifted features (this is what
  exposed the PSI tie bug fixed in the previous entry); PSI rises monotonically with
  `drift`.
- Closed loop: champion live accuracy 0.555 on drifted traffic → drift detected on exactly
  the 2 shifted features + prediction drift → retrain with 350 production rows →
  candidate 0.94 vs champion 0.73 on the same split → `beats_champion` → promoted; fresh
  drifted traffic 0.958 (new) vs 0.558 (old).
- `ruff check .`, `ruff format --check .` clean; `mypy` → no issues (16 files).
- Full suite and coverage: see the final entry.
**Docs updated:** `docs/ml-core.md` §10 (simulator), §11 (closed loop, fair comparison).
**Next / caveats (for the API agent):**
- `simulate_traffic` job: `generate_traffic(reference, schema, n, drift=..., drift_features=...,
  seed=..., include_target=True)`, predict with the champion, then label `label_fraction`
  of the rows with `label_with_noise(rows, None, schema, noise=0.05)`; drop the target
  column before sending features to `/predict`.
- Fair gate: compare `candidate.metrics` with
  `evaluate(champion_model, candidate.test_df, schema)` rather than the champion's stored
  training metrics (SPEC §8 step 1 does not say which; the fair version is recommended).

### Summary — Phase 1 complete  (2026-12-20)
**Final verification (from `backend/`, venv Python 3.12):**
- `ruff check .` → All checks passed · `ruff format --check .` → 34 files already formatted
- `mypy` → Success: no issues found in 16 source files
- `pytest -q tests --cov` → **220 passed, 1 skipped** (Evidently extra not installed) in 45 s
  - `pytest -m "not integration"` → 200 passed, 1 skipped in 5.5 s
  - `pytest -m integration` → 20 passed in 27 s (includes a real `mlflow server`)
- Coverage of `driftwise.core`: **99 %** line+branch (schema, datasets, training,
  evaluation, drift, promotion, simulate, `__init__`: 100 %; registry: 97 %, the
  uncovered lines are pagination and defensive MLflow error branches).

**Public API** (`from driftwise.core import ...`): schema (`DatasetSchema`, `FeatureSpec`,
`SchemaError`), datasets (`load_builtin`, `describe_builtin`, `infer_schema`, `split`,
`profile`, `build_training_frame`, `BUILTIN_DATASETS`), training (`train`, `TrainConfig`,
`TrainResult`, `ALGORITHMS`, `DEFAULT_HYPERPARAMS`), evaluation (`evaluate`,
`predict_proba_full`, ...), drift (`compute_drift`, `DriftThresholds`, `DriftResult`,
`FeatureDrift`, `psi`, `js_distance`), promotion (`decide`, `PromotionPolicy`,
`PromotionDecision`), registry (lazy: `RegistryClient`, `ModelVersionInfo`, `RunInfo`,
`CHAMPION`/`CHALLENGER`/`PREVIOUS`, `Registry*Error`), simulator (`generate_traffic`,
`label_with_noise`).

**Not done / left to others:** `backend/README.md` was not edited (shared with the API
workstream; the core is documented in `docs/ml-core.md`). No new dependencies were added.

## Spec deviations
- Additive only so far: `SchemaError.missing/non_numeric/invalid_labels/to_dict()`,
  `DatasetSchema.n_classes`, `DatasetSchema.feature()`, `datasets.describe_builtin`,
  `datasets.infer_schema`, `datasets.snake_case`, `datasets.BuiltinDatasetInfo`,
  `SOURCE_COLUMN/SOURCE_REFERENCE/SOURCE_PRODUCTION`, and a keyword-only `bins` argument on
  `profile()`.
- `train(df, schema, config=None)` instead of `config=TrainConfig()` (avoids a shared
  mutable default; calling code is unchanged). Additive: `TrainResult.algorithm`,
  `build_pipeline`, `resolve_hyperparams`, `ALGORITHMS`, `ALGORITHM_LABELS`, evaluation
  helpers `compute_confusion_matrix`, `feature_importance`, `predict_proba_full`,
  `METRIC_DIRECTIONS`. Extra param `n_production_rows_test`.
- `compute_drift(..., thresholds=None, ...)` (defaults to `DriftThresholds()`), plus a
  keyword-only `bins`. Additive: `DriftResult.thresholds` (last field, has a default),
  `DriftResult.drifted_features`, `DriftResult.from_dict`, `FeatureDrift.to_dict/from_dict`,
  `DriftThresholds.is_drifted/to_dict` (and validation), `to_json_safe`,
  `PREDICTION_FEATURE`.
- `decide(..., policy=None)` (defaults to `PromotionPolicy()`). Additive:
  `PromotionPolicy.for_metric`, policy validation, `PromotionDecision.to_dict`,
  `REASON_CODES`, `PromotionReason`.
- Registry additive: `RegistryClient.rollback`, `get_version_artifacts`,
  `get_version_schema`, `list_run_artifacts`, `list_runs(model_name=...)`,
  `RunInfo.experiment_name` (last field, default `None`), dataclass properties, exception
  subclasses `RegistryNotFoundError` / `RegistryUnavailableError`, constants `PREVIOUS`,
  `TAG_*`, `STATUS_*`. `list_experiments()` rows also include `artifact_location` and
  `tags`. `ping()` against an HTTP server calls `GET /health`.
- Simulator additive: `generate_traffic(..., include_target=False)`;
  `label_with_noise(df, true_model=None, ...)` uses the frame's target column.
