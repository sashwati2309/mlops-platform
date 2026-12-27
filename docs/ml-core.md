# ML core (`driftwise.core`)

`driftwise.core` is the pure machine-learning library at the centre of Driftwise. It knows
nothing about HTTP, users or databases: it only imports numpy, pandas, scipy, scikit-learn
and MLflow. The API, the worker and the CLI are thin layers on top of it, which keeps the
ML logic easy to test and reuse (for example from a notebook).

```python
from driftwise.core import load_builtin, build_training_frame

df, schema = load_builtin("iris")
frame = build_training_frame(df, feedback=None, schema=schema)
```

| Module | Responsibility |
|---|---|
| [`schema.py`](../backend/src/driftwise/core/schema.py) | `DatasetSchema`, `FeatureSpec`, validation and label encoding |
| [`datasets.py`](../backend/src/driftwise/core/datasets.py) | Built-in datasets, splitting, profiling, the closed-loop training frame |
| [`training.py`](../backend/src/driftwise/core/training.py) | Deterministic scikit-learn pipelines (`train`, `TrainConfig`, `TrainResult`, `split_for_training`) |
| [`data_checks.py`](../backend/src/driftwise/core/data_checks.py) | Data checks against a reference profile: missing values, types, ranges, new classes |
| [`tuning.py`](../backend/src/driftwise/core/tuning.py) | Search spaces and the bounded, seeded "try all algorithms" search with guardrail selection |
| [`evaluation.py`](../backend/src/driftwise/core/evaluation.py) | Metrics, confusion matrix, feature importance, probability alignment |
| [`drift.py`](../backend/src/driftwise/core/drift.py) | Native drift engine: KS, PSI, Jensen-Shannon, histograms, prediction drift |
| [`promotion.py`](../backend/src/driftwise/core/promotion.py) | The promotion gate (`PromotionPolicy`, `decide`) |
| [`registry.py`](../backend/src/driftwise/core/registry.py) | MLflow tracking + model registry wrapper driven by aliases (`RegistryClient`) |
| [`simulate.py`](../backend/src/driftwise/core/simulate.py) | Synthetic traffic with controllable drift and noisy ground truth |

The contract for every public function lives in [SPEC §5](design/SPEC.md#5-ml-core-contract-driftwisecore).
This page explains the concepts and the maths behind them.

---

## 1. Schemas

A `DatasetSchema` describes a tabular classification problem:

| Field | Meaning |
|---|---|
| `features` | Ordered tuple of `FeatureSpec(name, dtype="numeric", description, unit)` |
| `target` | Name of the label column, e.g. `species` |
| `class_names` | `class_names[i]` is the human name of encoded label `i` |
| `task` | Always `"classification"` in v1.0 |

The schema is stored with every registered model version (`schema.json`), so a version can
always be served, monitored and retrained on its own.

**Validation.** `schema.validate_frame(df, require_target=False)` returns a clean copy:

* columns are re-ordered to `[features..., target?]` and extra columns are dropped;
* feature values are coerced to `float64` (strings such as `"5.1"` are accepted, booleans
  become `0.0`/`1.0`, values that were already missing stay `NaN`);
* the target, when present, is encoded to integer indices; class names (`"setosa"`) and
  indices (`0`, `"0"`, `0.0`) are both accepted;
* problems are collected first and raised together as one `SchemaError` whose
  `missing`, `non_numeric` and `invalid_labels` lists can be returned to API clients
  verbatim (`err.to_dict()`).

**Labels.** `encode_labels` maps names or indices to indices, `decode_labels` maps indices
to names, and the two round-trip. Every unknown label is reported, not just the first.

## 2. Built-in datasets

| Name | Title | Rows | Features | Target | Classes |
|---|---|---|---|---|---|
| `iris` | Iris flowers | 150 | 4 (cm) | `species` | setosa, versicolor, virginica |
| `wine` | Wine cultivars | 178 | 13 | `cultivar` | cultivar_a, cultivar_b, cultivar_c |
| `breast_cancer` | Breast cancer diagnosis | 569 | 30 | `diagnosis` | malignant, benign |

All three come from scikit-learn. Feature names are converted to `snake_case` with units
moved into `FeatureSpec.unit` (`"sepal length (cm)"` becomes `sepal_length`, unit `cm`), and
each feature has a one-line description for the console. `describe_builtin(name)` returns a
catalogue entry (title, description, size, classes, source) for UI pickers, and
`infer_schema(df, target)` builds a schema for an uploaded CSV from its numeric columns.

`split(df, schema, test_size=0.2, seed=42)` is a stratified split; it falls back to a plain
random split when a class is too rare to stratify.

## 3. Profiles

`profile(df, schema)` produces the JSON shown on dataset pages:

```json
{"n_rows": 150, "n_cols": 5,
 "features": {"sepal_length": {"mean": 5.84, "std": 0.83, "min": 4.3, "p25": 5.1, "p50": 5.8,
                               "p75": 6.4, "max": 7.9, "missing": 0,
                               "histogram": {"bin_edges": [4.3, ...], "counts": [9, ...]}}},
 "target": {"setosa": 50, "versicolor": 50, "virginica": 50}}
```

Non-numeric and infinite values count as `missing`; statistics that cannot be computed are
`null`, so the output is always valid JSON.

## 4. The closed-loop training frame

Retraining is only useful if the model sees what production looks like now.
`build_training_frame(reference, feedback, schema, max_feedback_fraction=0.7)` merges:

* **reference** rows: the model's curated training data, never overwritten silently; and
* **feedback** rows: production predictions that later received a ground-truth label.

Feedback labels may be class names or indices. Unlabeled rows are ignored. Rows are taken
to be in chronological order, or ordered by `created_at` / `label_at` when such a column is
present.

To stop a burst of production data from making the model forget the reference
distribution, production rows are capped at a fraction `f` of the result. With `R`
reference rows the cap is

$$
P_{max} = \left\lfloor \frac{f \cdot R}{1 - f} \right\rfloor
$$

(`f = 1` disables the cap, `f = 0` ignores feedback). When there is more feedback than
`P_max`, the **newest** rows are kept. The returned frame has a `_source` column with the
value `reference` or `production`, which training uses to report how many production rows
a model learned from.

## 5. Training

`train(df, schema, TrainConfig(algorithm, hyperparams, test_size=0.2, seed=42))`:

1. validates the frame against the schema (the `_source` column is kept aside, never used
   as a feature), drops rows with missing feature values;
2. makes a stratified train/test split with `seed`;
3. builds and fits a scikit-learn `Pipeline`;
4. evaluates on the held-out split and returns a `TrainResult` with the fitted model,
   metrics, flat params (algorithm, resolved hyperparameters, seed, data sizes), the
   confusion matrix, class names, normalised feature importance, `n_train`, `n_test`,
   `n_production_rows` (production rows in the *training* split) and both splits.

The same `seed` always produces the same split, model, metrics and probabilities.

| Algorithm | Estimator | Pipeline | Defaults |
|---|---|---|---|
| `random_forest` | `RandomForestClassifier` | model | 200 trees, `max_features="sqrt"`, unlimited depth |
| `gradient_boosting` | `GradientBoostingClassifier` | model | 150 stages, learning rate 0.1, depth 3 |
| `logistic_regression` | `LogisticRegression` | `StandardScaler` → model | `max_iter=1000`, unit regularisation |

Hyperparameters are merged over `DEFAULT_HYPERPARAMS`; unknown names raise `ValueError`
listing them, so typos never silently fall back to defaults. Tree models are scale
invariant and get no scaler. scikit-learn 1.10 replaced logistic regression's `C` with
`alpha = 1 / C`; Driftwise accepts either name on every supported version.

`split_for_training(df, schema, test_size, seed)` is steps 1 and 2 on their own: the training and
hold-out rows `train` will use, with encoded targets. Tuning (§5.2) calls it to keep the hold-out
out of the search.

### 5.1 Data checks

`run_checks(frame, schema, reference_profile, thresholds)` compares a frame with a profile from
`profile()` (§3) and returns four `CheckResult`s; `summarize(results, policy=…)` turns them into the
report the API stores. Pure functions: no database, no MLflow.

| Check | Problem when (defaults of `Thresholds`) |
|---|---|
| `missing_values` | a feature column is absent, or its share of empty cells exceeds the reference's share + `max_missing_share` (0.05). Blank text counts as empty. |
| `types` | a present value is not a finite number (text, `inf`). Empty cells are not type errors; booleans read as 0/1, as in `validate_frame`. |
| `ranges` | more than `max_out_of_range_share` (0.01) of a feature's present values lie outside `[min − m, max + m]` of the reference, where `m = range_margin` (0.1) × the reference's width (× \|max\| for a constant feature, at least 1). |
| `new_categories` | a label is not one of the schema's classes, or names a class the reference profile counts zero rows of. Labels are matched like `encode_labels` (names, or indices where the schema allows them). |

Without a profile only the frame itself is judged (types, absent columns, unknown labels). Each
check lists at most 50 issues and counts them all. `summarize` gives `passed` (no issue), `warning`
(issues, policy `warn`) or `failed` (issues, policy `block`), with one sentence such as
"2 problems found (missing values, ranges)." The service runs the checks on the reference rows plus
the labelled production rows that `build_training_frame` would keep (`feedback_cap`), so they judge
exactly the rows a training uses.

### 5.2 Trying every algorithm

`tune(frame, schema, algorithms, max_trials, search, seed, time_budget_s, metric, guardrails)`:

1. `split_for_training` sets the hold-out aside (same `seed` and `test_size` as `train`), then
   `split` divides the remaining training rows into *fit* and *validation* rows (25 %).
2. `candidate_params(algorithm, max_trials, search, seed)` lists the settings per algorithm: the
   defaults first, then distinct others from `SEARCH_SPACES`. `grid` takes the whole grid when it
   fits and a seeded sample of it otherwise; `random` draws each parameter from its range (log scale
   for learning rate and `C`). Settings that resolve to the defaults are not repeated. The random
   generator is seeded with `"{seed}:{algorithm}:{search}"`, so runs are reproducible.
3. Trials run round-robin over the algorithms (every algorithm's defaults first). Each is fitted on
   the fit rows with `random_state=seed` and scored on the validation rows with `score_encoded`. A
   setting that fails to fit is recorded as `failed`; after `time_budget_s` the remaining trials are
   `skipped`.
4. `select_best(trials, metric, guardrails)`: a trial is *eligible* when each guardrail metric is
   within its tolerance of the best trial's value for that metric. The best eligible trial by
   `metric` wins; ties go to the guardrail metrics in order, then to the lower trial index (fit
   times are never compared: they would make the outcome depend on the machine). When no trial is
   eligible, the best by `metric` wins with a note.

The service then trains the winner with `train` on the same frame and seed, so it is scored on the
untouched hold-out — the rows the promotion gate re-scores the champion on.

| Algorithm | Grid (search `grid`) | Ranges (search `random`) |
|---|---|---|
| `random_forest` | `n_estimators` 100, 300 · `max_depth` None, 4, 8 · `min_samples_leaf` 1, 3 · `max_features` sqrt, 0.6 | `n_estimators` 50–400 · `min_samples_leaf` 1–8 · others from the grid |
| `gradient_boosting` | `n_estimators` 100, 200 · `learning_rate` 0.05, 0.1, 0.2 · `max_depth` 2, 3, 4 · `subsample` 1.0, 0.8 | 50–300 · 0.02–0.3 (log) · 2–5 · 0.6–1.0 |
| `logistic_regression` | `C` 0.1, 0.3, 1, 3, 10 · `class_weight` None, balanced | `C` 0.01–100 (log) · `class_weight` from the grid |

## 6. Evaluation

`evaluate(model, df, schema)` returns:

| Metric | Direction | Definition |
|---|---|---|
| `accuracy` | higher | share of correct predictions |
| `precision_macro`, `recall_macro`, `f1_macro` | higher | unweighted mean over classes present in labels or predictions |
| `log_loss` | **lower** | $-\frac{1}{N}\sum_i \log p_{i,y_i}$ over all schema classes |
| `roc_auc_ovr` | higher | one-vs-rest ROC AUC averaged over classes present in the labels |

`METRIC_DIRECTIONS` records the direction of each metric for the promotion gate and UI.

Production windows are messy, so evaluation is defensive:

* probabilities are expanded to *all* schema classes with `predict_proba_full`, even when
  a model was trained on a subset (missing classes get probability 0);
* `roc_auc_ovr` is computed over the classes present in the window (probabilities are
  renormalised over them) and omitted when only one class is present;
* models without `predict_proba` still get the four label-based metrics.

`compute_confusion_matrix` always returns an `n_classes x n_classes` matrix (rows = true,
columns = predicted). `feature_importance` uses `feature_importances_` for tree ensembles
and the mean absolute coefficient across classes for logistic regression (meaningful
because inputs are standardised), normalised to sum to 1 and sorted descending.

## 7. Drift detection

Driftwise ships its own small drift engine ([ADR 0002](adr/0002-native-drift-engine.md)):
three well-known statistics per feature, an explicit decision rule, and output designed for
charts. `compute_drift(reference, current, schema, thresholds, reference_predictions,
current_predictions)` compares a reference frame (the model's training data) with a
current window (recent production inputs). Non-finite values are ignored per feature;
either frame needs at least 2 rows.

### 7.1 Statistics

**Kolmogorov–Smirnov test** (`scipy.stats.ks_2samp`). The statistic is the largest gap
between the two empirical CDFs, $D = \sup_x |F_{ref}(x) - F_{cur}(x)|$, with a p-value for
"both samples come from the same distribution". It is sensitive, so on large windows it
flags shifts too small to matter; Driftwise therefore pairs it with PSI.

**Population Stability Index.** Bin edges are the reference deciles (each bin holds about
10 % of the reference; the outer bins are open-ended so unseen extremes still count).
Each edge is moved to the midpoint between the neighbouring distinct reference values, so
rounded or discrete measurements (iris petal widths are recorded to 0.1 cm and 30 values
equal 0.2) never sit exactly on an edge; without this, identical-but-jittered data can
show a PSI above 1.
With reference proportions $r_i$ and current proportions $c_i$, both floored at
$\varepsilon = 10^{-4}$ so empty bins do not produce infinities:

$$
\mathrm{PSI} = \sum_i (c_i - r_i)\,\ln\frac{c_i}{r_i}
$$

Every term is non-negative (the two factors always share a sign), so PSI ≥ 0, and identical
samples give exactly 0. Rule of thumb: < 0.1 stable, 0.1–0.2 moderate, > 0.2 significant.
A constant reference column gets a dedicated bin around its value so any change shows.

**Jensen–Shannon distance** over the same bins, with base-2 logarithms so it lies in
$[0, 1]$:

$$
\mathrm{JS}(r, c) = \sqrt{\tfrac{1}{2} D_{KL}(r \,\|\, m) + \tfrac{1}{2} D_{KL}(c \,\|\, m)},
\qquad m = \tfrac{1}{2}(r + c)
$$

It is symmetric and bounded, which makes it a good colour scale for heatmaps.

### 7.2 Decision rule

| Threshold (`DriftThresholds`) | Default | Meaning |
|---|---|---|
| `psi` | 0.2 | a feature drifts when PSI ≥ 0.2 … |
| `ks_pvalue` | 0.05 | … or when the KS p-value < 0.05 … |
| `psi_min_for_ks` | 0.1 | … **and** PSI ≥ 0.1 (guards against KS over-sensitivity) |
| `drift_share` | 0.5 | the dataset drifts when ≥ 50 % of features drift |

Policies in the API map their `psi_threshold`, `ks_pvalue_threshold` and
`drift_share_threshold` onto these fields.

### 7.3 Prediction drift

When both prediction sequences are given (class indices or names), the predicted class
distributions are compared. For this categorical entry (`feature = "prediction"`):
`psi` and `js_distance` use the class proportions as bins, `ks_statistic` holds the
**total variation distance** $\frac{1}{2}\sum_k |r_k - c_k|$, and `p_value` comes from a
chi-square test of homogeneity on the 2 × K count table. Its stats dicts map class name →
proportion and its histogram adds a `labels` list. Prediction drift is reported separately
and does not count towards `drift_share`.

### 7.4 Output

`DriftResult.to_dict()` is JSON-safe (`NaN`/`inf` become `null`) and is what the API stores
in `drift_reports.result`; `DriftResult.from_dict()` reads it back. Each `FeatureDrift` has:

```json
{"feature": "petal_length", "ks_statistic": 0.52, "p_value": 1.4e-18, "psi": 3.1,
 "js_distance": 0.61, "drifted": true,
 "reference_stats": {"mean": 3.76, "std": 1.77, "min": 1.0, "p25": 1.6, "p50": 4.35, "p75": 5.1, "max": 6.9},
 "current_stats": {"mean": 6.40, "...": "..."},
 "histogram": {"bin_edges": [/* 21 edges */], "reference": [/* 20 proportions */], "current": [/* 20 */]}}
```

The histogram uses 20 equal-width bins over the combined range of both samples and stores
proportions, so the console can overlay reference and current directly.

### 7.5 Optional Evidently report

`export_evidently_html(reference, current, schema, path)` writes an
[Evidently](https://github.com/evidentlyai/evidently) data-drift HTML report when the
optional extra is installed (`pip install "driftwise[evidently]"`); otherwise it raises an
`ImportError` with that hint. The extra installs pandas 3.0, because Evidently does not support
pandas 3.1 yet. Decisions always come from the native engine.

## 8. Promotion gate

`decide(candidate_metrics, champion_metrics, PromotionPolicy(...))` is a pure function that
returns a `PromotionDecision(promote, reason, message, metric, candidate_value,
champion_value, delta, guardrails)`. `delta` is always signed so that **positive means the candidate
is better**, whatever the metric's direction.

| Policy field | Default | Meaning |
|---|---|---|
| `metric` | `accuracy` | metric compared (any key of `TrainResult.metrics`) |
| `min_delta` | 0.005 | required improvement over the champion (≥ 0) |
| `higher_is_better` | `True` | set `False` for losses such as `log_loss` |
| `min_metric` | `None` | absolute floor (a ceiling when lower is better) every candidate must meet |
| `guardrails` | `()` | `Guardrail(metric, tolerance, higher_is_better)` entries: secondary metrics the candidate may not regress on by more than `tolerance` (absolute, in the metric's own units) |

`PromotionPolicy.for_metric("log_loss")` and `Guardrail.for_metric("roc_auc_ovr")` infer the
direction from `METRIC_DIRECTIONS` (`core/metrics.py`, the single source of metric directions).
The service layer builds the policy from a model's stored automation policy, whose defaults are
the guardrails `log_loss` and `roc_auc_ovr` with tolerance 0.05.

Checks run in this order and produce one of seven stable reason codes:

| # | Reason | Promote | When |
|---|---|---|---|
| 1 | `metric_missing` | no | the candidate lacks the metric, or the champion does (cannot compare safely) |
| 2 | `below_floor` | no | the candidate misses `min_metric` |
| 3 | `no_champion` | yes | there is no champion yet |
| 4 | `beats_champion` | yes | `delta > 0`, `delta ≥ min_delta`, and every guardrail passed |
| 5 | `guardrail_failed` | no | it beat the champion on the primary metric, but a guardrail metric regressed by more than its tolerance |
| 6 | `shadow_not_passed` | not yet | it passed 4 and 5, but `policy.shadow` requires a passed shadow test and there is none, or it failed |
| 7 | `did_not_beat_champion` | no | otherwise |

Whenever a champion exists, every guardrail is evaluated and reported in `guardrails` as
`GuardrailResult(metric, candidate, champion, tolerance, passed)`, even when the primary metric
already decided, so a reader always sees the secondary metrics. A guardrail whose metric is
missing on either side (for example ROC AUC on a single-class hold-out) is reported with `None`
values and passes. Guardrails exist because a single metric can mislead: the review found a
retrain promoted on +0.0375 accuracy while its log loss went from 0.127 to 2.399 — a badly
overconfident model that the guardrails now reject.

**Shadow tests** (`core/shadow.py`). Offline metrics describe yesterday's data; a shadow test shows
how the candidate behaves on today's requests. `compare(pairs)` turns pairs of answers (champion,
shadow, optional label, latencies) into `ShadowStats`: the **agreement rate** (needs no labels),
both **accuracies on the same labelled rows** and their difference (shadow − champion), and the
mean/median/p95 latency of each. `judge(stats, rule)` checks a `ShadowRule(min_samples,
min_agreement, min_labeled, min_accuracy_delta)` in a fixed order — `too_few_samples`,
`too_few_labels`, `low_agreement`, `accuracy_dropped`, else `passed` — and reports every check.
`decide(..., shadow=verdict)` turns a missing or failed verdict into `shadow_not_passed` only for a
candidate that would otherwise be promoted, so a shadow test can hold a winner back but never rescue
a loser; without a champion there is nothing to shadow and the requirement does not apply. Agreement
is a good early signal because it is known from the first request: two models with similar hold-out
accuracy can still disagree on 10 % of real traffic, which is worth knowing before a switch.

With `higher_is_better`, $\delta = m_{cand} - m_{champ}$; otherwise
$\delta = m_{champ} - m_{cand}$. Comparisons use a 1e-9 tolerance so a delta of exactly
`min_delta` passes despite floating-point noise, and `min_delta = 0` still requires a strict
improvement, so re-training an identical model never churns the champion.

## 9. Model registry (MLflow, aliases only)

`RegistryClient(tracking_uri, registry_uri=None, artifact_root=None)` wraps MLflow 3.x.
MLflow deprecated model *stages*; Driftwise never uses them and relies on **aliases** and
**tags** instead ([ADR 0001](adr/0001-mlflow-aliases-over-stages.md)).

| Alias | Points at |
|---|---|
| `champion` | the version serving production traffic |
| `challenger` | the newest candidate awaiting a decision |
| `previous` | the champion before the current one (rollback target) |

| Version tag | Values / meaning |
|---|---|
| `driftwise.status` | `candidate` → `champion` → `archived`, or `rejected` |
| `driftwise.reason` | reason code / free text of the last promotion or rejection |
| `driftwise.promoted_at`, `driftwise.promoted_by` | ISO-8601 UTC timestamp, actor |
| `driftwise.rejected_at` | ISO-8601 UTC timestamp |
| `driftwise.trigger` | `manual`, `schedule`, `drift`, `api`, `seed`, … |
| `driftwise.algorithm`, `driftwise.n_train`, `driftwise.n_production_rows` | training summary |

Training **runs** carry `driftwise.model_name`, `driftwise.model_version`,
`driftwise.trigger` and `driftwise.algorithm`, so the API can link runs and versions both
ways.

### 9.1 Stores

* **Local (dev mode, tests):** `sqlite:///./.driftwise/mlflow.db`. The client creates the
  database folder and, when an experiment does not exist yet, creates it with
  `artifact_location = <artifact_root>/<experiment-slug>` (a `file://` URI), so artifacts
  stay inside `.driftwise/mlartifacts` instead of the current directory.
* **Server (Docker):** `http://mlflow:5000`. The server owns artifact storage (the S3 object store,
  RustFS by default, via `mlflow-artifacts:/`); `artifact_root` is ignored.

### 9.2 Logging a training run

`log_training_run(model_name, result, schema, experiment_name=None, run_name=None,
tags=None, dataset_info=None)` opens a run in `driftwise/<model_name>` and logs:

| What | How |
|---|---|
| params | `TrainResult.params` (+ `dataset.*` for scalar `dataset_info` values) |
| metrics | `TrainResult.metrics` at step 0; boosting models also log `train_loss` per stage |
| `confusion_matrix.json` | `{"class_names": [...], "matrix": [[...]]}` (rows = true) |
| `feature_importance.json` | `{"feature": weight, ...}` sorted descending |
| `schema.json` | `DatasetSchema.to_dict()` |
| `dataset.json` | `dataset_info` (optional) |
| model | `mlflow.sklearn.log_model(name="model", signature, input_example)` |

It then registers a new version, tags it `candidate`, points `challenger` at it and writes a
one-line description. Models are serialised explicitly in the **skops** format (never pickle);
the only non-standard type a Driftwise tree model contains (`sklearn.tree._tree.Tree`) is listed
in `SKOPS_TRUSTED_TYPES` because the model was created by Driftwise itself. Pip requirements
are pinned explicitly, which skips MLflow's slow requirement inference.

**Trust boundary for loading.** MLflow and its artifact store have no Driftwise authentication,
so anyone who can write to them could register a crafted model. `load_model()` therefore does
not call `mlflow.sklearn.load_model` (which unpickles, adds bundled `code_paths` to `sys.path`
and trusts the skops allow-list stored *inside* the artifact). It downloads the artifact and
`load_trusted_sklearn_model()` refuses pickle/cloudpickle, refuses bundled code, and runs
`skops.io.load` with Driftwise's own `SKOPS_TRUSTED_TYPES`; anything else raises
`UntrustedModelError` (the API answers `500 untrusted_model` and logs the reason). Keep MLflow
and the object store on a private network anyway: they also hold your training data and metrics.

Runs without a model — the parent run of a tune job and each of its trials — use
`start_run(model_name, run_name, tags, params, parent_run_id)` and `finish_run(run_id, status,
metrics, tags)`. They use the client API only (safe from several threads); `parent_run_id` sets
MLflow's `mlflow.parentRunId` tag, which nests the trials under their parent in the MLflow UI.

### 9.3 Lifecycle operations

* `promote(name, version, actor=, reason=)`: `champion` → version (status `champion`,
  `promoted_at/by`, `reason`); the old champion becomes `archived` and gets `previous`;
  `challenger` is cleared if it pointed at the version. Promoting the current champion again
  is a no-op.
* `rollback(name, actor=, reason="rollback", version=None)`: promote the `previous`
  version (or an explicit one). Rolling back twice swaps the two versions back.
* `reject(name, version, reason=)`: status `rejected`, clears `challenger`; rejecting the
  champion raises `RegistryError`. A rejected version can still be promoted manually.
* `load_model(name, ref="champion")`: `ref` is an alias or a version number; returns the
  scikit-learn pipeline (with `predict_proba`).

Read helpers: `list_registered_models`, `list_versions` (newest first, metrics/params from
the run), `get_version`, `get_alias` (`None` when unset), `get_version_artifacts`,
`get_version_schema`, `get_run_artifact_json`, `list_run_artifacts`, `list_experiments`,
`list_runs`, `get_run`, `get_metric_history`, `ping`.

### 9.4 Errors

All public methods raise `RegistryError` subclasses instead of raw MLflow exceptions:
`RegistryNotFoundError` (unknown model/version/run) and `RegistryUnavailableError`
(server down, network error). Against a server, set `MLFLOW_HTTP_REQUEST_MAX_RETRIES`
and `MLFLOW_HTTP_REQUEST_TIMEOUT` to fail fast instead of retrying for minutes.
`import driftwise.core` does not import MLflow; registry names load lazily on first use.

## 10. Traffic simulator

The simulator lets the demo, the docs and the tests exercise the whole loop without real
users.

`generate_traffic(reference, schema, n, drift=0.0, drift_features=None, seed=None,
include_target=False)` bootstraps `n` reference rows and adds gaussian jitter with
standard deviation `0.1 σ` per feature. With `drift ∈ [0, 1]` the chosen features (all by
default) are transformed as

$$
x' = \mu + (x - \mu)(1 + d) + 2\,d\,\sigma
$$

i.e. the mean shifts by up to 2 σ and the spread grows by up to 2×. Features that are never
negative in the reference are clipped at 0. The same `seed` always gives the same rows.
Measured on iris `sepal_length` with 500 rows: PSI ≈ 0.02 at `drift=0`, rising
monotonically to > 1 at `drift=1`; undrifted traffic on all three datasets produced no
drifted feature over 10 seeds.

`include_target=True` appends the target of each sampled source row. This models
**measurement drift**: inputs shift (for example a recalibrated sensor) while the true class
does not, so a model trained on the reference degrades and retraining on labeled production
data helps.

`label_with_noise(df, true_model, schema, noise=0.05, seed=None)` produces ground-truth
class names: an oracle's predictions (`true_model`), or the frame's own target column when
`true_model=None`, with each label flipped to a different random class with probability
`noise`.

## 11. The closed loop, in code

[`tests/integration/test_closed_loop.py`](../backend/tests/integration/test_closed_loop.py)
runs SPEC §8 using only `driftwise.core` (numbers from that test's data):

1. Train on iris and promote v1 (`no_champion`).
2. Serve 600 rows whose petal measurements drift (`drift=0.8`); the champion's live
   accuracy drops to ≈ 0.56.
3. `compute_drift` flags exactly the two shifted features and the predicted-class
   distribution.
4. Ground truth arrives with 5 % noise; `build_training_frame` keeps 350 production rows
   (70 % cap) beside the 150 reference rows.
5. The retrained candidate scores ≈ 0.94 on its held-out split versus ≈ 0.73 for the
   champion on the **same** split, so the gate returns `beats_champion` and v2 is promoted
   (v1 becomes `previous`).
6. On fresh drifted traffic the new champion is right ≈ 96 % of the time versus ≈ 56 %
   for the old one.

**Fair comparison.** A candidate's metrics come from its own test split, which contains
production rows, while the champion's stored metrics come from an older split. For a fair
gate, score the champion on the candidate's `test_df` and pass that to `decide`:

```python
champion = registry.load_model(name)               # current champion
champion_metrics = evaluate(champion, candidate.test_df, schema)
decision = decide(candidate.metrics, champion_metrics, policy)
```
