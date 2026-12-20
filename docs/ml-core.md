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
| [`training.py`](../backend/src/driftwise/core/training.py) | Deterministic scikit-learn pipelines (`train`, `TrainConfig`, `TrainResult`) |
| [`evaluation.py`](../backend/src/driftwise/core/evaluation.py) | Metrics, confusion matrix, feature importance, probability alignment |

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
