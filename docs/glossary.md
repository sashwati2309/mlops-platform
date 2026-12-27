# Glossary

Terms used in the Driftwise console, API and documentation, in alphabetical order. Links point
to where each concept is explained in depth.

| Term | Meaning |
|---|---|
| <a id="alias"></a>**Alias** | A named, movable pointer to a model version in the MLflow registry (`models:/name@champion`). Driftwise uses three: [champion](#champion), [challenger](#challenger) and [previous](#previous). Aliases replace MLflow's deprecated *stages* ([ADR 0001](adr/0001-mlflow-aliases-over-stages.md)). |
| <a id="api-key"></a>**API key** | A machine credential (`dw_` + 32 random characters) sent as `X-API-Key`. Shown once; only its SHA-256 digest is stored. Acts with the role of the user who created it. |
| <a id="audit-log"></a>**Audit log / activity** | The `events` table: one entry per lifecycle action (trained, promoted, drift detected, policy updated, …) with severity, actor and details. Shown on the **Activity** page. |
| <a id="auto-promote"></a>**Auto-promote** | Policy setting. On: a candidate that passes the [promotion gate](#promotion-gate) becomes champion automatically. Off: it stays [challenger](#challenger) for human review. |
| <a id="auto-retrain"></a>**Auto-retrain** | Policy setting (*Retrain on drift*). When a drift check finds [dataset drift](#dataset-drift), a [retrain pipeline](#retrain-pipeline) job is queued automatically, subject to the [cooldown](#cooldown). |
| <a id="candidate"></a>**Candidate** | Status of a freshly trained version that has not been promoted or rejected yet. |
| <a id="challenger"></a>**Challenger** | Alias on the newest candidate awaiting a decision. Cleared when it is promoted or rejected. |
| <a id="champion"></a>**Champion** | Alias on the version that serves production traffic. Serving always loads `@champion`. |
| <a id="closed-loop"></a>**Closed loop** | Driftwise's core cycle: serve → log predictions → collect [feedback](#feedback) → detect [drift](#drift) → retrain on production data → [gate](#promotion-gate) → promote → serve. See [architecture](architecture.md#5-the-closed-loop). |
| <a id="confusion-matrix"></a>**Confusion matrix** | Table of true classes (rows) against predicted classes (columns) on the held-out split; the diagonal holds correct predictions. |
| <a id="cooldown"></a>**Cooldown** | After a drift-triggered retrain succeeds, no new one is queued for that model for the policy's window, because a persisting shift would otherwise retrain on every check. |
| <a id="data-checks"></a>**Data checks** | Checks run before a training (feature `data_checks`): missing values, types, ranges and new classes of the training rows, compared with the [reference data](#reference-data)'s profile. The policy's *data check policy* decides whether problems warn or block the training. See [user guide](user-guide.md#data-checks-before-training). |
| <a id="dataset-drift"></a>**Dataset drift** | The verdict that the inputs as a whole have drifted: the [drift share](#drift-share) reached the policy's threshold (50 % by default). Drives the model's *drifting* status and [auto-retrain](#auto-retrain). |
| <a id="drift"></a>**Drift (data drift)** | A change in the distribution of a model's inputs in production compared with its [reference data](#reference-data). It can degrade accuracy even when the relationship between inputs and labels is unchanged. |
| <a id="drift-check"></a>**Drift check** | A job comparing the predictions in the last *window* (with at least *min samples* rows) with the reference data, per feature, using [KS](#ks), [PSI](#psi) and [JS](#js). Produces a [drift report](#drift-report). |
| <a id="drift-report"></a>**Drift report** | Stored result of a drift check: window, rows compared, drift share, verdict, per-feature statistics with reference vs current histograms, and [prediction drift](#prediction-drift). |
| <a id="drift-share"></a>**Drift share** | The fraction of features flagged as drifted in a check (2 of 4 features → 0.5). |
| <a id="drift-status"></a>**Drift status** | A model's badge from its latest report: *drifting* (dataset drift), *warning* (some drift or any feature PSI above 0.1), *healthy*, or *unknown* (no check yet). |
| <a id="editor"></a>**Editor** | Role that can train, promote, roll back, predict, send feedback, upload datasets, edit policies and launch jobs. See [roles](user-guide.md#signing-in-and-roles). |
| <a id="feature-drift"></a>**Feature drift** | A single feature flagged as drifted: PSI ≥ the PSI threshold, or KS p-value below its threshold while PSI ≥ 0.1. |
| <a id="feature-importance"></a>**Feature importance** | How much each feature contributes to a model's decisions, normalised to sum to 1 (impurity importance for trees, absolute coefficients for logistic regression). |
| <a id="feedback"></a>**Feedback (ground truth)** | The true label attached to a logged prediction after the fact. Powers [live accuracy](#live-accuracy) and retraining on production data. |
| <a id="guardrail-metrics"></a>**Guardrail metrics** | Metrics that may not get worse while a candidate improves the primary metric — by default log loss and ROC AUC, each allowed to regress by at most the policy's tolerance (0.05, in the metric's own units). A candidate that fails one is rejected with `guardrail_failed`. See [promotion gate](user-guide.md#promotion-gate-promote-and-rollback). |
| <a id="hold-out"></a>**Hold-out (test split)** | The 20 % of a training frame kept aside to evaluate a version. The gate re-scores the champion on the candidate's hold-out for a fair comparison. |
| <a id="job"></a>**Job** | A unit of background work run by the worker: `train`, `drift_check`, `retrain_pipeline`, `simulate_traffic`, `seed_demo` or `batch_predict`, with status, progress, logs and a result. |
| <a id="js"></a>**JS (Jensen–Shannon distance)** | A symmetric, bounded (0 to 1) distance between the reference and current histograms of a feature. 0 means identical. Used for colour scales. See [ML core §7](ml-core.md#71-statistics). |
| <a id="ks"></a>**KS (Kolmogorov–Smirnov test)** | Measures the largest gap between two cumulative distributions and gives a p-value; a small p-value suggests the distributions differ. Very sensitive on large samples, so Driftwise pairs it with a PSI guard. |
| <a id="lineage"></a>**Lineage** | Where a version came from and what it did since: dataset → training job → MLflow run → version → predictions → drift reports (feature `lineage`). See [user guide](user-guide.md#lineage). |
| <a id="live-accuracy"></a>**Live accuracy** | Accuracy computed from predictions that received feedback, per day. Compared on the model page with the offline accuracy measured at training time. |
| <a id="mock-mode"></a>**Mock mode** | The console running against an in-browser fake API (MSW) with deterministic demo data: `npm run dev:mock`, tests and the static demo build. |
| <a id="policy"></a>**Policy** | A model's automation settings: drift-check schedule, window, thresholds, auto-retrain, auto-promote, promotion metric, minimum improvement and guardrail metrics, learn from production. See [automation policies](user-guide.md#automation-policies). |
| <a id="prediction-drift"></a>**Prediction drift** | A change in the distribution of predicted classes. An early signal when labels arrive late; reported separately and not counted in the drift share. |
| <a id="previous"></a>**Previous** | Alias on the champion before the current one — the default [rollback](#rollback) target. |
| <a id="production-rows"></a>**Production rows** | Labelled predictions used as training data. Capped at 70 % of a training frame (newest kept) so the model does not forget the reference distribution. |
| <a id="promotion-gate"></a>**Promotion gate** | The rule that decides whether a candidate replaces the champion: it must improve the policy's metric by at least the minimum delta on the same hold-out, and no [guardrail metric](#guardrail-metrics) may regress by more than the policy's tolerance. Decision codes: `no_champion`, `beats_champion`, `did_not_beat_champion`, `below_floor`, `guardrail_failed`, `metric_missing`, `shadow_not_passed` (the policy requires a passed [shadow test](#shadow-test)). |
| <a id="psi"></a>**PSI (Population Stability Index)** | Splits the reference into ten equal-population bins and sums how much each bin's share changed in production: `Σ (c − r)·ln(c / r)`. 0 means identical; < 0.1 stable, 0.1–0.2 moderate, > 0.2 significant. |
| <a id="reference-data"></a>**Reference data** | The curated dataset a model is trained from and that drift is measured against. Never overwritten silently; changed only by an explicit *Set as reference*. |
| <a id="registry"></a>**Registry** | MLflow's model registry: registered models, numbered versions, aliases and tags. Driftwise's system of record for versions. |
| <a id="rejected"></a>**Rejected** | Status of a candidate the gate turned down. It can still be promoted manually. |
| <a id="retrain-pipeline"></a>**Retrain pipeline** | A job that runs a drift check and, if drift is found (or *force* is set), trains on reference + labelled production data and applies the gate. |
| <a id="rollback"></a>**Rollback** | Pointing the champion alias back to the previous version (or a chosen one) in one action. |
| <a id="schema"></a>**Schema** | A model's contract: ordered numeric features (with descriptions and units), the target column and class names. Predictions and uploads are validated against it. |
| <a id="shadow-test"></a>**Shadow test** | A candidate version answers a sample of live requests in the background, next to the champion, without callers noticing; agreement, accuracy on labelled rows and latency are compared. The gate can require a passed one. See [shadow tests](user-guide.md#shadow-tests). |
| <a id="trial"></a>**Trial (tuning)** | One setting of one algorithm tried by a `tune` job ("try all algorithms"), fitted on part of the training rows and scored on the rest, never on the [hold-out](#hold-out). The best trial is trained again and judged by the [promotion gate](#promotion-gate). See [user guide](user-guide.md#try-all-algorithms). |
| <a id="trigger"></a>**Trigger** | Why a job or version exists: `manual`, `api`, `schedule`, `drift` or `seed`. |
| <a id="viewer"></a>**Viewer** | Read-only role. |
| <a id="window"></a>**Window** | The time span of recent predictions a drift check looks at (`window_hours`, 24 by default). |
| <a id="worker"></a>**Worker** | The background process that claims and runs jobs and (in one instance) the policy scheduler. In dev mode it runs inside the API process. |
