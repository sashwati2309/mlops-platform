# Use cases

Who Driftwise is for, six concrete scenarios with the settings we would start from, and an
honest account of when you should pick something else.

> **Scope of v1.0.** Driftwise manages **classification models on tabular, numeric features**
> trained with scikit-learn (random forest, gradient boosting, logistic regression). Categorical
> inputs must be encoded to numbers before they reach Driftwise. Regression, images, text and
> LLMs are on the [roadmap](ROADMAP.md#post-v10-backlog-), not in the product today.

**Contents**

* [Who it is for](#who-it-is-for)
* [The loop every scenario uses](#the-loop-every-scenario-uses)
* Scenarios: [credit risk](#1-credit-risk-scoring-after-a-policy-change) ·
  [manufacturing quality](#2-manufacturing-quality-control-with-sensor-drift) ·
  [churn](#3-churn-prediction-with-seasonal-drift) ·
  [triage screening](#4-screening-support-after-a-data-collection-change-non-clinical) ·
  [fraud](#5-fraud-detection-with-adversarial-drift) ·
  [demand classes](#6-demand-level-classification-for-inventory)
* [Choosing policy settings](#choosing-policy-settings)
* [When not to use Driftwise](#when-not-to-use-driftwise)
* [How it compares](#how-it-compares)

---

## Who it is for

| Persona | Situation | What Driftwise gives them |
|---|---|---|
| **Solo ML engineer** | Owns a handful of models in production, no platform team, monitoring is "check the notebook when someone complains". | One `docker compose` stack with registry, serving, drift monitoring and retraining already wired together; a console to show stakeholders; an audit trail without extra work. |
| **Small data team** (2–10 people) | Several models, shared responsibility, needs review and rollback without building an internal platform. | Roles (viewer / editor / admin), a promotion gate with optional human review, one-click rollback, API keys for CI, and a shared activity log of who changed what. |
| **Platform team evaluating MLOps** | Comparing build-vs-buy for model lifecycle tooling. | A complete, readable reference implementation: MLflow aliases, a DB-backed job queue, a native drift engine, health probes and Prometheus metrics — small enough to read in an afternoon, documented with [ADRs](adr/). |
| **Educators and students** | Teaching or learning what "production ML" means beyond training. | A runnable closed loop with synthetic, controllable drift (`driftwise simulate --drift 0.8`), clear drift statistics, and a console that makes each step visible. |

## The loop every scenario uses

Every scenario below uses the same building blocks; only the configuration changes.

1. **Serve** the champion through `POST /models/{name}/predict`; every request is logged.
2. **Collect ground truth** with `POST /predictions/{id}/feedback` when the outcome is known.
3. **Check drift** on a schedule: recent inputs vs the reference data (KS, PSI, JS per feature).
4. **Retrain on production data** automatically when the dataset drifts (reference + labelled
   production rows, production capped at 70 % of the training frame).
5. **Gate** the candidate against the champion on the same held-out rows; promote automatically
   or leave it as a challenger for review.
6. **Roll back** in one click if something looks wrong; everything is recorded in the activity log.

---

## 1. Credit-risk scoring after a policy change

**Problem.** A lender scores loan applications as *low / medium / high risk*. Marketing launches
a campaign aimed at younger applicants and the minimum loan amount is lowered. Within weeks, the
distribution of income, loan amount and credit history length shifts. Defaults (the ground
truth) arrive 3–12 months later, so accuracy cannot be measured quickly.

**How Driftwise handles it**

1. Register the model on the historical, approved training data: upload the CSV, then pick it
   in **Create model** with its target column (or `POST /models` with `dataset: "dataset:<id>"`
   and `target`). Encode categorical fields first — columns that are not numeric are ignored, and
   the console names them.
2. The decision service calls `predict` with an API key and stores the returned prediction `id`
   next to the application.
3. A daily scheduled **drift check** flags `loan_amount` and `applicant_age` (high PSI) within a
   week of the campaign. Because labels are months away, **prediction drift** — more applicants
   classified *high risk* — is the early signal.
4. With auto-retrain on but **auto-promote off**, the drift creates a challenger once enough
   outcomes have arrived. Risk analysts **compare** it with the champion (metric deltas, feature
   importance), and an editor **promotes** it with a written reason.
5. The **activity log** and version tags (`promoted_by`, `promoted_at`, reason, trigger) give the
   model-risk team the paper trail of what changed and why.

**Configuration to start from**

| Setting | Value | Why |
|---|---|---|
| Check interval / window | 1440 min / 168 h (7 days) | Application volume is modest; weekly windows are stable. |
| Minimum samples | 500 | Avoid alarms on thin weekends. |
| PSI / KS p-value / drift share | 0.2 / 0.01 / 0.3 | Act when a third of the features move. |
| Auto-retrain / auto-promote | on / **off** | Credit decisions need human sign-off. |
| Metric / minimum improvement | `roc_auc_ovr` / 0.01 | Ranking quality matters more than raw accuracy for risk tiers. |

**Watch out for**

* Delayed labels: a retrain soon after drift learns from few production rows. Use **Force
  retrain** later, once outcomes have accumulated, rather than relying on the first automatic run.
* A policy change is a *known* shift. If the new population is the intended one, review it and
  **set a new reference dataset** deliberately instead of retraining repeatedly.
* Fairness, adverse-action explanations and regulatory model validation are outside Driftwise;
  use it as the lifecycle tool, not as the validation record.

## 2. Manufacturing quality control with sensor drift

**Problem.** A plant classifies parts as *pass / rework / scrap* from vibration, temperature and
pressure readings. A sensor is recalibrated during maintenance and its readings shift by a few
units. The model starts sending good parts to rework. Inspectors confirm the true class of a
sample of parts at the end of each shift.

**How Driftwise handles it**

1. The line controller calls `predict` for each part (`latency_ms` and Prometheus histograms show
   the serving cost); inspectors' results go to `POST /models/{name}/feedback` in bulk per shift.
2. An hourly **drift check** over a 4-hour window flags the recalibrated sensor — one feature with
   a very high PSI, visible as a bright row in the **feature × time heatmap**.
3. Live accuracy on the model overview drops at the same time, confirming the drift hurts.
4. **Auto-retrain** trains on reference + the labelled post-maintenance parts; the gate re-scores
   the champion on the same new hold-out, where it now performs poorly, so the candidate is
   **promoted automatically** and serving switches within seconds.
5. This is exactly the *measurement drift* the built-in simulator models
   (`driftwise simulate MODEL --drift 0.6 --features sensor_x`), so you can rehearse it first.

**Configuration to start from**

| Setting | Value | Why |
|---|---|---|
| Check interval / window | 60 min / 4 h | Fast detection on a high-volume line. |
| Minimum samples | 300 | Plenty of parts per window. |
| PSI / KS p-value / drift share | 0.25 / 0.01 / **0.2** | One sensor out of five is enough to act. |
| Auto-retrain / auto-promote | on / on | Fast recovery; the gate protects against regressions. |
| Metric / minimum improvement | `recall_macro` / 0.01 | Missing scrap is costlier than extra rework. |

**Watch out for**

* A **broken** sensor (stuck values, zeros) is a data-quality incident, not drift to learn from.
  Investigate before letting a retrain absorb it; turn auto-promote off during maintenance windows.
* Keep the label sample representative; labelling only the parts the model flagged biases training.

## 3. Churn prediction with seasonal drift

**Problem.** A subscription business classifies customers as *likely to churn / stay* from
usage, support tickets and tenure. Usage drops every summer and in December, then recovers.
Retraining on every seasonal dip would teach the model that summer behaviour means churn.

**How Driftwise handles it**

1. Daily scoring through the API; churn outcomes are labelled 30 days later.
2. Drift checks on a 7-day window will show **recurring** seasonal shifts in the drift-share
   timeline — the pattern is visible across past reports.
3. Keep **auto-retrain off**; review drift reports weekly. When a change is genuine (a pricing
   change, a new product tier), launch a **Retrain pipeline** with *Force retrain*, compare and
   promote.
4. Better still, make the reference data seasonal: upload a dataset that covers a full year and
   **set it as the reference**, so normal seasonality is no longer "drift".

**Configuration to start from**

| Setting | Value | Why |
|---|---|---|
| Check interval / window | 1440 min / 168 h | Weekly behaviour, checked daily. |
| PSI / KS p-value / drift share | 0.25 / 0.01 / 0.5 | Tolerant of normal fluctuation. |
| Auto-retrain / auto-promote | **off** / off | Seasonal shifts should not trigger retraining by themselves. |
| Metric | `f1_macro` | Churners are the minority class; accuracy hides poor recall. |

**Watch out for**

* Class imbalance: accuracy can look fine while the model misses most churners. Gate on F1.
* Label delay means live accuracy lags a month behind; read it as a trend, not an alarm.

## 4. Screening support after a data-collection change (non-clinical)

> This scenario is about **operational monitoring of a decision-support model**. Driftwise is not
> a medical device, provides no clinical validation, and must not be used to make or automate
> clinical decisions.

**Problem.** A hospital research team uses a model to prioritise which records a specialist
should review first (the demo's *breast cancer screening* model shows the shape of such a model:
30 numeric measurements, two classes). The imaging vendor updates its measurement software, and
several measurements are now computed slightly differently.

**How Driftwise handles it**

1. The drift check after the update flags a group of related measurement features at once; the
   per-feature histograms show a systematic offset rather than a change in patients.
2. Because the cause is a **data-collection change**, the team does not retrain immediately.
   They confirm the cause, collect specialist-reviewed labels for the new software version, and
   upload a new labelled dataset.
3. **Auto-promote stays off**. A retrain on the new data produces a challenger; the team compares
   it, documents the decision, and an editor promotes it. The activity log, version tags and the
   MLflow run record what was trained on which data.
4. Viewer accounts let clinicians and auditors see the monitoring and history without being able
   to change anything.

**Configuration to start from**

| Setting | Value | Why |
|---|---|---|
| Check interval / window | 1440 min / 168 h | Low volume. |
| Minimum samples | 100 | Avoid false alarms on small windows (the demo uses 100). |
| PSI / KS p-value / drift share | 0.25 / 0.01 / 0.3 | Act when a group of measurements moves. |
| Auto-retrain / auto-promote | off / **off** | Every model change needs documented human review. |
| Metric | `recall_macro` | Missing positives is the costly error. Policies have no absolute floor setting in v1.0, so enforce a minimum in the human review. |

**Watch out for**

* Driftwise records lifecycle events; it does not replace your organisation's validation,
  ethics approval or regulatory processes, and it stores prediction inputs in its database —
  apply your data-protection rules (access control, retention, de-identification) to it.
* Keep the reference data from the old software version until the new one is validated, so the
  drift reports stay meaningful.

## 5. Fraud detection with adversarial drift

**Problem.** A payments team classifies transactions as *legitimate / review / block*. Fraudsters
adapt: when a pattern gets blocked, they change amounts, timing and merchant mix. Drift here is
deliberate, fast and often concentrated in a few features. Chargebacks (ground truth) arrive in
days to weeks; analysts label reviewed cases within hours.

**How Driftwise handles it**

1. Real-time scoring via `predict` with an API key; analyst decisions on reviewed transactions
   go back as **feedback** quickly, chargebacks later.
2. Short drift windows catch new patterns early; the **prediction drift** entry shows a sudden
   change in the *review* / *block* mix even before labels exist.
3. **Auto-retrain** with *Learn from production* keeps the model current on analyst-labelled
   cases; the **promotion gate** with a meaningful minimum improvement prevents churn between
   near-identical models.
4. If a new champion causes a spike in false positives, **Rollback** restores the previous one
   in one click while the team investigates.
5. Prometheus metrics (`driftwise_drift_share`, `driftwise_dataset_drift`,
   `driftwise_predictions_total`, `driftwise_prediction_latency_seconds`) feed existing alerting
   (for example Alertmanager) until Driftwise ships native alerts.

**Configuration to start from**

| Setting | Value | Why |
|---|---|---|
| Check interval / window | 15–30 min / 2–6 h | Adversaries move fast. |
| Minimum samples | 1000 | High volume; keep statistics stable. |
| PSI / KS p-value / drift share | 0.2 / 0.01 / **0.15** | A shift in a few key features matters. |
| Auto-retrain / auto-promote | on / on (with review of the activity feed) | Speed matters; rollback is the safety net. |
| Metric / minimum improvement | `recall_macro` or `f1_macro` / 0.005 | Balance catching fraud with customer friction. |

**Watch out for**

* **Label bias:** analysts only label transactions the model sent to review, so production
  feedback over-represents those. Mix in random audits.
* Adversaries can probe a model that adapts too quickly. Keep the 70 % production cap and the
  gate; consider auto-promote off for the *block* model.
* Very high request rates belong behind several API replicas and a managed Postgres — see
  [sizing](deployment.md#sizing).

## 6. Demand-level classification for inventory

**Problem.** A retailer classifies each product-store-week as *low / normal / high demand* to set
replenishment. A new store format and a competitor opening change footfall patterns in some
regions. Ground truth (actual sales class) is known one week later — fast, complete labels.

**How Driftwise handles it**

1. A weekly batch job sends all product-store rows to `predict` in batches of up to 1,000 rows
   and, the following week, posts the actual classes with bulk feedback.
2. Because labels are complete and quick, **live accuracy** is reliable and is the primary
   signal; drift reports explain *which* inputs moved (footfall, promotions, price index).
3. **Auto-retrain and auto-promote** are safe defaults here: the gate compares candidates on
   recent labelled weeks, and a bad candidate is rejected automatically.
4. Comparing versions shows feature importance shifting toward the new drivers (for example
   competitor distance), which is useful to share with the merchandising team.

**Configuration to start from**

| Setting | Value | Why |
|---|---|---|
| Check interval / window | 1440 min / 168 h | Weekly batches. |
| Minimum samples | 1000 | Thousands of rows per batch. |
| PSI / KS p-value / drift share | 0.2 / 0.05 / 0.5 | Defaults work with complete labels. |
| Auto-retrain / auto-promote | on / on | Labels are fast and complete; the gate is enough protection. |
| Metric / minimum improvement | `accuracy` or `f1_macro` / 0.005 | |

**Watch out for**

* "Demand" is naturally a regression problem; v1.0 supports it as classification into bands.
  Choose band edges that matter to the business.
* Promotions and holidays are known in advance: include them as features rather than letting
  them show up as drift.

---

## Choosing policy settings

| If your… | Then… |
|---|---|
| windows hold only a few hundred rows | use a stricter KS p-value (0.01) and a higher PSI threshold (0.25), and raise *minimum samples*. |
| labels take weeks or months | rely on prediction drift and feature drift for alerts, keep auto-promote off, and retrain once outcomes accumulate. |
| labels are fast and complete | auto-retrain + auto-promote is reasonable; the gate and rollback protect production. |
| a few features matter most | lower the *dataset drift share* (0.15–0.3) so one or two drifting features trigger action. |
| model changes need sign-off | auto-promote off: candidates wait as challengers, and promotions record who and why. |
| a shift is expected and permanent | review it, then **set a new reference dataset** instead of retraining repeatedly. |
| classes are imbalanced | gate on `f1_macro` or `recall_macro`, not accuracy. |

Thresholds are explained in the [user guide](user-guide.md#monitoring-drift) and, with the maths,
in [ML core](ml-core.md#7-drift-detection).

## When not to use Driftwise

Be clear-eyed about the current scope:

* **Non-tabular data** — images, audio, free text, embeddings and LLM outputs need different
  drift statistics and model types. Not supported in v1.0.
* **Regression, ranking, forecasting** — v1.0 supports classification only (bands are a
  workaround, not a substitute).
* **Models trained outside Driftwise** — Driftwise trains its own scikit-learn pipelines; it does
  not yet import arbitrary models (PyTorch, XGBoost, a vendor model) for serving.
* **Huge scale** — the built-in serving path writes one database row per request and targets
  tens of requests per second on a single VM. Thousands of requests per second, multi-region
  serving, GPUs or distributed training call for dedicated serving and streaming infrastructure.
* **Strict regulatory validation** — Driftwise gives you an audit trail and human-in-the-loop
  promotion, but it is not a validated system (GxP, medical-device or banking model-risk
  frameworks); treat it as tooling inside such a process, not as the process.
* **Notifications out of the box** — there are no Slack, email or webhook alerts yet; use the
  Prometheus metrics with your alerting stack, or poll `GET /events`.
* **Multi-tenant SaaS** — one installation is one workspace; there is no tenant isolation or SSO
  in v1.0.

## How it compares

| Capability | **Driftwise** | MLflow alone | Evidently alone | Full cloud suites (SageMaker, Vertex AI, Azure ML) |
|---|---|---|---|---|
| Experiment tracking & registry | ✅ (MLflow inside, aliases) | ✅ | — | ✅ |
| Model serving | ✅ built-in, hot reload of the champion | ⚠️ `mlflow models serve`, no logging or reload | — | ✅ managed endpoints |
| Prediction log + ground-truth feedback | ✅ | — | — (you bring the data) | ✅ (varies; extra setup) |
| Feature drift (KS, PSI, JS) with history | ✅ native, stored, scheduled | — | ✅ rich reports and tests | ✅ model monitoring add-ons |
| Drift → retrain on production data → gate → promote | ✅ automatic, one product | — (build it yourself) | — | ⚠️ possible with pipelines you assemble |
| Promotion gate & one-click rollback | ✅ | ⚠️ aliases, logic is yours | — | ⚠️ pipeline conditions you configure |
| Web console for the whole lifecycle | ✅ | ⚠️ tracking/registry UI | ⚠️ reports UI | ✅ |
| Roles, API keys, audit log | ✅ | ⚠️ auth plugins vary | — | ✅ (cloud IAM) |
| Self-hosted, one command, no cloud account | ✅ | ✅ | ✅ | — |
| Data types and tasks | ⚠️ tabular classification (v1.0) | ✅ any | ✅ tabular, text, LLM | ✅ any |
| Scale | ⚠️ single VM / small team | ✅ | ✅ | ✅ |
| Cost | free to self-host | free | free (OSS) | pay per use |

✅ built in · ⚠️ partial or needs work · — not provided

**In short:** pick **MLflow alone** if you only need tracking and a registry, **Evidently** if you
want the richest drift reports inside your own pipelines, and a **cloud suite** for scale and
managed infrastructure. Pick **Driftwise** when you want the *whole loop* — serving, feedback,
drift, retraining and gated promotion — working together on your own machine today, with a
console your team can use.
