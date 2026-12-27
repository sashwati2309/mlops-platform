# User guide

How to use Driftwise, screen by screen: what each part is for, how to use it step by step, what it
needs (your [role](#signing-in-and-roles) and, for optional parts, a [feature switch](#features)),
and what to watch out for. The API and command-line equivalents are given where you will want to
automate a step; the [API guide](api.md) has every endpoint.

> **Before you start:** run the stack with demo data (`make demo` or `.\scripts\dev.ps1 demo`,
> see the [setup guide](setup-guide.md)) and open <http://localhost:3000>. Without Docker,
> `make dev-demo` (Windows: `.\scripts\dev.ps1 dev-demo`) seeds the same demo story and serves
> the console on <http://localhost:5173>. Screenshots show the console in the light or dark
> theme, following your system setting. Many were captured from the console's built-in mock data
> (`npm run dev:mock`), which has a third model, a wine classifier, that the Docker demo seed does
> not create, so names and numbers in your demo can differ.

**Contents**

**Get started**
* [Tour in 10 minutes](#tour-in-10-minutes) · [The closed loop by hand](#the-closed-loop-by-hand)
* [Concepts in one minute](#concepts-in-one-minute)
* [Signing in and roles](#signing-in-and-roles) · [Finding your way around](#finding-your-way-around)

**See what is happening**
* [Overview](#overview) · [System map](#system-map) · [Live](#live)
* [Monitoring drift](#monitoring-drift) · [When live accuracy falls](#when-live-accuracy-falls)
* [Simulate drift](#simulate-drift)

**Build models**
* [Models](#models): [registering](#registering-a-model), [detail](#model-detail), [archiving](#archiving-a-model)
* [Training a version](#training-a-version) · [Try all algorithms](#try-all-algorithms)
* [Data checks before training](#data-checks-before-training)
* [Reading a version](#reading-a-version) · [Lineage](#lineage) · [Model cards](#model-cards)
* [Comparing versions](#comparing-versions) · [Experiments and runs](#experiments-and-runs)
* [Datasets](#datasets)

**Approve and serve**
* [Promotion gate, promote and rollback](#promotion-gate-promote-and-rollback)
* [Shadow tests](#shadow-tests) · [Automation policies](#automation-policies)
* [Serving predictions](#serving-predictions) · [Why this prediction?](#why-this-prediction)
* [Batch predictions](#batch-predictions) · [Sending ground-truth feedback](#sending-ground-truth-feedback)

**Connect your own tools**
* [Connecting your own programs](#connecting-your-own-programs): [access levels](#access-level-and-expiry), [Python client](#python-client)
* [Asking an AI tool](#asking-an-ai-tool) (MCP server)

**AI help in the console**
* [AI in the console](#ai-in-the-console): [AI connection](#ai-connection), [Insights](#insights),
  [Assistant](#assistant), [What is shared, and the limits](#what-is-shared-and-the-limits)

**Run the workspace**
* [Jobs and logs](#jobs-and-logs) · [Activity log](#activity-log) · [Alerts](#alerts)
* [Features](#features) · [Settings](#settings) · [Notebooks](#notebooks)
* [Keyboard shortcuts](#keyboard-shortcuts)

**When something goes wrong**
* [Troubleshooting](#troubleshooting)

---

## Tour in 10 minutes

A quick look at everything that matters, with the demo data and the **Simulate drift** button. The
demo tells a story: the **Iris classifier** was trained, a weaker candidate was rejected, then the
petal measurements in production started to drift, live accuracy fell, and Driftwise retrained
on labelled production data and promoted the result. In this tour you make it happen again and
watch each step.

**1. Start and sign in (1 min).** Run `make demo` (Windows: `.\scripts\dev.ps1 demo`), open
<http://localhost:3000> and sign in as `admin@driftwise.dev` / `driftwise`. The demo also has
`editor@driftwise.dev` and `viewer@driftwise.dev` with the same password, if you want to see what
the other [roles](#signing-in-and-roles) see.

**2. Read the overview (1 min).** The [Overview](#overview) shows traffic, latency, drift alerts and
live accuracy, the **closed-loop strip** (Train → Promote → Serve → Monitor → Retrain) with the last
time each step ran, and one health card per model.

**3. Open the system map (1 min).** Choose **System map** in the sidebar. The boxes are the loop:
data, training, approval gate, serving, monitoring, retraining. Pick **Iris classifier** at the top
right; every box now speaks about that model. See [System map](#system-map).

**4. Simulate drift (3 min).** Press **Simulate drift**, choose **Strong** and **Start simulation**.
A panel with four steps appears on the map: drifted traffic is sent, a drift check runs, a retrain
learns from the labelled answers, and the approval gate decides. Open **Live** in a second tab to see
the requests arrive and the right-answer share move. See [Simulate drift](#simulate-drift).

**5. Read the drift report (1 min).** In the panel, open the drift report. The button moves every
input, so most features are flagged: their PSI is above the threshold, and the histograms show
production values shifted away from the training data. The *Simulated traffic* banner says where the traffic
came from. See [Reading a drift report](#reading-a-drift-report).

**6. Watch the gate decide (1 min).** Open the retrain job from the panel. The logs stream live, and
the **promotion decision** card says why the new version was promoted or held back, with every
guardrail check. See [Promotion gate](#promotion-gate-promote-and-rollback).

**7. Look at the new version (1 min).** On the model's **Versions** tab, open the new version: its
scores, its [lineage](#lineage) from data to drift reports, and its [model card](#model-cards).
Tick two versions and press **Compare** to see the scores side by side and how feature importance
moved.

**8. Check the audit trail (1 min).** **Activity** lists what just happened, marked "(simulated)"
where the traffic was made up. To undo the promotion, press **Rollback** on the model page.

**Next, if you have a few more minutes:**

* Switch on **Insights** and **AI assistant** under **Settings → Features**. Insights work at once
  with rule-based notes; connect an AI service under **Settings → AI** for written notes and for the
  assistant. See [AI in the console](#ai-in-the-console).
* Open **Connect**, create a key and run the ready-made code against the Iris classifier. See
  [Connecting your own programs](#connecting-your-own-programs).
* Start a [shadow test](#shadow-tests) of a version, or launch **Try all algorithms** under
  **Jobs → Launch job**.

## The closed loop by hand

<a id="your-first-closed-loop-in-10-minutes"></a>

The same loop as in the tour, one step at a time, without the **Simulate drift** button: you send
the traffic, run the check and read each result yourself.

In the demo, the **Iris classifier**'s petal measurements have drifted. You trigger the loop yourself:

**1. Sign in and read the overview (1 min).** Sign in as `admin@driftwise.dev` / `driftwise`.
The **Overview** shows traffic, latency, drift alerts and live accuracy. Note the **closed-loop
strip** (Train → Promote → Serve → Monitor → Retrain) with the last time each step ran, and the
Iris classifier marked **drifting** in the model health grid.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/overview-dark.png">
  <img src="assets/screenshots/overview-light.png" alt="Overview dashboard with KPIs, the closed-loop strip, traffic charts and model health">
</picture>

**2. See the drift (2 min).** Open **Monitoring** in the sidebar and click the latest report for
the Iris classifier. `petal_length` and `petal_width` are flagged: their PSI is far above the
threshold and the histograms show production values (current) shifted right of the training
data (reference). The sepal features are stable.

**3. Make a prediction and correct it (1 min).** Open **Playground**, pick *Iris classifier*,
press **Drifted sample** and then **Predict**. You get a class, the probabilities and the model
version that answered. Under *Was this prediction right?* record the true label — this is the
ground truth that retraining learns from.

**4. Send drifted traffic (1 min).** Go to **Jobs → Launch job**, choose **Simulate traffic**,
model *Iris classifier*, about 300 requests, drift `0.8`, drift features `petal_length` and
`petal_width`, label fraction `0.5`, and launch. The job sends the traffic through the real
serving path and labels half of it. (In the Docker demo the `simulator` service also sends
light traffic continuously.)

**5. Run a drift check (1 min).** Open **Models → Iris classifier** and press **Run drift check**.
A `drift_check` job starts; when it succeeds, a new report appears on the *Monitoring* tab. With
**Retrain on drift** enabled in the model's policy, the check also queues a
**`retrain_pipeline`** job with trigger `drift`.

> On a freshly seeded demo the check queues the retrain: the seeded drift retrain is days old and
> the scheduler waits one interval before its first check. If no retrain is queued — for example
> when you repeat the tutorial — a drift-triggered retrain already succeeded inside the policy
> window (a cooldown that stops a persisting shift from retraining on every check). Launch a
> **Retrain pipeline** job with **Force retrain** instead.

**6. Watch the retrain and the gate (2 min).** Open the retrain job from **Jobs**. Logs stream
live: the training frame (reference rows plus labelled production rows), the training run, the
evaluation, and the **promotion decision** card — for example `beats_champion` with accuracy
0.94 against the champion's 0.73, `did_not_beat_champion`, or `guardrail_failed` when the
candidate wins on accuracy but its log loss or ROC AUC got worse by more than the policy allows
(the card lists every guardrail check). The champion is re-scored on the candidate's own
hold-out data, so the comparison is fair.

**7. Check the result (1 min).** Back on the model, the **Versions** tab shows the new version.
If it was promoted it carries the `champion` alias and the previous champion carries
`previous`; otherwise it is `rejected` (or waits as `challenger` if auto-promote is off). Tick
two versions and press **Compare** to see metric deltas and how feature importance shifted
toward the drifted features.

**8. Read the audit trail (1 min).** **Activity** lists everything that just happened — drift
detected, retraining triggered, model trained, promoted or rejected — with who or what did it.
If you want to undo a promotion, **Rollback** on the model page points `champion` back to
`previous` in one click.

That is the closed loop: **serve → collect feedback → detect drift → retrain on production
data → gate → promote → serve**. The same steps from a terminal:

```bash
driftwise simulate iris-classifier --n 400 --drift 0.8 --features petal_length,petal_width
driftwise drift iris-classifier --window-hours 1     # detects drift, queues retrain_pipeline
driftwise worker --once --no-scheduler               # runs the retrain; the gate decides
```

If the drift check prints `"retrain_job_id": null`, the cooldown is active (a drift retrain already
succeeded inside the window); `driftwise train iris-classifier` trains on reference + feedback and
applies the gate right away — in our dry run it reported `beats_champion`, accuracy 0.9375 against
the champion's 0.925 on the same 80-row hold-out, trained with 228 production rows.

(In Docker, prefix them with `docker compose exec api`, for example
`docker compose exec api driftwise drift iris-classifier --window-hours 1`; the worker
container picks up queued jobs by itself.)

---

## Concepts in one minute

| Term | Meaning in Driftwise |
|---|---|
| **Model** | A named classifier with a schema (numeric features, target, class names), a reference dataset and an automation policy. Its name equals the MLflow registered-model name. |
| **Version** | One training run registered in MLflow. Status `candidate`, `champion`, `archived` or `rejected`. |
| **Champion / challenger / previous** | MLflow **aliases**: the version serving traffic, the newest candidate awaiting a decision, and the champion before the current one (the rollback target). |
| **Reference data** | The curated training data that drift is measured against. It is never overwritten silently; you change it explicitly. |
| **Feedback** | The true label attached to a logged prediction. Feedback powers live accuracy and retraining on production data. |
| **Drift check** | A comparison of recent production inputs (a time window) with the reference data, per feature, using KS, PSI and JS. |
| **Policy** | Per-model automation: when to check drift, the thresholds, whether to retrain and promote automatically. |
| **Job** | Background work (train, drift check, retrain pipeline, simulate traffic) run by the worker, with logs and a result. |

More terms in the [glossary](glossary.md); the maths behind them in [ML core](ml-core.md).

## Signing in and roles

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/login-dark.png">
  <img src="assets/screenshots/login-light.png" alt="Sign-in page with the animated closed-loop illustration">
</picture>

Sign in with your email and password. In demo mode the page offers the demo accounts. Sessions
last 12 hours by default; when a session expires you are returned to the sign-in page with a
notice and, after signing in, to the page you were on. After five wrong passwords for the same
email within five minutes, sign-in pauses for that email and address (the form counts down
until you can try again). Changing a password signs that user out of every existing session.

**Passwords.** Change your own password under **Settings → Profile → Change password**: enter
the current password and the new one (at least 8 characters, different from the current one)
twice; a strength meter guides you. Your session continues with a fresh token, and every other
session of yours is signed out. An admin can set a new password for someone else with
**Reset password** in [Settings → Users](#settings) (there is a **Generate** button for a random
one; pass it on securely), and an operator can run `driftwise reset-password EMAIL` on the
server. Every change is recorded as `user.password_changed` in the activity log.

| Role | Can |
|---|---|
| **viewer** | See everything: models, versions, experiments, jobs and logs, drift reports, predictions, datasets, activity; change their own password. Pages explain why an action is unavailable (for example, the playground says that sending predictions needs the Editor role). |
| **editor** | Everything a viewer can, plus create and train models, promote and roll back, predict and send feedback, upload datasets and set references, edit policies, launch and cancel jobs, manage their own API keys. |
| **admin** | Everything, plus manage users (including resetting passwords) and alert channels, delete datasets and see every API key. |

Buttons you are not allowed to use are hidden or disabled with an explanation, and the API
enforces the same rules (`403 forbidden` with the required role). The bootstrap admin is created
from `DRIFTWISE_ADMIN_EMAIL` / `DRIFTWISE_ADMIN_PASSWORD` on first start; add more people under
[Settings → Users](#settings) or with `driftwise create-user EMAIL --role editor`.

## Finding your way around

The sidebar groups pages by what you are doing:

| Group | Pages |
|---|---|
| — | **Overview**, **System map**, **Live** |
| Build | **Models**, **Experiments**, **Datasets** |
| Operate | **Jobs**, **Monitoring**, **Playground**, **Connect** |
| Workspace | **Activity**, **Settings** |

The top bar shows breadcrumbs, a health dot (database, MLflow and worker status), **Ask** (the
[assistant](#assistant), while it is switched on), the theme switch and your user menu. Pages whose
part is [switched off](#features) leave the sidebar and the command palette. The sidebar collapses to icons (the choice is remembered) and
becomes a drawer on phones. Press **⌘K** (macOS) or **Ctrl+K** to open the command palette and
jump to any page or model, run an action, or switch theme.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/command-palette-dark.png">
  <img src="assets/screenshots/command-palette-light.png" alt="Command palette listing pages, models and actions">
</picture>

## Overview

**Needs:** any role.

The landing page answers "is everything healthy?" at a glance.

* **KPI cards** — predictions and p95 latency over 24 hours, drift alerts and live accuracy over
  7 days, each with a sparkline and the change against the previous period. (Running jobs show
  as a badge next to **Jobs** in the sidebar.)
* **Closed-loop strip** — Train → Promote → Serve → Monitor → Retrain, with when each step last
  happened and how often drift checks run (taken from the models' policies, for example
  "2 models · every 1h–2h"). A quick way to see that automation is alive.
* **Autopilot badge** — *Autopilot on* when every model retrains on drift and promotes
  automatically, *Autopilot · 1 of 2 models* when only some do, *Autopilot off* when none
  retrains automatically. Hover it for the details.
* **Traffic** — requests and latency as two synchronised charts.
* **Model health** — one card per model with its drift status (`healthy`, `warning`, `drifting`,
  `unknown`), champion version and a 14-day live-accuracy sparkline.
* **Recent activity** — the latest events; click through to the [activity log](#activity-log).

## System map

**Needs:** any role; the switch `system_map` (on by default). **Simulate drift** on the map needs the Editor role.

The map shows where your models are and what is happening now. Use it to get your bearings, or to
show the product to someone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/map-dark.png">
  <img src="assets/screenshots/v11/map-light.png" alt="System map with the loop from data to retraining, the state of each box and the platform row">
</picture>

1. Open **System map** below Overview. The boxes follow the loop: **Data → Training → Approval gate →
   Serving → Monitoring → Retraining**, and back to data.
2. Read a box: its state is at the top right, its key number below. The line of text in the middle
   names the most important thing right now, for example a training or a drifting model.
3. Select a box to open its page. While a job runs, its box opens that job.
4. Pick a model at the top right to see only that one. The choice is in the address, so you can share
   the link.
5. Switch on **Lineage layer** (when the feature `lineage` is on) to trace that model's versions from
   their data to their drift reports, see [Lineage](#lineage).

A line between two boxes moves only while something really moves: a job runs, predictions arrive, or a
version was trained or promoted in the last minute. Lines stand still when you press **Pause** or when
your system asks for less motion. On a phone the map is a list in the same order.

The row at the bottom shows what everything runs on: API, database, MLflow and worker. If object
storage has a console address, it is listed too, but Driftwise does not check whether it is up.

## Live

**Needs:** any role; the switch `live` (on by default).

The Live page shows what your models are doing now. It updates every two seconds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/live-dark.png">
  <img src="assets/screenshots/v11/live-light.png" alt="Live page with predictions per second, latency, right answers, charts of the last five minutes and the newest predictions">
</picture>

1. Open **Live** below System map, and pick a model or keep **All models**.
2. The tiles show **predictions per second** (mean of the last minute), **latency** (last five
   minutes), **right answers** (share of the predictions with a known true answer that were right) and
   **running jobs**.
3. The charts show the last five minutes. Below them are the newest predictions: a tick or a cross
   appears once the [true answer](#sending-ground-truth-feedback) has been sent.
4. Press **Pause** to hold the page still while you read. The page also rests while its tab is hidden.

**Limits**

* Right answers covers the newest 1,000 answers checked in the last 24 hours.
* Requests that failed are not stored, so the page shows no error share. Operators find failed requests
  in the [Prometheus metrics](api.md).
* Data is two to three seconds old, more when the database is very busy.

## Monitoring drift

**Needs:** any role to look; the Editor role to run a check now.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/monitoring-dark.png">
  <img src="assets/screenshots/monitoring-light.png" alt="Fleet monitoring with drift status, drift share sparklines and drift share by model">
</picture>

**Monitoring** shows the fleet: drift KPIs, a table with each model's drift status, drift share,
last check and a drift-share sparkline, and a chart comparing drift share across models. A model's
own **Monitoring** tab adds the drift-share timeline and the feature × time heatmap, which makes it
easy to see *when* and *which* features started moving.

### What a drift check does

It takes the model's **reference data** and the inputs of the predictions made in the last
**window** (24 hours by default, at least **min samples** rows), and compares them feature by
feature with three statistics:

| Statistic | In plain words | Rule of thumb |
|---|---|---|
| **PSI** — Population Stability Index | Splits the reference into ten equal-population bins and measures how much the share of production data in each bin moved. 0 means identical. | < 0.1 stable · 0.1–0.2 moderate · > 0.2 significant |
| **KS** — Kolmogorov–Smirnov test | The largest gap between the two cumulative distributions, with a p-value: a small p-value means "unlikely to be the same distribution". Very sensitive on large samples. | p < 0.05 suggests a change |
| **JS** — Jensen–Shannon distance | A symmetric, bounded (0–1) distance between the two histograms. Used for colour scales. | closer to 1 = more different |

A **feature drifts** when PSI ≥ the PSI threshold (0.2), or when the KS p-value is below its
threshold (0.05) **and** PSI is at least 0.1 — the PSI guard stops KS from flagging tiny,
irrelevant shifts on big windows. The **dataset drifts** when the share of drifted features
reaches the drift-share threshold (50 %). The check also compares the distribution of
**predicted classes** (prediction drift) — useful when labels are slow to arrive — reported
separately.

### Reading a drift report

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/drift-report-dark.png">
  <img src="assets/screenshots/drift-report-light.png" alt="Drift report with per-feature PSI, KS and JS and reference versus current histograms">
</picture>

A report shows the window, the rows compared, the drift share and verdict, then one card per
feature with PSI, KS statistic and p-value, JS distance (each with a tooltip explaining the
threshold), an overlaid **reference vs current histogram** and summary statistics (mean, standard
deviation, quartiles) side by side. Filter to drifted features only. *How to read this report*
explains the statistics in the page itself.

Run a check now with **Run drift check** on the model (editor), or via
`POST /api/v1/models/{name}/drift/check`, or `driftwise drift NAME --window-hours 6`. Scheduled
checks run according to the policy.

## When live accuracy falls

**Needs:** the switch `accuracy_alerts` (on by default) and ground-truth feedback; the Editor role for **Check now** and the policy.

Drift says that the *inputs* changed. It does not say whether the *answers* got worse: a model can
cope with a shift, and it can also get worse while every input still looks familiar. When the
predictions get ground-truth labels ([feedback](#sending-ground-truth-feedback)), Driftwise also
checks how often the champion was right, and alerts or retrains when that falls. This is the part
**Accuracy alerts** (`accuracy_alerts`, on by default) under [Features](#features).

**How a check decides.** On the same schedule as the drift checks, an `accuracy_check` job counts
the labelled predictions **of the current champion** made in the last *accuracy window* (24 hours
by default) and the share that was right: the live accuracy. It is **low** when it falls below the
threshold, which is the stricter of two rules:

* **Allowed drop** (on by default, 5 points): at most this far below the accuracy the champion
  reached on its hold-out data when it was trained. A champion with 96 % offline is low below 91 %.
* **Absolute floor** (off by default): never below this value, whatever the champion reached
  offline.

With both rules on, the higher threshold counts. **Too few labels decide nothing:** with fewer than
the *minimum labels* (30) the check is recorded as "too few labels" and the state stays as it was.
Predictions of older versions do not count, so a new champion starts with a clean slate instead of
carrying the mistakes of the version it replaced.

**What happens.** Driftwise records `accuracy.dropped` when the state turns low, and
`accuracy.recovered` when a later check is at or above the threshold again; nothing in between, so
a model that stays low does not alert at every check. The policy's **When it falls** setting
decides the rest:

| Choice | Effect |
|---|---|
| **Alert** (default) | `accuracy.dropped` is a *warning*: [alert channels](#alerts) with the default filter send it. |
| **Retrain** | A `retrain_pipeline` job with the trigger `accuracy` is queued; the event is recorded as *info*, so nobody is paged. |
| **Alert and retrain** | Both. |

An accuracy retrain trains without a drift check first (the fall in accuracy is the reason), and the
new version shows *Accuracy* as its trigger. It goes through the [promotion gate](#promotion-gate-promote-and-rollback)
like any other version. No retrain is queued while a training or retrain of the model is queued or
running, nor within one accuracy window after a drift or accuracy retrain succeeded: the labels of
the window mostly came before that retrain, so retraining again would learn nothing new.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/accuracy-dark.png">
  <img src="assets/screenshots/v11/accuracy-light.png" alt="Live accuracy card on the Monitoring tab with the latest check, the threshold and a chart of every check">
</picture>

**Where to see it.**

* The model page shows **Accuracy OK**, **Accuracy low** or **Accuracy unknown** next to the drift
  status; hover it for what it means.
* The model's **Monitoring** tab has a **Live accuracy** card: the latest check, the threshold, the
  labels counted and how many are needed, and a chart of every check against its threshold.
  Hollow points had too few labels. **Check now** (editors) queues a check at once.
* The **Live accuracy** chart on the model's **Overview** tab draws the threshold as a red dashed
  line.
* The settings are on the **Policy** tab, card **Live accuracy** (see
  [Automation policies](#automation-policies)).

In the demo, the Iris classifier shows a dip during its drift episode and the recovery after the
retrain. The console's mock data (`npm run dev:mock`) also has a wine model whose live accuracy has
been below its threshold for about a day.

## Simulate drift

**Needs:** the Editor role, the switch `simulate_drift` (on by default), a running worker and a model with a champion.

For a demonstration: one click sends made-up traffic whose inputs have moved, and the audience
watches Driftwise notice it, retrain and decide on the new version. Editors and admins can start it.

1. Open the model, or the **System map**, and choose **Simulate drift**. On the map with all models,
   pick the model from the menu; the map then shows only that model.
2. The confirmation says what happens. Choose how far the inputs move (**Mild**, **Strong**,
   **Extreme**) and whether to retrain even when the model's policy would not, then **Start
   simulation**.
3. A panel with four steps follows the story, on the model page and on the map:

   | Step | What happens |
   |---|---|
   | Send simulated drifted traffic | 600 made-up requests go through the normal prediction path; about 60 % get the right answer as feedback |
   | Run a drift check | Compares exactly these requests with the reference data |
   | Retrain on the labelled answers | The model's policy queues the retrain, as it would for real drift |
   | Approval gate | The new version is promoted, waits for a person, or is held back |

   Each step links to the job that does it. The panel stays for half an hour; the drift report has
   a link.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/demo-story-dark.png">
  <img src="assets/screenshots/v11/demo-story-light.png" alt="The Simulate drift panel following drifted traffic, the drift check, the retrain and the approval gate">
</picture>

**It is a simulation, and it says so.** The predictions have the source *simulator*, the drift report
carries a *Simulated traffic* banner, and the events read "(simulated)". The retrain, however, is
real: a version that passes the approval gate replaces the champion, exactly as after real drift.
Roll back afterwards if you want the old champion back.

**Good to know**

* When the policy would not retrain (automatic retraining is off, or a drift retrain ran within the
  policy window), the story queues the retrain itself, unless you untick the box. The approval gate
  still decides.
* One story runs per model at a time, and a new one can start 5 minutes after the last one
  (`DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS`).
* A second story soon after the first may end with the new version held back: the champion has
  already learned the shifted inputs, so the new version does not beat it. That is the gate working.
* The model needs a champion. Alert channels receive the drift and retrain events, marked
  "(simulated)".
* From a terminal, for presenters: `scripts/demo-story.sh iris-classifier` (Windows:
  `.\scripts\demo-story.ps1 iris-classifier`) starts the same story and prints the steps. It signs in
  as the admin of the local stack, or uses `DRIFTWISE_API_KEY` (a key with full access). `--help`
  lists the options.
* Admins can remove the button under **Settings → Features → Simulate drift**. The API is
  `POST /models/{name}/demo-story` ([API guide](api.md#simulate-drift)).

## Models

**Needs:** any role to look; the Editor role to create, train, archive and restore.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/models-dark.png">
  <img src="assets/screenshots/models-light.png" alt="Models list as cards with champion, challenger and drift status">
</picture>

The models page lists every model as cards or a table (your choice is remembered). Search by
name or description and filter by drift status. Each entry shows the champion and challenger
versions, the drift status, 24-hour predictions and live accuracy. Switch **In use** to
**Archived** to see models that were [put away](#archiving-a-model).

Drift status comes from the latest drift report: **drifting** when the last check found dataset
drift, **warning** when some features drifted or any feature's PSI is above 0.1 without
crossing the dataset threshold, **healthy** otherwise, and **unknown** before the first check.

### Registering a model

Press **Create model** (editor):

| Field | Notes |
|---|---|
| Display name | Human name, e.g. *Fraud scoring*. |
| Name | URL-safe slug derived from the display name (e.g. `fraud-scoring`); it becomes the MLflow registered-model name and cannot change later. |
| Dataset | A built-in dataset — **Iris** (4 features, 3 classes), **Wine** (13 features, 3 classes) or **Breast cancer** (30 features, 2 classes) — or one of your CSV uploads (listed under *Your uploads*). |
| Target column | For an upload only: the column holding the label. Defaults to `target`, or the last column. |
| Algorithm | Random forest, gradient boosting or logistic regression for the first version. |
| Description | Optional. |

Driftwise snapshots the dataset as the model's **reference data**, creates a default policy,
queues a `train` job and takes you to the new model. Because there is no champion yet, the first
version is promoted automatically (`no_champion`).

**Your own data.** Upload a CSV under [Datasets](#datasets), then pick it in **Create model** and
choose the target column. Driftwise trains on numeric features only: other columns (text,
booleans) are left out, and a notice such as "1 column ignored" names them; the dataset page
lists them too. Labels may be words or numbers — `1`/`2` or `3`…`8` are class names, not
positions. The upload must be able to train: at least 20 complete rows, at least two classes with
two rows each, no empty feature and no values beyond the 32-bit float range; otherwise the
server answers `422 invalid_reference` with every problem listed. The API equivalent is
`POST /api/v1/models` with `"dataset": "dataset:<id>"` and `"target"` — see
[Models and versions in the API guide](api.md#4-models-and-versions).

### Model detail

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/model-detail-dark.png">
  <img src="assets/screenshots/model-detail-light.png" alt="Model detail with champion and challenger, live accuracy versus offline accuracy and traffic">
</picture>

The header shows the model's status badges, its current **reference** dataset (a link; the
dataset it was created from shows on hover), how often its drift checks run (or that scheduled
checks are paused), and its actions: **Try it** (opens the playground),
**Run drift check**, **Train**, and promote / rollback / compare / archive. When a challenger is waiting
for review, a banner offers to compare and promote it. The tabs:

| Tab | What it shows |
|---|---|
| **Overview** | Champion metrics, live accuracy (from feedback) against offline accuracy, traffic, predicted-class distribution, the feature schema with units. |
| **Versions** | A timeline and table of every version with status, aliases, trigger (manual, schedule, drift, api, seed), algorithm and metrics; select versions to compare; promote and roll back. |
| **Monitoring** | Drift share over time, a **feature × time PSI heatmap**, the latest check and the list of reports. |
| **Predictions** | The prediction log (server-paginated) with a labelled/unlabelled filter, inline labelling and a correct/incorrect marker. |
| **Policy** | The model's [automation policy](#automation-policies). |

### Archiving a model

A model you no longer need can be put away: **⋯ → Archive model** on its page (editor), or
`POST /api/v1/models/{name}/archive`. An archived model

- leaves the models list, the overview, the monitoring page and the model pickers;
- stops answering: predictions, jobs, promotions and rollbacks return `409 model_archived`, so
  applications that still call it get an error;
- gets no more scheduled drift checks or retraining;
- keeps its versions, predictions, reports and policy. Nothing is deleted, its page stays readable,
  and its name stays taken.

**Restore model** on the same page (or `POST /api/v1/models/{name}/restore`) puts it back in use with
the same champion. A model with queued or running jobs cannot be archived (`409 model_busy`): wait
for them or cancel them first. Both actions appear in the activity log.

Archiving a model is not the same as the version status `archived`, which marks a former champion.

## Training a version

**Needs:** the Editor role and a running worker.

Press **Train** on a model, or **Jobs → Launch job → Train** (editor). Choose:

| Option | Meaning |
|---|---|
| **Algorithm** | Random forest, gradient boosting or logistic regression. |
| **Hyperparameters** | Sliders per algorithm — random forest: trees, max depth (0 = unlimited), min samples per leaf; gradient boosting: boosting stages, learning rate, max depth; logistic regression: inverse regularisation `C`, max iterations. |
| **Include feedback** | Train on the reference data **plus** every prediction that received a ground-truth label. Production rows are capped at 70 % of the training frame (newest kept) so a burst of traffic cannot make the model forget the reference distribution. |
| **Auto-promote** | *Use model policy*, or override for this run. |

The job builds the training frame, trains a scikit-learn pipeline with a stratified 80/20
split and a fixed seed (training is deterministic), evaluates it (accuracy, macro F1, precision
and recall, log loss, ROC AUC), logs the run to MLflow, registers a new version tagged
`candidate` with the `challenger` alias, and runs the [promotion gate](#promotion-gate-promote-and-rollback).

From a terminal: `driftwise train iris-classifier --algorithm gradient_boosting --no-promote`.
Through the API: `POST /api/v1/jobs` with `{"type": "train", "model_name": "...", "params": {...}}`.

## Try all algorithms

**Needs:** the Editor role, the switch `tuning` (on by default) and a running worker.

Not sure which algorithm or settings fit your data? Let Driftwise try them (feature `tuning`).

1. **Jobs → Launch job → Try all algorithms** (editor), and pick the model.
2. Choose the algorithms (all three by default), how many **settings per algorithm** to try (4 by
   default, at most 20), a **time budget** and the **search**: *Grid* combines values of a small
   grid per algorithm, *Random* draws values from ranges.
3. Launch. The job page shows a **leaderboard** that grows while the trials run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/tuning-dark.png">
  <img src="assets/screenshots/v11/tuning-light.png" alt="Leaderboard of a Try all algorithms job with every trial, its scores and the winner">
</picture>

How it works:

* Each algorithm starts with its default settings, and the algorithms take turns, so a short budget
  still compares all of them. No new trial starts after the budget; the final training and the gate
  come after it.
* Trials are scored on part of the training rows. The hold-out rows, on which the gate compares a
  candidate with the champion, are never used for the search, so the gate's comparison stays fair.
* The winner has the best value of the policy's **gate metric**, among the trials whose guardrail
  metrics are within the policy's allowed regression of the best trial. Ties go to the better
  guardrail metrics, then to the earlier trial. The same data and seed give the same trials and the
  same winner.
* The winner is trained again on all training rows, registered as a new version and judged by the
  [promotion gate](#promotion-gate-promote-and-rollback) like any training. Auto-promote follows the
  model's policy unless you override it.
* Every trial is an MLflow run, nested under one parent run in the model's experiment; its scores
  are named `val_accuracy`, `val_log_loss` and so on, because they come from validation rows.

Through the API: `POST /api/v1/jobs` with `{"type": "tune", "model_name": "...", "params":
{"algorithms": ["random_forest", "logistic_regression"], "max_trials": 4, "search": "grid",
"time_budget_s": 300, "seed": 42}}`. All parameters are optional.

## Data checks before training

**Needs:** the switch `data_checks` (on by default); the Editor role for a check by hand and to change the policy.

Before a training uses data, Driftwise checks it (feature `data_checks`): the reference rows and the
labelled production rows the training will use are compared with the stored profile of the model's
reference dataset.

| Check | Reports a problem when |
|---|---|
| **Missing values** | A feature column is absent, or more than 5 % more of its values are empty than in the reference. |
| **Types** | A feature holds values that are not numbers (text, infinity). |
| **Ranges** | More than 1 % of a feature's values lie outside the reference's range, widened by 10 % of its width on both sides. |
| **New categories** | A row is labelled with a class the reference has no rows of, or with a label that is not a class of the model. |

What happens next is the model's **data check policy** (Policy tab → Autopilot → *Data checks before
training*):

* **Warn and train** (default): the training goes on; the job page shows the warnings and the
  activity log gets a `data_checks.failed` warning.
* **Block the training**: the job fails before anything is trained, with the reason ("Data checks
  failed and the policy blocks training: …") and the full report on the job page.

Train, retrain pipeline and try-all-algorithms jobs are checked. The latest report also appears on
the reference dataset's page. A drift retrain often warns about ranges: production data that moved
is exactly what drift is. Block when a training must never see such data unreviewed.

You can also check a stored dataset of a model by hand: open it under **Datasets** and press **Check
against the reference** (editor). Uploads that belong to a model are checked when they arrive.

## Reading a version

**Needs:** any role.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/version-detail-dark.png">
  <img src="assets/screenshots/version-detail-light.png" alt="Version detail with metrics, confusion matrix, feature importance and lineage">
</picture>

Open a version from the Versions tab.

* **Metrics strip** — accuracy, macro F1, precision, recall, log loss and ROC AUC on the
  version's held-out split.
* **Promotion decision** — the gate's own verdict, taken from the training job (with a link to
  it): the reason code, the gate's message, candidate against champion — the champion's value is
  re-scored on this candidate's hold-out, so it can differ from the champion's own offline
  metric — and a table of the guardrail checks with the allowed regression and *Passed* or
  *Failed*. A separate **Promotion** card says who promoted the version and when, "after passing
  the gate" for automatic promotions, and the reason given for a manual one.
* **Confusion matrix** — rows are true classes, columns predicted classes; the diagonal is what
  the model gets right. Off-diagonal cells show which classes it confuses.
* **Feature importance** — normalised to sum to 1 (impurity importance for tree models, absolute
  coefficients for logistic regression). After a drift retrain, importance often moves toward
  the features that drifted.
* **Lineage** — see [Lineage](#lineage) below (feature `lineage`).
* **Training data** — the MLflow run, the trigger, and how many **reference** and **production**
  rows the version learned from.
* **Parameters** and the **promotion trail** (who promoted or rejected it, when, and why).

## Lineage

**Needs:** any role; the switch `lineage` (on by default).

Lineage answers "where did this version come from, and what did it do since?" (feature `lineage`).
On a version page, the **Lineage** card shows one row:

**Data → Training job → MLflow run → Version → Predictions → Drift reports**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/lineage-dark.png">
  <img src="assets/screenshots/v11/lineage-light.png" alt="Lineage card of a version, from the reference data and training job to its predictions and drift reports">
</picture>

* **Data** is the reference dataset, with the result of its latest data check, and the labelled
  predictions the version learned from.
* **Training job** links to the job; *Started by drift report #…* appears when a drift check started
  the retrain.
* **Predictions** counts what the version served, and how many were labelled.
* **Drift reports** are the checks of this version's traffic (the newest ten).

Every box opens its page. On a phone the same facts are a list; on a wide screen **List** switches to
it too, which also reads more easily with a screen reader. A fact that was not recorded says so.

On the [System map](#system-map), pick a model and switch on **Lineage layer** to see the rows of its
newest versions below the map. The choice is kept in the address (`?layer=lineage`).

Through the API: `GET /api/v1/models/{name}/lineage?version=3` (or without `version` for the newest
20 versions) returns the nodes and edges.

## Model cards

**Needs:** any role to read and print; the Editor role to edit the texts; the switch `model_cards` (on by default).

A model card is a one-page summary of one version, for people who must decide whether to trust it:
a reviewer, an auditor, a new colleague.

1. Open a version and press **Model card**.
2. Editors press **Edit texts** and fill in the purpose, the intended use and the known limits. These
   three texts belong to the model, so every version's card shows them. An empty purpose falls back
   to the model's description.
3. Press **Print** for paper or PDF (always in light colours, without the menus), or **Markdown** to
   download the card as a text file.

Everything else on the card is filled in for you: training data and its size, algorithm and
parameters, scores next to the champion the version had to beat, the gate's decision, who approved
it, and the latest drift check and live accuracy (last 7 days) of this version.

**Limits:** the card shows only recorded facts. What is missing says *not recorded*; for example, a
version that never served has no drift or live accuracy. The texts have no history of their own: the
activity log says who changed which text and when, not what it said before.

## Comparing versions

**Needs:** any role.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/compare-dark.png">
  <img src="assets/screenshots/compare-light.png" alt="Side-by-side comparison of three versions">
</picture>

Select two or three versions on the Versions tab and press **Compare**. When you open the page
without a selection, it shows the champion and the newest other version. The selection is kept in
the URL, so you can share the link. You get metrics side by side with the best value highlighted
and direction-aware deltas (lower log loss is better), parameter differences highlighted,
overlaid feature importance and the confusion matrices. Each version is measured on its own
held-out split, which the page notes.

## Experiments and runs

**Needs:** any role; the switch `experiments` (on by default).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/experiments-dark.png">
  <img src="assets/screenshots/experiments-light.png" alt="Experiments with a metric-over-time scatter and the runs table">
</picture>

**Experiments** reads MLflow directly: one experiment per model (`driftwise/<model>`), a scatter of
any metric over time (click a point to open the run) and a sortable, filterable runs table with
the linked model version. A **run** page shows metric history charts (boosting models log
training loss per stage), parameters, tags and the artifact list (model, `confusion_matrix.json`,
`feature_importance.json`, `schema.json`). The full MLflow UI is linked from
**Settings → System** for anything deeper.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/run-detail-dark.png">
  <img src="assets/screenshots/run-detail-light.png" alt="Run detail with metric history, parameters, tags and artifacts">
</picture>

## Datasets

**Needs:** any role to look; the Editor role to upload, check and set a reference; the Admin role to delete.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/datasets-dark.png">
  <img src="assets/screenshots/datasets-light.png" alt="Datasets list with kinds, sizes and owning models">
</picture>

**Datasets** lists reference datasets, training snapshots and uploads, filterable by model.

**Upload** (editor): drag a CSV onto the dialog or browse. The console previews the header and,
when you choose a model, checks the columns against that model's schema **before** uploading
(missing and extra columns are listed). The server validates again — a mismatch returns
`422` with the offending columns — and stores the file under the data directory. Files must be
CSV text (`.csv`, `.txt` or no extension) with at most 1,000,000 rows and 500 columns, and no
repeated column names (`422 duplicate_columns`); the size limit is 50 MB by default
(`DRIFTWISE_MAX_UPLOAD_MB`, reported by the server so the console checks it before uploading).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/dataset-detail-dark.png">
  <img src="assets/screenshots/dataset-detail-light.png" alt="Dataset profile with target distribution, per-feature histograms and a preview table">
</picture>

A dataset page shows its **profile** — target class balance, per-feature histograms and
statistics (mean, standard deviation, quartiles, missing values) — and a 50-row preview. With the
feature `data_checks` on, it also shows the latest [data check](#data-checks-before-training) of the
file: the last training that used it as reference, or a check you ran with **Check against the
reference**.

**Set as reference** (editor) makes a dataset the model's new reference data, after a
confirmation. Do this deliberately, for example after you have validated a new data collection
process: drift is measured against the reference, and retraining starts from it. The server
checks that the dataset can train (see [Your own data](#registering-a-model)), and the switch is
recorded as `reference.changed`.

**Delete** (admin) removes a dataset and its file after a confirmation, recorded as
`dataset.deleted`. A dataset that is a model's current reference cannot be deleted
(`409 dataset_in_use` names the models); set another reference first.

## Promotion gate, promote and rollback

**Needs:** any role to read decisions; the Editor role to promote and roll back.

Every training run ends with a decision. The **gate** compares the candidate with the current
champion on the candidate's held-out data — the champion is re-scored on exactly the same rows,
so a candidate whose test split contains new production data is not compared with an old,
easier test set.

| Decision code | Promote? | When |
|---|---|---|
| `no_champion` | yes | There is no champion yet. |
| `beats_champion` | yes | The candidate improves the policy's metric by at least the minimum delta. |
| `did_not_beat_champion` | no | It does not improve enough. |
| `below_floor` | no | It misses an absolute minimum. |
| `guardrail_failed` | no | It beats the champion on the policy's metric, but a guardrail metric got worse by more than the allowed regression. |
| `metric_missing` | no | The metric cannot be compared. |
| `shadow_not_passed` | not yet | Everything above passed, but the policy requires a passed [shadow test](#shadow-tests) and the candidate has none yet. It stays the challenger (not rejected) and a shadow test starts for it. |

**Guardrails.** Winning on one metric is not enough: by default the candidate's **log loss** may
not rise and its **ROC AUC** may not drop by more than 0.05 compared with the champion on the same
rows. This stops, for example, a retrain that gains a few points of accuracy while becoming
badly overconfident. Choose the guardrail metrics and the allowed regression in the
[policy](#automation-policies); with no guardrail metrics selected only the primary metric
counts.

What happens next depends on the policy's **auto-promote** setting:

* **On** (default): a passing candidate becomes champion; a failing one is marked `rejected`.
* **Off**: the candidate stays `challenger` for human review — the model page shows a review
  banner. Promote it yourself or train again.

**Shadow test first.** With **Require a passed shadow test** on in the policy, a candidate that wins
on the numbers above is not promoted at once: it answers a quarter of the live requests in the
background for up to seven days, next to the champion. As soon as it has scored enough rows it is
judged: passed and auto-promote on → promoted; failed on agreement or accuracy → rejected. See
[Shadow tests](#shadow-tests).

**Manual promote.** On the Versions tab or a version page, press **Promote**, enter a reason and
confirm. Any version can be promoted, including a rejected one; the reason is recorded on the
version and in the activity log. Serving switches to the new champion immediately in the API
process (and within `DRIFTWISE_MODEL_CACHE_TTL_SECONDS`, 15 s by default, everywhere else).

**Rollback.** Press **Rollback** on the model to point `champion` back at the version holding the
`previous` alias (or pick a version). Rollback swaps the champion and `previous`, so rolling back
twice returns to where you started (v3 → v2 → v3); to go further back, promote or roll back to a
specific version. API:
`POST /api/v1/models/{name}/rollback`. From a terminal, promote the version you want back:
`driftwise promote NAME VERSION --reason "..."`.

## Shadow tests

**Needs:** any role to read; the Editor role to start and stop; the switch `shadow` (on by default).

A hold-out score says how a candidate did on old data. A **shadow test** shows how it does on the
requests your callers send today, before anyone relies on it: the candidate answers a share of the
live requests in the background, and its answers are compared with the champion's. Callers only
ever get the champion's answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/shadow-dark.png">
  <img src="assets/screenshots/v11/shadow-light.png" alt="Shadow test panel with agreement, accuracy of champion and shadow, latency, requests scored and the policy checks">
</picture>

**Start one.** On a model's page choose **Start shadow test…** in the arrow menu, or press **Start
shadow test** in the shadow panel on the model's Overview or on a version page. Pick:

* the **version** (any version except the champion; the challenger is preselected),
* the **share of requests** it also scores, picked at random per request (25 % by default),
* optionally a **request budget** (the test completes after scoring that many requests) and how long
  it **runs** (1 hour to 7 days, or no end).

One test runs per model at a time. You need the Editor role.

**Read it.** The panel updates every five seconds while the test runs:

| Number | What it means |
|---|---|
| **Agreement** | Share of rows where both versions predicted the same class. Needs no labels, so it is known from the first request. |
| **Accuracy · champion → shadow** | Both versions scored on the same rows once [ground truth](#sending-ground-truth-feedback) arrives, and the difference in percentage points. |
| **Latency per row** | Mean and 95th percentile of both versions. The shadow's latency is measured in the background and never added to a caller's wait. |
| **Requests scored** | Requests the shadow version scored, plus how many it **dropped** (the background scorers were busy) or **failed** on (the error is shown). |

Below the numbers are the checks of the model's policy (rows, labelled rows, agreement, accuracy
against the champion), each marked met or not, and the verdict in one sentence. **Show
disagreements** lists the latest rows where the two versions differ, with the label when there is
one.

**How it ends.** **Stop** ends it by hand. It completes by itself when the request budget is used
or the end time passes (the worker checks every `DRIFTWISE_SCHEDULER_TICK_SECONDS`). A test the gate
started also completes as soon as it has enough rows (and labels, when accuracy counts). Promoting
the tested version or archiving the model stops it too. The numbers stay readable afterwards.

**Let the gate require it.** In the [policy](#automation-policies), turn on **Require a passed
shadow test** and set what it must show:

| Setting | Default | What it does |
|---|---|---|
| **Rows to score** | 200 | Rows scored by both versions before a verdict. |
| **Minimum agreement** | 90 % | Lowest share of rows on which both agree; 0 does not check it. |
| **Labelled rows** | 0 | Labelled rows needed to compare accuracy; 0 does not compare accuracy. |
| **Accuracy vs champion** | ±0.0 pp | Shadow accuracy minus champion accuracy must be at least this (−1.0 pp lets it be one point worse). |

Then every training run that beats the champion ends with `shadow_not_passed`: the candidate stays
the challenger and a test starts for it (25 % of requests, up to 7 days). When it passes, the
candidate is promoted if auto-promote is on, or waits for review if it is off. When it fails on
agreement or accuracy, it is rejected. When it runs out of time without enough rows, it stays the
challenger. If the champion changes while the test runs, the result is not acted on.

**Good to know**

* The champion's answer and response time do not change: the shadow version runs after the answer
  is computed, in a few background threads with a bounded queue (`DRIFTWISE_SHADOW_WORKERS`,
  `DRIFTWISE_SHADOW_QUEUE_SIZE`). A sampled request that finds the queue full is dropped and counted.
* Shadow answers are stored next to the champion's prediction (linked by its id); they are not in
  the prediction log and do not count for drift checks or live accuracy.
* Simulated traffic from **Simulate traffic** jobs is shadowed too, one batch at a time.
* Switched off under [Features](#features), the panel and the API are gone and nothing is sampled.
  A policy that requires a shadow test then holds candidates back with `shadow_not_passed` and says
  that shadow testing is off.
* Manual promotion is not blocked: an editor can still promote any version, as with a rejected one.
* API: `POST /api/v1/models/{name}/shadow-tests` and the rest of the [API guide](api.md#shadow-tests).

## Automation policies

**Needs:** any role to read; the Editor role to change.

Each model's **Policy** tab (editor to change; read-only for viewers) controls its automation.
Changes are validated, saved with who changed them, and logged as `policy.updated`.

| Setting | Default | What it does |
|---|---|---|
| **Scheduled drift checks** | on | When off, checks only run when someone launches one. |
| **Check interval** | 60 min | How often the scheduler queues a drift check. |
| **Window (hours)** | 24 | How much recent traffic each check looks at. |
| **Minimum samples** | 50 | Fewer predictions in the window → the check is skipped, not guessed. |
| **PSI threshold** | 0.20 | Feature drift when PSI is at or above this. |
| **KS p-value** | 0.05 | Feature drift when the KS p-value is below this (and PSI ≥ 0.1). |
| **Dataset drift share** | 0.50 | Dataset drift when this share of features drifted. |
| **Retrain on drift** (auto-retrain) | on | Queue a `retrain_pipeline` automatically when a check finds dataset drift. |
| **Auto-promote** | on | Promote candidates that pass the gate; off = human review. |
| **Metric** | accuracy | What the gate compares: accuracy, f1_macro, precision_macro, recall_macro, roc_auc_ovr or log_loss (lower is better). |
| **Minimum improvement** | 0.005 | How much better a candidate must be. |
| **Guardrail metrics** | log loss, ROC AUC | Metrics that may not get worse while the primary metric improves (the primary metric itself is not offered). Clear them all to switch guardrails off. |
| **Allowed regression** | 0.05 | How much each guardrail may regress, in the metric's own units (a rise for log loss, a drop otherwise); beyond it the decision is `guardrail_failed`. |
| **Learn from production** | on | Include labelled production predictions in training data. |
| **Scheduled accuracy checks** | on | Check the champion's live accuracy on the drift schedule (part *Accuracy alerts*). |
| **Absolute floor** | off | Live accuracy may never fall below this (50–99 %). |
| **Allowed drop** | 5 pp | How far live accuracy may fall below the champion's hold-out accuracy. At least one of the two rules must be on; with both, the higher threshold counts. |
| **Accuracy window (hours)** | 24 | Labelled predictions made in this time are counted (1 to 2,160). |
| **Minimum labels** | 30 | Fewer labels decide nothing. |
| **When it falls** | Alert | Alert, Retrain, or Alert and retrain. See [When live accuracy falls](#when-live-accuracy-falls). |
| **Data checks before training** | warn | *Warn and train* or *Block the training* when the [data checks](#data-checks-before-training) find a problem (feature `data_checks`). |
| **Require a passed shadow test** | off | The gate also wants a passed [shadow test](#shadow-tests) before it promotes a candidate; with its rows, agreement, labelled rows and accuracy checks. |

Two safeguards are built in: only one retrain per model is queued or running at a time, and after
a drift-triggered retrain succeeds no new one is queued for the length of the window — the
reference data does not change, so a persisting shift would otherwise retrain on every check.

**Choosing thresholds.** Small windows are noisy: with a few hundred rows, prefer a stricter KS
p-value (0.01) and a higher PSI threshold (0.25) — the demo models use exactly that. Turn
auto-promote off where a human must approve every model change. More guidance per scenario is in
[use cases](use-cases.md).

## Serving predictions

**Needs:** the Editor role, or an API key with *Predict* or *Full* access; the switch `playground` for the playground page (the API is always on).

### In the console: the playground

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/playground-dark.png">
  <img src="assets/screenshots/playground-light.png" alt="Prediction playground with feature sliders, probability bars and code snippets">
</picture>

**Playground** builds a form from the model's schema: a slider and a numeric input per feature,
with ranges taken from the reference data. Presets: **Random reference row**, **Drifted sample**
and **Reset to medians**. Press **Predict** (editor) to see the predicted class, animated
probability bars, confidence, latency and the version that answered. A live stream lists recent
predictions, and the **Call it from code** panel shows the same request as curl, Python and
JavaScript, built from your current inputs. Viewers can explore the inputs and the code; a note under the
form says that sending predictions needs the Editor role.

### From code: API keys

Create a key under **Settings → API keys** (it is shown **once** — copy it), then:

```bash
export DRIFTWISE_API_KEY=dw_...            # PowerShell: $env:DRIFTWISE_API_KEY = "dw_..."
curl -s -X POST http://localhost:3000/api/v1/models/iris-classifier/predict \
  -H "X-API-Key: $DRIFTWISE_API_KEY" -H 'Content-Type: application/json' \
  -d '{"instances": [{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}]}'
```

```json
{"model_name": "iris-classifier", "model_version": 3,
 "predictions": [{"id": "e54ac2e5-…", "prediction": "setosa", "class_index": 0,
                  "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}}],
 "latency_ms": 7.4}
```

With the [Python client](../clients/python/README.md) (`pip install ./clients/python`):

```python
from driftwise_client import Client

with Client("http://localhost:3000") as client:    # the key comes from DRIFTWISE_API_KEY
    result = client.predict("iris-classifier", [
        {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2}])
    prediction = result["predictions"][0]          # keep prediction["id"] for feedback
    client.send_feedback(prediction["id"], "virginica")
```

Port 3000 is the console's nginx, which forwards `/api`; you can also call the API directly on
port 8000, which is also its port in no-Docker mode. Notes:

* Send up to 1,000 rows per request in `instances`; `"return_probabilities": false` omits
  probabilities.
* Every prediction is stored with an `id` — keep it to send feedback later.
* A row that does not match the schema returns `422 schema_error`; its `details` list every
  problem at once — `missing`, `non_numeric` (text and booleans), `null`, `non_finite` and
  `out_of_range` (beyond the 32-bit float range). A model without a champion returns
  `409 no_champion`.
* An API key acts with the role of the user who created it (editor or admin to predict). Keys
  cannot manage API keys or users or change passwords — those routes answer
  `403 session_required` to a key, so a leaked key cannot create its own successor.

The [API guide](api.md#5-predictions-and-feedback) has every endpoint with real responses; the
interactive Swagger UI is at <http://localhost:8000/api/docs>.

## Why this prediction?

**Needs:** the Editor role and the switch `explanations` (on by default).

See how far each input pushed one prediction, for example when a result looks odd or somebody asks
for the reason.

1. In the **Playground**, press **Predict**, then **Why this prediction?**. For a past prediction, open
   the model's **Predictions** tab and press the details button at the end of the row.
2. The first sentence compares the row with typical rows from the model's reference dataset: "A typical
   row has a 33% probability of *setosa*, this row has 98%".
3. The bars show how that difference comes about. Each input raised or lowered the probability of the
   predicted class by so many percentage points (pp). All bars add up to the difference.

A past prediction is explained by the version that made it. You need the Editor role, as for
predicting. Explaining writes nothing to the prediction log.

**How it works:** the inputs of typical rows are replaced one by one, in random order, with those of
your row, and the change in the model's answer is noted each time (sampled Shapley values). The
random choices are fixed, so the same row always gets the same explanation.

**Limits**

* It explains the model, not the world: a large bar does not mean that changing this input changes the
  real outcome.
* Inputs that usually change together share the credit, so each can look less important than it is.
* It is an estimate. With hundreds of inputs fewer samples fit into the budget, and small bars are not
  reliable.
* The comparison uses the model's *current* reference dataset, also for older versions.

## Batch predictions

**Needs:** the Editor role, the switch `batch_scoring` (on by default) and a running worker.

Score a whole CSV at once, for example last week's measurements, without writing code.

1. In the **Playground**, press **Score a file**, or choose **Batch predictions** in the arrow menu of
   a model's page.
2. Drop a CSV with a header row. It needs one column for each input of the model; the page checks that
   before you upload. Other columns, such as an id, are kept.
3. Choose a version if you don't want the champion, and press **Score file**.
4. The file appears under **Recent batches** with its progress; you can cancel it or leave the page.
   Press **CSV** to download the result, there or on the job's page.

The result is your file with these columns added: `prediction`, one `probability_…` per class,
`model_version` and `error`. A row with an empty or invalid input has no prediction, and `error` says
why.

**Limits**

* You need the Editor role. The limits of [dataset uploads](#datasets) apply: 50 MB (your
  operator can change that), 1,000,000 rows and 500 columns.
* Results are deleted after 7 days (`DRIFTWISE_BATCH_RETENTION_DAYS`), the uploaded file as soon as it is
  scored.
* The rows do **not** go into the prediction log, so they don't count for drift checks, live accuracy or
  retraining. Use the [API](#from-code-api-keys) for real traffic that should be monitored.
* A text cell that starts like a formula (`=`, `+`, `-`, `@`) gets a leading apostrophe, so that a
  spreadsheet does not run it. Numbers are unchanged.

## Sending ground-truth feedback

**Needs:** the Editor role, or an API key with *Predict* or *Full* access.

Ground truth often arrives later than the prediction: a loan defaults months later, an inspector
confirms a defect at the end of the line. Attach it to the stored prediction whenever it is known:

* **Console:** on the playground (*Was this prediction right?*), or on the model's
  **Predictions** tab (inline labelling, filter by labelled/unlabelled).
* **API, one prediction:** `POST /api/v1/predictions/{id}/feedback` with `{"label": "virginica"}`.
* **API, in bulk:** `POST /api/v1/models/{name}/feedback` with
  `{"items": [{"prediction_id": "...", "label": "virginica"}, ...]}`.

Labels may be class names or class indices: a label is matched against the class names first,
and an integer is read as a position only when no class name is a number. Booleans are refused.
Feedback drives two things: **live accuracy** (the
daily accuracy series on the model overview and the overview KPI) and **retraining on production
data** when *Include feedback* / *Learn from production* is on.

## Connecting your own programs

**Needs:** any role to open the page; the Editor role to create a key; the switch `connect` (on by default).

**Connect** in the sidebar has everything a program needs to call your models:

1. **Address.** Copy it. It is the address of the console plus `/api/v1`.
2. **Key.** Choose **Create a key**, give it a name, and pick the access level and the expiry. Copy the
   key now; it is not shown again. Viewers cannot create keys and see whom to ask.
3. **Code.** Pick a model and a language: curl, Python or JavaScript. **Claude** is there too while the
   [MCP server](#asking-an-ai-tool) is switched on. The code already contains the
   address, the model and a real row from its reference data, so it runs as it is once
   `DRIFTWISE_API_KEY` holds your key.

The Python tab uses the small client in `clients/python`; its [README](../clients/python/README.md) lists
every method and error. **API reference** opens the interactive list of every endpoint.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/connect-dark.png">
  <img src="assets/screenshots/v11/connect-light.png" alt="Connect page with the API address, key creation and ready-to-run code for a model">
</picture>

### Access level and expiry

| Access | Use it for |
|---|---|
| **Read** | Dashboards, reports and AI tools: they can look at everything and change nothing |
| **Predict** | Applications: they can also make predictions and send feedback |
| **Full** | Pipelines that train, promote or upload: everything your role allows |

A key never allows more than your own role, whatever its level. The form starts with *Predict* and
90 days. After the expiry date calls answer `401 api_key_expired`; create a new key and replace the old
one before that. The level and the expiry of a key cannot be changed later. Keys from before version
1.1 keep full access and do not expire.

### Python client

For Python programs there is a small client in `clients/python` (Python 3.11 or newer). Install it
from a copy of the repository:

```bash
pip install ./clients/python
```

```python
from driftwise_client import Client

# url and api_key default to DRIFTWISE_API_URL (else http://localhost:8000) and DRIFTWISE_API_KEY
with Client("http://localhost:3000") as client:
    for model in client.models():
        print(model["name"])
    result = client.predict("iris-classifier", [
        {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2}])
    client.send_feedback(result["predictions"][0]["id"], "virginica")
    job = client.check_drift("iris-classifier")          # needs a key with Full access
    print(client.wait_for_job(job["id"])["status"])
```

It covers predictions and feedback (one or many), models, versions and comparisons, training and
drift-check jobs with `wait_for_job`, and drift reports; `client.request()` reaches any other
endpoint. Errors are raised as `ApiError` (with the server's error code), `ConnectionFailedError`
or their common base `DriftwiseError`. The [client README](../clients/python/README.md) lists every
method.

### Good to know

* Never put a key into a web page or a mobile app, because every visitor can read it there. Call the
  model from your server.
* The code shows the address at which you opened the console. If other machines reach it under another
  name, open the console under that name.
* A model without a champion answers `409 no_champion` until a version is promoted.

## Asking an AI tool

**Needs:** an admin to switch on `mcp` (off by default); a key with *Read* access, created by an editor or admin; Python 3.11 or Docker.

Claude and other AI tools that speak MCP (Model Context Protocol) can read your workspace and answer
questions about it: "How are my models doing?", "Why is the Iris classifier drifting?", "What did last
night's failed job say?". They can **only read**. To train, approve or roll back, use the console.

> What the tool reads is sent to the AI service behind it: model and feature names, scores, drift
> statistics, events with the e-mail addresses of who did what, and job logs. It never gets single
> predictions, dataset rows, passwords or keys. This is why the part is off until an admin switches it on.

### Set it up

1. An admin switches on **MCP server** under **Settings → Features**.
2. An editor or admin creates a key under **Settings → API keys** with **Read** access.
3. On the computer where the AI tool runs, install the server from a copy of the repository. It needs
   Python 3.11 or newer:

   ```bash
   pip install "./clients/python[mcp]"
   ```

4. Add it to your tool. **Connect → Claude** in the console shows the same with your address filled in.

**Claude Code:** run this in a terminal, then check with `claude mcp list`:

```bash
claude mcp add --env DRIFTWISE_API_URL=http://localhost:3000 --env DRIFTWISE_API_KEY=dw_... \
  --transport stdio driftwise -- driftwise-mcp
```

**Claude Desktop:** open `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/`,
Windows: `%APPDATA%\Claude\`), add this, and restart the app:

```json
{
  "mcpServers": {
    "driftwise": {
      "command": "driftwise-mcp",
      "env": {
        "DRIFTWISE_API_URL": "http://localhost:3000",
        "DRIFTWISE_API_KEY": "dw_..."
      }
    }
  }
}
```

If the tool cannot find `driftwise-mcp`, write its full path instead. `which driftwise-mcp` (Windows:
`where driftwise-mcp`) prints it.

### Use it

Ask in your own words, or start one of the two ready-made prompts. In Claude Code, type `/` and pick
them from the list:

| Prompt | What you get |
|---|---|
| **why_drifting** (with a model name) | Which inputs changed, since when, whether accuracy suffered, and one next step |
| **daily_report** | What needs attention, one line per model, and notable changes of the last 24 hours |

The tool can read the overview, models, versions and comparisons, drift reports, live accuracy per day,
jobs with the end of their log, events, and MLflow experiments and runs.

### One server for a team

`make mcp` (Windows: `.\scripts\dev.ps1 mcp`) adds the server to a running Docker stack, at
`http://localhost:8090/mcp`. Nobody has to install Python then. The server has no key of its own: everybody
sends theirs, so everybody sees what their own role and key allow.

```bash
claude mcp add --transport http driftwise http://localhost:8090/mcp \
  --header "Authorization: Bearer dw_..."
```

It answers on this computer only. To share it, put it behind a proxy with HTTPS, because the key travels
with every call, and name the host in `DRIFTWISE_MCP_ALLOWED_HOSTS` (see
[Configuration](configuration.md#5-host-ports-and-images)).

### Good to know

* Switching the part off works at once: every question is then answered with "switched off". To lock out
  one person or tool, revoke its key.
* AI tools make mistakes. Check numbers in the console before you act on them.
* Results are kept short: long texts are cut, and lists come in pages of at most 50.
* Names, event texts and logs are passed on as data, and the server tells the tool not to follow
  instructions in them. No AI tool can guarantee that, so keep the key at *Read*.
* Claude on the web needs a public address and is not supported yet.

## AI in the console

**Needs:** an admin to switch on `ai_insights` and `ai_assistant` (both off by default) and to connect a service; then any role can read insights and use the assistant.

Driftwise can explain what it shows: short **insights** next to the key charts, and an **assistant** in a
side panel that answers questions about the workspace. Both are **off** until an admin switches them on
under **Settings → Features**, and both only read.

| Part | Switch | Without an AI service | With an AI service |
|---|---|---|---|
| Insights | `ai_insights` | Notes from fixed rules, labelled **Rule-based** | Notes written by the AI from the same numbers, labelled **AI** |
| Assistant | `ai_assistant` | Says that no service is connected | Streams answers, keeps your chats, links to the data it used |

### AI connection

An admin connects one AI service under **Settings → AI**:

| Provider | What it needs |
|---|---|
| **Claude (Anthropic)** | An API key. The model is `claude-opus-5-6` unless you enter another. |
| **OpenAI (ChatGPT)** | An API key and a model name. |
| **Gemini (Google AI)** | An API key from Google AI Studio and a model, e.g. `gemini-2.5-flash`. |
| **Vertex AI (Google Cloud)** | The `service.json` key of a service account with the *Vertex AI User* role, the project (read from the file when empty) and the region (`global` when empty). |
| **OpenAI-compatible** | The address of a server that speaks OpenAI's chat API, with `/v1` (vLLM, Ollama, LM Studio, a gateway), the model name and a key only if the server wants one. The model must support tool calls for the assistant. |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/ai-settings-dark.png">
  <img src="assets/screenshots/v11/ai-settings-light.png" alt="Settings, AI with the provider, model, key fields, the monthly token limit and the usage of this month">
</picture>

1. Choose the provider and fill in the fields. **Address** is optional for the public services; set it
   for a proxy or gateway.
2. **Test connection** sends one tiny request with what is in the form, without saving it, and shows
   whether the service answered.
3. **Save.** The key is encrypted before it is stored. Afterwards the page only says that a key is
   stored and shows its last four characters; nobody can read it back, also not through the API.
4. Optionally set a **monthly token limit** (input plus output tokens per calendar month, UTC). When it
   is used up, insights fall back to the rules and the assistant answers `429 ai_limit_reached` until the
   next month or until an admin raises the limit. A question that is already running is finished, so the
   total can end slightly above the limit.
5. **Allow single predictions** lets the assistant read logged predictions with their inputs. It is off:
   then only summaries and statistics are sent.

The page also shows the tokens used this month, per part. **Disconnect** deletes the key and the cached
AI notes; chats and usage numbers stay. Changes are written to the activity log, without the key.

> **What is sent where:** only to the service you connected. Insights send the numbers on the page with
> model and input names. The assistant sends your question, the earlier messages of the chat, and what
> it reads with your rights: models, versions, drift statistics, jobs with their logs, and the activity
> log with who did what. Single predictions only when allowed. See [`SECURITY.md`](../SECURITY.md).

### Insights

The overview, the **Overview** tab of a model and every drift report get a small **Insights** box: what
is drifting and how much, live accuracy against the offline score, a challenger waiting for approval,
failed jobs, too few rows in a drift check.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/insights-dark.png">
  <img src="assets/screenshots/v11/insights-light.png" alt="Insights box with short notes next to the charts, labelled Rule-based or AI">
</picture>

* **Rule-based** notes come from fixed rules and work without any AI service.
* **AI** notes get exactly the numbers the rules use. A note that contains a number which is not in
  those facts is thrown away; when none is left, the rule-based notes are shown, and the badge's tooltip
  says why. AI notes are kept for up to six hours while the facts stay the same (traffic counts are
  rounded first), so opening a page again costs nothing.

### Assistant

Open it with **Ask** in the top bar. Ask in your own words, for example "Which models need my attention?"
or "Why is the churn model drifting?". The assistant looks the facts up while it answers, shows what it
is reading ("Reading a drift report…") and lists the pages it used under the answer as **Data used**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/assistant-dark.png">
  <img src="assets/screenshots/v11/assistant-light.png" alt="Assistant side panel answering a question about a drifting model, with the data it used">
</picture>

* It reads with **your** role: the same models, reports, jobs and events you can see in the console.
* It knows which page you are on, so "this model" works.
* **Chat history** (the clock icon) lists your chats; rename or delete them there. Only you see your chats;
  deleting a user deletes theirs.
* **New chat** starts over. **Stop** ends an answer; what was written so far is kept.
* It cannot change anything. Asked to retrain or approve, it tells you which page does it.
* API keys cannot use the assistant; use the [MCP server](#asking-an-ai-tool) for programs.

AI services make mistakes: check important numbers on the linked pages before acting on them.

### What is shared, and the limits

| | Insights | Assistant | MCP server ([Asking an AI tool](#asking-an-ai-tool)) |
|---|---|---|---|
| **Goes to** | The service under **Settings → AI** | The service under **Settings → AI** | The AI service behind the tool that holds the key |
| **What** | The numbers on the page, with model and input names | Your question, the last 20 messages of the chat, and what it looks up with your role: models, versions, drift statistics, jobs with their logs, events with who did what | Overview, models, versions, drift reports, live accuracy, jobs with the end of their log, events, MLflow runs |
| **Single predictions** | Never | Only with **Allow single predictions** on | Never |
| **Never** | Passwords, keys, dataset rows | Passwords, keys, dataset rows | Passwords, keys, dataset rows, single predictions |

Limits that keep cost and answers in check:

* **Monthly token limit** (Settings → AI), per workspace, input plus output tokens. Insights then fall
  back to the rules and the assistant answers `429 ai_limit_reached`.
* A question has at most 4,000 characters. The assistant looks things up in at most six rounds and
  writes up to about 8,000 tokens per answer; beyond that it stops and says so.
* Chat history lists your newest 200 chats.
* Each call to the service waits at most `DRIFTWISE_AI_TIMEOUT_SECONDS` (60 by default).
* AI insights are cached for up to six hours while the facts stay the same.

## Jobs and logs

**Needs:** any role to look; the Editor role to launch and cancel; a running worker.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/jobs-dark.png">
  <img src="assets/screenshots/jobs-light.png" alt="Jobs table with live status and progress">
</picture>

Everything that takes time is a **job**: `train`, `drift_check`, `retrain_pipeline` (drift check,
then train and gate if drift is found or *Force retrain* is set), `simulate_traffic`,
`seed_demo`, `batch_predict` (see [Batch predictions](#batch-predictions)) and `tune` (see
[Try all algorithms](#try-all-algorithms)). The jobs table refreshes every two seconds while jobs are active and filters by
status, type and model. Each job records its **trigger**: `manual` (console), `api`,
`schedule` (policy scheduler), `drift` (queued by a drift check) or `seed`.

**Launch job** (editor) opens a form per type — the deep link `/jobs?launch=train` opens it
directly. *Simulate traffic* takes the number of requests, a drift strength from 0 to 1, the
features to drift (all by default) and the share of rows to label; it is how the demo creates
realistic drift.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/job-detail-dark.png">
  <img src="assets/screenshots/job-detail-light.png" alt="Job detail with streaming logs, progress and the promotion decision">
</picture>

A job page shows progress, **live logs** in a terminal view (follow mode, copy, colour-coded
levels), the [data checks](#data-checks-before-training) and the promotion-gate decision for
training jobs, the leaderboard of a [tune job](#try-all-algorithms), the result summary and the
parameters.
**Cancel** removes a queued job immediately; a running job is asked to stop at its next safe
point. A failed job keeps a one-line error (exception type and message, without server paths;
the full traceback goes to the server log only) and emits a `job.failed` event. Training
hyperparameters are checked when the job is launched, so an invalid value such as
`n_estimators: -5` is refused straight away (`422 invalid_params`) instead of failing later.

## Activity log

**Needs:** any role.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/activity-dark.png">
  <img src="assets/screenshots/activity-light.png" alt="Activity timeline grouped by day with severity and type filters">
</picture>

**Activity** is the audit trail: a timeline grouped by day of every lifecycle event — models
created, trained, promoted, rejected, rolled back; drift detected and cleared; retrains
triggered; jobs failed; datasets uploaded and deleted; references changed; policies updated;
API keys created and revoked; users created; passwords changed;
alert channels added, changed and deleted. Filter by severity, type and model, and load older entries. Each event records the actor
(a user's email, or `system` for automation) and a payload with the details. The same data is
available from `GET /api/v1/events`, and [alert channels](#alerts) push events to you.

## Alerts

**Needs:** the Admin role and a running worker.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/settings-alerts-dark.png">
  <img src="assets/screenshots/settings-alerts-light.png" alt="Alert channels with their format, filters and last delivery">
</picture>

An **alert channel** sends events from the activity log to a webhook, so you hear about drift and
failed jobs without opening the console. Admins manage channels under **Settings → Alerts**:

1. In your chat tool, create an *incoming webhook* and copy its URL.
2. Choose **Add channel**, name it, and paste the URL. Pick the format:
   * **Slack-compatible** for Slack and Mattermost, and for Discord when you add `/slack` to the
     end of the Discord webhook URL.
   * **Generic webhook (JSON)** for your own service or an automation tool. The body and the
     signature are described in the [API guide](api.md#alert-channels).
3. Choose what to send. *Warnings and errors* (the default) covers drift, rejected versions and
   failed jobs; tick kinds of events under **Only about** to narrow it down. The choices are Drift,
   Live accuracy, Data checks (training data that failed its checks), Job failures, Shadow tests,
   Models & versions, Retraining, Datasets, Reference data, Policies, AI connection, Optional
   features (switched on or off), Demo data, Users, API keys and Alert channels. Each one covers
   every event of its kind, also ones added in later releases.
4. Press **Test**. The result appears at once, and the *Last delivery* column keeps showing how
   the most recent attempt went.

Good to know:

* The URL and the signing secret are not shown again after saving, because anyone who has a chat
  webhook URL can post with it. To change one, enter a new value; an empty field keeps the old one.
* Drift is announced once, when it starts, and again when it clears; not at every check. The same
  holds for live accuracy (`accuracy.dropped`, `accuracy.recovered`); tick **Live accuracy** under
  **Only about** to get only those.
* If the other side is down or answers with a server error, Driftwise tries again after 30 seconds,
  2 minutes, 10 minutes and 1 hour, and then gives up. Other refusals, such as `404`, are final.
* Switching a channel off drops alerts that are still waiting, so nothing stale arrives when you
  switch it on again.
* In rare cases (a worker that stops in the middle of a delivery) an alert arrives twice.
* Alerts are sent by the worker. Without a running worker they wait until one starts.

## Features

**Needs:** the Admin role.

Admins choose which optional parts the workspace has, under **Settings → Features**.

* A part that is **off** disappears from the menu and the command palette for everyone. Its page
  says that it is off, and API routes that belong only to this part answer `403 feature_disabled`. Nothing is deleted: switch it on
  again and everything is back.
* Every change is written to the activity log.
* **Fixed by the server** means that the operator set the part with `DRIFTWISE_FEATURES`
  (see [Configuration](configuration.md)); the switch is then read-only.
* Models, jobs, monitoring, datasets, the activity log and sign-in are always on.

| Part | Name for `DRIFTWISE_FEATURES` | Starts | What it adds |
|---|---|---|---|
| Experiments page | `experiments` | on | Browse and compare MLflow runs. Training keeps logging runs when the page is off. |
| Playground | `playground` | on | Try a model by hand. The prediction API stays on. |
| System map | `system_map` | on | The whole loop in one picture. See [System map](#system-map). |
| Live page | `live` | on | Traffic, answers, jobs and events as they happen. See [Live](#live). |
| Connect page | `connect` | on | [Address, keys and ready-to-copy code](#connecting-your-own-programs) for your own programs. The API itself stays on. |
| MCP server | `mcp` | off | Lets [AI tools such as Claude](#asking-an-ai-tool) read this workspace with an API key. |
| Prediction explanations | `explanations` | on | How far each input pushed a prediction, see [Why this prediction?](#why-this-prediction). |
| Batch predictions | `batch_scoring` | on | Upload a CSV and download it with predictions, see [Batch predictions](#batch-predictions). |
| Model cards | `model_cards` | on | A one-page summary per version, see [Model cards](#model-cards). |
| Insights | `ai_insights` | off | Short notes next to key charts, rule-based or written by the connected AI. See [Insights](#insights). |
| AI assistant | `ai_assistant` | off | Questions about the workspace in a side panel. See [Assistant](#assistant). |
| Accuracy alerts | `accuracy_alerts` | on | Alerts or retrains when live accuracy falls, see [When live accuracy falls](#when-live-accuracy-falls). While it is off, no accuracy checks run and its policy settings cannot be changed; drift checks go on. |
| Lineage | `lineage` | on | From data and job to predictions and drift reports, see [Lineage](#lineage). |
| Data checks | `data_checks` | on | Checks training data against the reference, see [Data checks before training](#data-checks-before-training). Off: trainings run unchecked. |
| Try all algorithms | `tuning` | on | One job that tries every algorithm with several settings, see [Try all algorithms](#try-all-algorithms). |
| Simulate drift | `simulate_drift` | on | A button for editors that sends made-up drifted traffic, see [Simulate drift](#simulate-drift). |
| Notebooks | `notebooks` | off | Links to a JupyterLab workspace, see [Notebooks](#notebooks). A notebook can run any code. |
| Shadow testing | `shadow` | on | A version answers live requests in the background before it is approved, see [Shadow tests](#shadow-tests). |

## Settings

**Needs:** any role for Profile, Appearance and System; the Editor role for API keys; the Admin role for Users, Alerts, Features and AI.

| Page | What you can do |
|---|---|
| **Profile** | See your name, email and role, and **change your password** (see [Passwords](#signing-in-and-roles)). |
| **Appearance** | Theme (light, dark or system) and table density (comfortable or compact), stored in your browser. |
| **API keys** | Create a key (editor) with an [access level and an expiry](#access-level-and-expiry) — it is shown once in a dialog that cannot be dismissed by accident — see prefix, creation and last-used times, and revoke. Admins see everyone's keys. |
| **Users** | (admin) Add users, change roles, deactivate, and **Reset password** for someone else (your own row links to the profile form instead). You cannot delete or deactivate yourself, and the last active admin cannot be demoted. |
| **Alerts** | (admin) Send events to a chat or your own service, see [Alerts](#alerts). |
| **Features** | (admin) Switch optional parts on and off, see [Features](#features). |
| **AI** | (admin) Connect an AI service for insights and the assistant, set a monthly token limit, see the usage. See [AI connection](#ai-connection). |
| **System** | Health of the database, MLflow and the worker with latencies, build and version information, and links to the MLflow UI, the object-store console and the Swagger UI. For Prometheus, scrape `/metrics` on the API port; the web container does not serve it (see [Monitoring and logs](deployment.md#monitoring-and-logs)). |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/settings-api-keys-dark.png">
  <img src="assets/screenshots/settings-api-keys-light.png" alt="API keys settings with the create button and the list of keys">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/settings-system-dark.png">
  <img src="assets/screenshots/settings-system-light.png" alt="System settings with component health and platform links">
</picture>

## Notebooks

**Needs:** Docker and someone who can run `make notebooks` on the server; for the links in the console, `DRIFTWISE_NOTEBOOK_URL` and an admin to switch on `notebooks` (off by default).

The console is for operating models. For exploring data and trying ideas, Driftwise can run a
JupyterLab workspace next to it, with the [Python client](../clients/python/README.md), MLflow,
scikit-learn, pandas and matplotlib ready to use. It is optional and off until you start it.

> A notebook can run any code. JupyterLab therefore runs in its own container without the database or
> storage passwords, has its own token or password, never shares the console's sign-in, opens in its
> own tab, and listens on `127.0.0.1` only. Treat its token like a password.

### Start it

1. With the stack running, run `make notebooks` (Windows: `.\scripts\dev.ps1 notebooks`). It builds the
   image the first time and prints the address with its token, for example
   `http://127.0.0.1:8888/lab?token=...`.
2. Open that address. The folder **examples** has three notebooks:

   | Notebook | What it does |
   |---|---|
   | `01-explore-a-drift-report` | Reads a drift report through the API: which inputs moved, by how much, histograms and history |
   | `02-try-a-model-and-log-it` | Trains two candidates on the Iris data and logs both runs to the MLflow experiment *notebooks* |
   | `03-call-the-api` | Lists models, predicts, sends the right answer and runs a drift check with the client |

3. The examples ask for an API key the first time (Settings → API keys; **Read** is enough for the
   first one, **Predict** or **Full** for the third). Or set `DRIFTWISE_NOTEBOOK_API_KEY` in `.env`.

Your notebooks are kept in the volume `notebooks-work`. The examples are copied there once; your changes
to them stay.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/v11/notebooks-dark.png">
  <img src="assets/screenshots/v11/notebooks-light.png" alt="JupyterLab workspace with the example notebooks next to the console">
</picture>

### Links in the console

To get a JupyterLab link under **Settings → System** and **Open in notebook** on models (in the ⌄ menu)
and datasets:

1. Set `DRIFTWISE_NOTEBOOK_URL=http://127.0.0.1:8888` in `.env` and run `make up` (or `make demo`)
   again. Leave the token out: the console refuses to start with one in the address, because everyone
   who can sign in would see it.
2. An admin switches on **Notebooks** under **Settings → Features**.

**Open in notebook** shows code for that model or dataset to paste into a notebook, and a button that
opens JupyterLab in a new tab. Without the address, or with the switch off, the console shows nothing.

### Good to know

* Settings: `DRIFTWISE_NOTEBOOK_PORT` (8888), `DRIFTWISE_NOTEBOOK_TOKEN` (empty: a new random token
  at each start), `DRIFTWISE_NOTEBOOK_PASSWORD` (a sign-in page instead of a token) and
  `DRIFTWISE_NOTEBOOK_BIND_ADDRESS` ([Configuration](configuration.md#5-host-ports-and-images)).
* Runs from notebooks go to their own MLflow experiment and are not registered as model versions:
  Driftwise's training and approval gate decide what serves. To use a better setting, train the model
  with it in the console.
* To use it from another computer, put a TLS proxy with its own sign-in in front of it; see
  [Deployment](deployment.md#optional-jupyterlab-workspace).
* `make down` stops it with the rest; `make clean` also deletes its volume.

## Keyboard shortcuts

| Keys | Action |
|---|---|
| **⌘K** / **Ctrl+K** | Command palette: pages, models, actions, theme |
| **Tab** / **Shift+Tab** | Move between controls (visible focus rings everywhere) |
| **Enter** / **Space** | Activate the focused control |
| **Esc** | Close dialogs, menus and the palette |

A *Skip to content* link appears on the first Tab press, and every page works with a keyboard
and a screen reader (checked automatically with axe on each main page).

## Troubleshooting

Start with two questions: **is the part switched on?** (a part that is off says so on its page, and
its API answers `403 feature_disabled`; see [Features](#features)) and **does your role allow it?**
(buttons you cannot use are hidden or disabled with the reason; see
[roles](#signing-in-and-roles)). Error codes in the tables are the `code` the API returns; the
console shows the same message. The [API guide](api.md#2-conventions-and-errors) lists the error
format.

### Everywhere

| What you see | Why | What to do |
|---|---|---|
| Sign-in is paused with a countdown | Five wrong passwords for this email within five minutes | Wait for the countdown, or ask an admin to [reset the password](#settings). |
| Back on the sign-in page with "session expired" | Sessions last 12 hours, and changing a password ends all other sessions | Sign in again; you return to the page you were on. |
| A menu entry is missing | Its part is switched off | An admin switches it on under **Settings → Features**. *Fixed by the server* means the operator set it with `DRIFTWISE_FEATURES` ([Configuration](configuration.md)). |
| Jobs stay *queued*, alerts never arrive | No worker is running | Check the health dot or **Settings → System**. With Docker: `make ps` and `make logs SERVICE=worker`. |
| The health dot is not green (degraded or down) | The database, MLflow or the worker does not answer | **Settings → System** names the part and its latency; see [deployment](deployment.md#monitoring-and-logs). |

### Models, training and data

| What you see | Why | What to do |
|---|---|---|
| `422 invalid_reference` when creating a model from an upload | The file cannot train | The message lists every problem: at least 20 complete rows, two classes with two rows each, no empty feature, numbers within the 32-bit float range. |
| "1 column ignored" | Driftwise trains on numeric columns only | Expected for text or boolean columns; turn them into numbers before uploading if they matter. |
| `422 schema_mismatch` or `duplicate_columns` on upload | The columns do not match the model, or a name repeats | The upload dialog lists missing and extra columns before the upload. |
| `422 file_too_large` | Above the upload limit (50 MB by default) | Split the file, or have the operator raise `DRIFTWISE_MAX_UPLOAD_MB`. |
| `409 model_archived` | The model was put away | **Restore model** on its page. |
| `409 model_busy` when archiving | Jobs of the model are queued or running | Wait for them or cancel them on **Jobs**. |
| `422 invalid_params` at launch | A training setting is out of range | Fix the value; the message names it. |
| A training failed with "Data checks failed and the policy blocks training" | The [data check policy](#data-checks-before-training) is *Block* | Read the report on the job page, fix the data, or set the policy to *Warn and train*. |
| Many range warnings after a drift retrain | Production data moved; that is what drift is | Expected. Block only when a training must never see such data unreviewed. |
| The leaderboard of *Try all algorithms* stops early | The time budget ran out | Raise the budget or try fewer settings per algorithm; the algorithms take turns, so all are compared. |

### Gate, shadow tests and rollback

| What you see | Why | What to do |
|---|---|---|
| A better-scoring candidate was rejected with `guardrail_failed` | A guardrail metric (log loss, ROC AUC) got worse by more than allowed | Read the guardrail table on the version or job. Change the guardrails in the [policy](#automation-policies) only if the regression is acceptable. |
| The candidate stays the challenger with `shadow_not_passed` | The policy requires a passed shadow test | A test starts for it; follow it in the shadow panel. To skip it, promote by hand. |
| The shadow test never ends | Not enough rows or labels yet | Raise the share of requests, send feedback, or **Stop** it. It ends at its end time at the latest. |
| Many requests **dropped** in a shadow test | The background scorers were busy | Lower the share, or have the operator raise `DRIFTWISE_SHADOW_WORKERS` and `DRIFTWISE_SHADOW_QUEUE_SIZE`. |
| `409 shadow_running` | One test runs per model | Stop the running test first. |
| `409 no_previous_version` on rollback | No version holds the `previous` alias | Promote the version you want back, with a reason. |

### Monitoring and accuracy

| What you see | Why | What to do |
|---|---|---|
| A drift check was skipped | Fewer predictions in the window than *Minimum samples* | Wait for traffic, widen the window or lower the minimum in the [policy](#automation-policies). |
| Drift was found, but no retrain started | *Retrain on drift* is off, a retrain is already queued or running, or a drift retrain succeeded within the window (cooldown) | Launch a **Retrain pipeline** job with **Force retrain**. |
| Drift flagged on a very small window | Small samples are noisy | Use a stricter KS p-value (0.01) and a higher PSI threshold (0.25). |
| **Accuracy unknown** | Fewer than *Minimum labels* (30) labelled predictions of the champion in the window | Send [feedback](#sending-ground-truth-feedback); predictions of older versions do not count. |
| Accuracy low, but no alert arrived | The alert is sent once when the state turns low, and *When it falls* may be *Retrain* (recorded as info) | Check the policy and the channel's filter under [Alerts](#alerts). |

### Simulate drift and the demo

| What you see | Why | What to do |
|---|---|---|
| No **Simulate drift** button | Needs the Editor role, the switch `simulate_drift` and a model with a champion | Sign in as an editor, switch it on, or train a first version. |
| `409 demo_story_running` | A story runs for this model | Wait for the panel to finish. |
| `429 demo_story_cooldown` | A new story can start 5 minutes after the last | Wait, or have the operator lower `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS`. |
| The second story ends with the new version held back | The champion already learned the shifted inputs | Expected: the gate is working. **Rollback** first to repeat the full story. |

### Predictions and batches

| What you see | Why | What to do |
|---|---|---|
| `422 schema_error` | A row does not match the schema | `details` lists every problem at once: missing, non-numeric, null, non-finite or out-of-range values. |
| `409 no_champion` | No version has been promoted | Wait for the first training, or promote a version. |
| A batch result cannot be downloaded (`result_expired`) | Results are deleted after 7 days | Score the file again. |
| Batch rows are missing from monitoring | Batch predictions are not logged, by design | Send traffic that should be monitored through the prediction API. |

### Keys, Connect and the MCP server

| What you see | Why | What to do |
|---|---|---|
| `401 api_key_expired` | The key passed its expiry date | Create a new key under **Connect** or **Settings → API keys** and replace the old one. |
| `403 insufficient_scope` | The key's access level is too low (for example *Read* for a prediction) | Create a key with *Predict* or *Full*; a level cannot be changed later. |
| `403 session_required` | Keys cannot manage keys, users or passwords, or use the assistant | Sign in to the console for these. |
| The AI tool answers "switched off" | The `mcp` switch is off | An admin switches on **MCP server** under **Settings → Features**. |
| The AI tool cannot find `driftwise-mcp` | It is not on the tool's path | Write its full path (`which driftwise-mcp`, Windows: `where driftwise-mcp`). |
| The code on **Connect** uses the wrong address | It uses the address you opened the console at | Open the console under the name other machines use. |

### AI connection, insights and assistant

| What you see | Why | What to do |
|---|---|---|
| **Test connection** says the credentials were refused (`ai_auth_failed`) | Wrong or revoked key; for Vertex AI, a service account without the *Vertex AI User* role | Enter a new key or `service.json`; check the role and the project. |
| `ai_unavailable` | The service could not be reached or did not answer in time | Check the address (and `/v1` for OpenAI-compatible servers), the network, or raise `DRIFTWISE_AI_TIMEOUT_SECONDS`. |
| `409 ai_not_configured` | No AI service is connected | An admin connects one under **Settings → AI**. |
| `409 ai_secret_unreadable` | The key that encrypts stored secrets changed (often `DRIFTWISE_SECRET_KEY`) | Enter the AI key again; set a dedicated `DRIFTWISE_ENCRYPTION_KEY` to avoid this ([Configuration](configuration.md#rotating-the-encryption-key)). |
| `429 ai_limit_reached` | This month's token limit is used up | An admin raises the limit under **Settings → AI**, or wait for the next month (UTC). |
| Insights say **Rule-based** although a service is connected | The AI notes were thrown away (a number not in the facts), the limit was reached, or the service failed | The badge's tooltip says which. |
| The assistant does not look anything up (OpenAI-compatible) | The model does not support tool calls | Choose a model that does. |
| The assistant stops with "too many steps" or "cut off" | It needed more than six rounds of lookups, or the answer reached its maximum length | Ask a narrower question. |

### Notebooks and alerts

| What you see | Why | What to do |
|---|---|---|
| Lost the JupyterLab token | It is new at each start unless `DRIFTWISE_NOTEBOOK_TOKEN` is set | Run `make notebooks` again; it prints the address with the token. |
| No JupyterLab link in the console | `DRIFTWISE_NOTEBOOK_URL` is empty or the `notebooks` switch is off | Set both, see [Notebooks](#notebooks). The console refuses an address that contains a token. |
| A channel's **Test** fails | The other side refused or is down | *Last delivery* shows the answer; a `404` usually means a wrong URL. Server errors are retried four times. |
| Alerts stopped | The channel is off, its filter excludes the event, or no worker runs | Check the channel under **Settings → Alerts** and the worker. |

---

**Next:** [use cases](use-cases.md) shows how to configure Driftwise for real scenarios,
[architecture](architecture.md) explains how it works inside, and the [API guide](api.md)
covers automation.
