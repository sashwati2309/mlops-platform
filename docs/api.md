# Driftwise REST API guide

The control plane exposes a JSON REST API under `/api/v1`. This guide explains authentication and
conventions, then walks through every endpoint group with `curl` examples. **Every response below
was captured from a real `driftwise dev` server seeded with `driftwise seed --demo`** (long values
trimmed with `…`; tokens and keys replaced by placeholders).

* Interactive docs: **Swagger UI** at `/api/docs`, **ReDoc** at `/api/redoc`
* Machine-readable contract: `/api/v1/openapi.json`, also committed as
  [`docs/api/openapi.json`](api/openapi.json) (regenerate with
  `driftwise export-openapi docs/api/openapi.json`)
* Design contract: [`docs/design/SPEC.md`](design/SPEC.md) §7

```bash
cd backend && driftwise dev --demo        # API on http://localhost:8000, admin / driftwise
export B=http://localhost:8000/api/v1
```

## Contents

1. [Authentication and roles](#1-authentication-and-roles)
2. [Conventions and errors](#2-conventions-and-errors)
3. [System and operations](#3-system-and-operations)
4. [Models and versions](#4-models-and-versions)
5. [Predictions and feedback](#5-predictions-and-feedback) · [Shadow tests](#shadow-tests)
6. [Monitoring and drift](#6-monitoring-and-drift)
7. [Jobs](#7-jobs)
8. [Datasets](#8-datasets)
9. [Policies](#9-policies)
10. [Overview, events, experiments](#10-overview-events-experiments)
11. [Users, API keys and alert channels](#11-users-api-keys-and-alert-channels)
12. [AI connection, insights and assistant](#12-ai-connection-insights-and-assistant)

---

## 1. Authentication and roles

Two credentials are accepted on every protected endpoint:

| Credential | Header | Typical client |
|---|---|---|
| Access token (JWT, HS256) from `POST /auth/login` | `Authorization: Bearer <token>` | Web console, humans |
| API key `dw_…` created under *Settings → API keys* | `X-API-Key: dw_…` | CI pipelines, services |

Roles are ordered **viewer < editor < admin**:

* `viewer` — read everything
* `editor` — also train, promote, roll back, predict, send feedback, upload datasets, edit policies,
  launch jobs, manage their own API keys
* `admin` — also manage users and alert channels, and see every API key

An API key acts with the role of the user who created it, with one exception: keys are machine
credentials, so the **session-only** routes — `/api-keys`, `/users`, `/alert-channels`,
`/ai/settings`, `/ai/usage` and `/assistant` (all methods), `PATCH /system/features/{key}` and
`POST /auth/password` — answer `403 session_required` to an API key whatever its owner's role.
A leaked key can therefore never mint its own successor or touch accounts.

A key also has an **access level**, which only ever narrows that role, and an optional expiry:

| `access` | Allows |
|---|---|
| `read` | Every `GET` route the role allows |
| `predict` | Also `POST …/predict`, `POST …/explain`, `POST /batch-predictions`, `POST /predictions/{id}/feedback` and `POST /models/{name}/feedback` |
| `full` | Everything the role allows. The default, and what keys from before version 1.1 have |

A call above the level answers `403 insufficient_scope` with `required_access` and `key_access` in
its details. After its expiry a key answers `401 api_key_expired`.

```bash
curl -s -X POST $B/auth/login -H 'Content-Type: application/json' \
  -d '{"email":"admin@driftwise.dev","password":"driftwise"}'
```

```json
{
  "access_token": "<jwt>",
  "token_type": "bearer",
  "expires_in": 43200,
  "user": {
    "id": 1, "email": "admin@driftwise.dev", "name": "Administrator", "role": "admin",
    "is_active": true, "created_at": "2026-12-20T16:29:06.962986Z",
    "last_login_at": "2026-12-20T16:29:14.733047Z"
  }
}
```

```bash
export H="Authorization: Bearer <jwt>"
curl -s $B/auth/me -H "$H"
```

```json
{"id":1,"email":"admin@driftwise.dev","name":"Administrator","role":"admin","is_active":true,
 "created_at":"2026-12-20T16:29:06.962986Z","last_login_at":"2026-12-20T16:29:14.733047Z"}
```

Wrong credentials return `401 invalid_credentials` (the same answer for unknown emails, so accounts
cannot be enumerated); a disabled account returns `403 account_disabled`; an expired token returns
`401 token_expired`, and a token issued before the user's password was changed returns
`401 token_revoked`. The role is always read from the database, so a role change takes effect on
the next request, and an API key always acts with its owner's current role. Five failed logins
for the same e-mail from the same address within five minutes lock that combination out with
`429 rate_limited` and a `Retry-After` header (configurable, see the backend README).

```json
{"error":{"code":"invalid_credentials","message":"Invalid email or password","details":{}}}
```

**Change your own password** (any role, console session only):

```bash
curl -s -X POST $B/auth/password -H "$H" -H 'Content-Type: application/json' \
  -d '{"current_password":"driftwise","new_password":"<at least 8 characters>"}'
```

The answer has the same shape as `POST /auth/login`: a **fresh token** to keep using. Every token
issued before the change is revoked (`401 token_revoked`, so other browsers are signed out); API
keys keep working. Errors: `400 invalid_password` (wrong `current_password`, throttled like failed
sign-ins with `429 rate_limited`), `422 password_unchanged` (same as the current one),
`422 validation_error` (shorter than 8 characters), `403 session_required` (called with an API
key). Admins reset someone else's password with `PATCH /users/{id} {"password": ...}`, which
revokes that user's tokens the same way; operators without a working admin account run
`driftwise reset-password EMAIL` on the server (it prompts for the new password). All three record
a `user.password_changed` event.

Tokens carry their issue time in whole seconds, so a token issued in the same second as a password
change is still accepted.

## 2. Conventions and errors

* JSON bodies and responses use **snake_case**; timestamps are ISO-8601 in UTC (`…Z`).
* Lists that can grow are paginated: `?limit=` (default 50, max 500) and `?offset=`, returning
  `{"items": [...], "total": n}` (`/jobs`, `/events`, `/models/{name}/predictions`).
* Every response carries an `X-Request-ID` header (send your own to correlate logs); predictions
  store it.
* **Every error has the same shape** — `{"error": {"code", "message", "details"}}`:

| Status | Typical codes |
|---|---|
| 401 | `not_authenticated`, `invalid_credentials`, `invalid_token`, `token_expired`, `token_revoked`, `invalid_api_key`, `api_key_expired` |
| 400 | `invalid_password` (wrong current password on `POST /auth/password`) |
| 403 | `forbidden` (role too low), `insufficient_scope` (access level of the API key too low), `session_required` (API key on a session-only route), `feature_disabled` (an optional part is switched off), `account_disabled` |
| 404 | `not_found` |
| 409 | `no_champion`, `model_exists`, `model_archived`, `model_busy`, `email_taken`, `last_admin`, `cannot_delete_self`, `no_previous_version`, `job_finished`, `dataset_in_use`, `ai_not_configured`, `ai_secret_unreadable` |
| 422 | `validation_error`, `invalid_filter`, `password_unchanged`, `schema_error`, `schema_mismatch`, `invalid_reference`, `invalid_label`, `invalid_params`, `invalid_policy`, `invalid_dataset`, `unsupported_file_type`, `too_many_rows`, `invalid_csv`, `duplicate_columns`, `invalid_ai_settings`, `ai_key_required`, `empty_question`, `question_too_long` |
| 413 | `payload_too_large` (body above `MAX_REQUEST_MB`, uploads above `MAX_UPLOAD_MB`) |
| 429 | `rate_limited` (too many failed logins; wait `Retry-After` seconds), `ai_limit_reached` (the monthly AI token limit is used up; `Retry-After` counts to the next month, UTC) |
| 500 | `internal_error`, `untrusted_model` (a model artifact failed the skops-only integrity check) |
| 503 | `registry_unavailable` (MLflow down) |

A role error (viewer trying to promote):

```json
{"error": {"code": "forbidden", "message": "This action requires the editor role",
           "details": {"required_role": "editor", "your_role": "viewer"}}}
```

A request-validation error lists the offending fields:

```json
{"error": {"code": "validation_error", "message": "Request validation failed: window_hours",
  "details": {"errors": [{"loc": ["body", "window_hours"],
                          "msg": "Input should be greater than or equal to 1",
                          "type": "greater_than_equal"}],
              "fields": ["window_hours"]}}}
```

## 3. System and operations

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/healthz` | public | Liveness: `{"status":"ok"}` |
| GET | `/readyz` | public | Readiness: 200 when the database and MLflow answer, else 503 |
| GET | `/metrics` | public | Prometheus metrics |
| GET | `/api/v1/system/info` | public | Product name, version, environment, demo flag, links, upload limit (`max_upload_mb`) |
| GET | `/api/v1/system/health` | viewer | Database, MLflow and worker status |
| GET | `/api/v1/system/notebooks` | viewer | Address of the optional JupyterLab workspace (`DRIFTWISE_NOTEBOOK_URL`) as `{"url": ...}`, `null` when not set; `403 feature_disabled` while the feature `notebooks` is off |

`/readyz` and `/metrics` need no credentials on the API port, but the bundled web container
(port 3000) answers `404` for both: readiness would tell outsiders which dependency is down, and
the metrics name models and traffic. Probe and scrape the API from the internal network
(`api:8000` on the compose network, or `127.0.0.1:8000` on the host); through the public URL use
the authenticated `GET /api/v1/system/health` instead. See
[Monitoring and logs](deployment.md#monitoring-and-logs).

```bash
curl -s http://localhost:8000/readyz
```

```json
{"status": "ready",
 "components": {"database": {"status": "up", "latency_ms": 0.197, "detail": "sqlite"},
                "mlflow": {"status": "up", "latency_ms": 2.732, "detail": "sqlite"}}}
```

```bash
curl -s $B/system/health -H "$H"
```

```json
{"status": "healthy", "version": "1.0.0", "uptime_s": 255.581,
 "components": {
   "database": {"status": "up", "latency_ms": 0.286, "detail": "sqlite"},
   "mlflow": {"status": "up", "latency_ms": 8.219, "detail": "sqlite"},
   "worker": {"status": "up", "latency_ms": 581.448, "detail": "1 worker(s) alive"}}}
```

`status` is `healthy` when everything is up, `degraded` when MLflow or the worker is down (for the
worker, `latency_ms` is the age of its last heartbeat) and `down` when the database is unreachable.

```bash
curl -s $B/system/info
```

```json
{"app_name":"Driftwise","version":"1.0.0","environment":"development","demo_mode":false,
 "mlflow_ui_url":"http://localhost:5000","object_store_console_url":"http://localhost:9001/rustfs/console/",
 "max_upload_mb":50}
```

`/metrics` (excerpt) — HTTP metrics use route templates, so label cardinality stays bounded; job and
drift gauges are read from the database at scrape time, so they are correct even when jobs run in a
separate worker process:

```text
driftwise_http_requests_total{method="POST",route="/api/v1/models/{name}/predict",status="200"} 43.0
driftwise_predictions_total{model="iris-classifier",version="3"} 43.0
driftwise_drift_share{model="iris-classifier"} 1.0
driftwise_dataset_drift{model="breast-cancer-screening"} 0.0
driftwise_jobs{status="succeeded"} 38.0
```

Also exported: `driftwise_http_request_duration_seconds` and `driftwise_prediction_latency_seconds`
histograms.

## 4. Models and versions

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/models` | viewer | Models in use with champion, challenger, drift status, traffic, live accuracy; `?archived=true` lists the archived ones |
| POST | `/models` | editor | Create a model (and queue its first training) |
| GET | `/models/{name}` | viewer | Summary + input schema + policy |
| PATCH | `/models/{name}` | editor | Change display name / description |
| GET | `/models/{name}/versions` | viewer | Versions, newest first |
| GET | `/models/{name}/versions/{v}` | viewer | Version + confusion matrix + feature importance |
| GET | `/models/{name}/versions/{v}/card?format=json` | viewer | Model card of a version; `format=md` downloads it as Markdown |
| PUT | `/models/{name}/card` | editor | Change the card's texts: `purpose`, `intended_use`, `limitations` (5,000 characters each; send only what changes) |
| GET | `/models/{name}/lineage?version=` | viewer | Lineage graph of one version, or of the newest 20 versions without `version` |
| POST | `/models/{name}/versions/{v}/promote` | editor | Make a version the champion |
| POST | `/models/{name}/rollback` | editor | Return to the `previous` champion (or a given version) |
| POST | `/models/{name}/archive` | editor | Put the model away; predictions, jobs and promotions then answer `409 model_archived` |
| POST | `/models/{name}/restore` | editor | Bring an archived model back |
| GET | `/models/{name}/compare?versions=2,3` | viewer | Side-by-side version details |
| POST | `/models/{name}/reference` | editor | Switch the reference dataset (see §8) |

In a model card, `null` means that the fact was not recorded (Markdown says "not recorded"). Both card
routes answer `403 feature_disabled` when the `model_cards` part is off.

### Lineage

`GET /models/{name}/lineage?version=3` traces a version: dataset → training job → MLflow run →
version → predictions → drift reports, and a drift report that started a retrain → that job. Without
`version` the graph holds the newest 20 versions (`truncated: true` when there are more), with at
most 3 drift reports per version instead of 10; older ones are summed up in one node. The route
answers `403 feature_disabled` while the `lineage` part is off, and `404` for an unknown version.

```json
{"model_name": "iris-classifier", "version": 4, "truncated": false, "generated_at": "2026-12-27T15:02:11Z",
 "nodes": [
  {"id": "dataset:1", "kind": "dataset", "label": "iris-reference", "timestamp": "2026-12-13T09:00:00Z",
   "link": "/datasets/1", "status": "warning", "details": {"rows": 120, "role": "reference"}},
  {"id": "feedback:4", "kind": "feedback", "label": "Labelled predictions", "timestamp": null,
   "link": "/models/iris-classifier/predictions", "status": null, "details": {"rows": 219}},
  {"id": "job:38", "kind": "job", "label": "Retrain pipeline job #38", "timestamp": "2026-12-17T23:31:20Z",
   "link": "/jobs/38", "status": "succeeded", "details": {"type": "retrain_pipeline", "trigger": "drift", "data_checks": "warning"}},
  {"id": "run:f671b547…", "kind": "run", "label": "MLflow run f671b547", "link": "/runs/f671b547…", "…": "…"},
  {"id": "version:4", "kind": "version", "label": "v4", "link": "/models/iris-classifier/versions/4",
   "status": "champion", "details": {"algorithm": "random_forest", "trigger": "drift", "metrics": {"accuracy": 0.9}}},
  {"id": "predictions:4", "kind": "predictions", "label": "1,208 predictions",
   "details": {"count": 1208, "labelled": 604, "first": "…", "last": "…"}, "…": "…"},
  {"id": "drift_report:30", "kind": "drift_report", "label": "Drift report #30", "status": "drift", "…": "…"}
 ],
 "edges": [
  {"source": "dataset:1", "target": "job:38", "kind": "trained"},
  {"source": "feedback:4", "target": "job:38", "kind": "trained"},
  {"source": "drift_report:30", "target": "job:38", "kind": "triggered"},
  {"source": "job:38", "target": "run:f671b547…", "kind": "logged"},
  {"source": "run:f671b547…", "target": "version:4", "kind": "registered"},
  {"source": "version:4", "target": "predictions:4", "kind": "served"},
  {"source": "predictions:4", "target": "drift_report:31", "kind": "checked"}
 ]}
```

Node kinds: `dataset`, `feedback` (labelled predictions a version learned from), `job`, `run`,
`version`, `predictions` (what the version served), `drift_report`. Edge kinds: `trained`,
`logged`, `produced` (a job straight to a version, when no run is known), `registered`, `served`,
`checked`, `triggered`. `link` is the node's page in the console. Ids are stable between calls.
Facts that were not recorded are left out: a version that never served has no `predictions` node.
Versions trained from 1.1 on carry the tag `driftwise.job_id`; older ones are matched with the job
whose result names them.

```bash
curl -s $B/models -H "$H"          # first item shown
```

```json
{
  "name": "iris-classifier",
  "display_name": "Iris classifier",
  "description": "Classifies iris flowers into three species from sepal and petal measurements. …",
  "task": "classification",
  "dataset": "iris",
  "n_features": 4,
  "class_names": ["setosa", "versicolor", "virginica"],
  "champion": {
    "version": 3,
    "metrics": {"accuracy": 0.875, "f1_macro": 0.8764639862679079, "precision_macro": 0.8777601410934744,
                "recall_macro": 0.8755935422602089, "log_loss": 1.596642619338693, "roc_auc_ovr": 0.9434970166102241},
    "promoted_at": "2026-12-17T23:32:40Z",
    "algorithm": "random_forest"
  },
  "challenger": null,
  "latest_version": 3,
  "n_versions": 3,
  "drift_status": "drifting",
  "last_drift_check_at": "2026-12-20T16:24:15.937008Z",
  "drift_share": 0.5,
  "predictions_24h": 319,
  "live_accuracy": 0.8807,
  "created_at": "2026-12-06T08:00:00Z",
  "updated_at": "2026-12-06T08:00:00Z"
}
```

`drift_status` comes from the latest drift report: `drifting` when the dataset drifted, `warning`
when some feature drifted or any feature's PSI exceeds 0.1, `healthy` otherwise, `unknown` before
the first check. `live_accuracy` is the accuracy of labelled predictions from the last 7 days.

**Create a model** from a built-in dataset (`iris`, `wine`, `breast_cancer`) or an uploaded one
(`"dataset": "dataset:<id>"`, optional `"target"` column). Its reference data is snapshotted to its
own file. With `train_now` (default `true`) a `train` job is queued and returned as `initial_job_id`.

```bash
curl -s -X POST $B/models -H "$H" -H 'Content-Type: application/json' \
  -d '{"name":"wine-quality","display_name":"Wine cultivar classifier","dataset":"wine","train_now":false}'
```

```json
{
  "name": "wine-quality",
  "display_name": "Wine cultivar classifier",
  "dataset": "wine",
  "n_features": 13,
  "class_names": ["cultivar_a", "cultivar_b", "cultivar_c"],
  "champion": null, "challenger": null, "latest_version": null, "n_versions": 0,
  "drift_status": "unknown",
  "schema": {
    "features": [
      {"name": "alcohol", "dtype": "numeric", "description": "Alcohol content of the wine.", "unit": "% vol"},
      {"name": "malic_acid", "dtype": "numeric", "description": "Malic acid concentration; gives green-apple sourness.", "unit": "g/L"},
      "…"
    ],
    "target": "cultivar",
    "class_names": ["cultivar_a", "cultivar_b", "cultivar_c"]
  },
  "policy": {"model_name": "wine-quality", "enabled": true, "drift_check_interval_minutes": 60, "…": "…"},
  "reference_dataset_id": 6,
  "initial_job_id": null,
  "…": "…"
}
```

**Versions** carry lineage: the algorithm, how many labelled production rows were used and what
triggered the training. In the demo, v3 is the drift-triggered retrain that replaced v1:

```bash
curl -s $B/models/iris-classifier/versions -H "$H"     # v3 shown; tags/params trimmed
```

```json
{
  "version": 3,
  "run_id": "f671b54713014143acc5d88c89335db4",
  "aliases": ["champion"],
  "status": "champion",
  "metrics": {"accuracy": 0.875, "f1_macro": 0.8764639862679079, "…": "…"},
  "params": {"algorithm": "random_forest", "n_estimators": "200", "max_depth": "None", "…": "…"},
  "tags": {"driftwise.trigger": "drift", "driftwise.algorithm": "random_forest", "driftwise.n_train": "320", "…": "…"},
  "algorithm": "random_forest",
  "created_at": "2026-12-17T23:32:00Z",
  "promoted_at": "2026-12-17T23:32:40Z",
  "promoted_by": "system",
  "reason": "auto: Candidate accuracy 0.8750 beats champion 0.8500 by 0.0250 (higher is better, required 0.0050).",
  "n_train": 320,
  "n_production_rows": 229,
  "trigger": "drift"
}
```

Version statuses: `candidate`, `champion`, `archived`, `rejected`. Aliases: `champion` (served),
`challenger` (latest candidate) and `previous` (the champion before the last promotion, used by
rollback). The `champion` alias is the source of truth: the version holding it always reports
`status: "champion"`, and a version still tagged champion without the alias (say, after a
promotion raced in another process) reports `archived`. Promotions and rollbacks of one model
are serialised, so concurrent calls never leave two champions.

```bash
curl -s -X POST $B/models/iris-classifier/versions/1/promote -H "$H" \
  -H 'Content-Type: application/json' -d '{"reason":"reproduce last week"}'
curl -s -X POST $B/models/iris-classifier/rollback -H "$H" \
  -H 'Content-Type: application/json' -d '{}'                     # back to the "previous" alias
```

Both return the resulting `ModelVersion`; serving switches immediately in the API process and
within `MODEL_CACHE_TTL_SECONDS` in other processes. Rollback without a previous champion returns
`409 no_previous_version`.

**Rollback swaps, it does not walk back.** `previous` always names the champion that was replaced
last, so a rollback from v3 to v2 makes v3 the new `previous`, and a second rollback returns to v3
(v3 → v2 → v3), like an "undo / redo" toggle. To go further back, pass a version:
`{"version": 1}` (or promote that version directly).

## 5. Predictions and feedback

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/models/{name}/predict` | editor / API key | Score up to 1000 rows with the champion |
| POST | `/models/{name}/explain` | editor / API key | How far each input moved one prediction |
| POST | `/batch-predictions` (multipart: `file`, `model_name`, `version?`) | editor / API key | Score a CSV in a background job → 201 `Job` |
| GET | `/batch-predictions/{job_id}/download` | editor / API key | The scored CSV |
| GET | `/models/{name}/predictions?labeled=&limit=&offset=` | viewer | Prediction log |
| POST | `/predictions/{id}/feedback` | editor / API key | Attach the true label to one prediction |
| POST | `/models/{name}/feedback` | editor / API key | Label many predictions |
| GET | `/models/{name}/traffic?hours=24&bucket_minutes=60` | viewer | Requests, latency and predicted classes per bucket |
| GET | `/models/{name}/performance?days=14` | viewer | Daily live accuracy from feedback |

```bash
curl -s -X POST $B/models/iris-classifier/predict -H "$H" -H 'Content-Type: application/json' -d '{
  "instances": [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2}
  ]}'
```

```json
{
  "model_name": "iris-classifier",
  "model_version": 3,
  "predictions": [
    {"id": "32f8ba95-6f76-4cc2-a9b4-c471ce1a11c8", "prediction": "setosa", "class_index": 0,
     "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}},
    {"id": "c6174ea2-9f2c-4e1a-811c-c3ba234c05e0", "prediction": "virginica", "class_index": 2,
     "probabilities": {"setosa": 0.0, "versicolor": 0.06, "virginica": 0.94}}
  ],
  "latency_ms": 25.1952
}
```

Send `"return_probabilities": false` to omit probabilities. Machines use an API key instead of a
token (here against the breast-cancer model, 30 features trimmed):

```bash
curl -s -X POST $B/models/breast-cancer-screening/predict -H "X-API-Key: $DRIFTWISE_API_KEY" \
  -H 'Content-Type: application/json' -d '{"instances":[{"mean_radius":14.1,"mean_texture":19.3, …}]}'
```

```json
{"model_name": "breast-cancer-screening", "model_version": 2,
 "predictions": [{"id": "1d90621a-02fe-4411-b224-ee9d0a06921f", "prediction": "benign", "class_index": 1,
                  "probabilities": {"malignant": 0.407394, "benign": 0.592606}}],
 "latency_ms": 5.8342}
```

Rows that do not match the schema return **422 `schema_error`** listing every problem; a model
without a champion returns **409 `no_champion`**. Every feature value must be a JSON number (a
numeric string is accepted) that is finite and within float32 range (±3.4e38, what the models can
score). The `details` object always has the same keys, each a sorted list of feature names:
`missing`, `non_numeric` (text, booleans, lists, objects), `null` (`null` or an empty string),
`non_finite` (`NaN`, `Infinity`, `1e999`), `out_of_range` (e.g. `1e39`), plus `fields` (all of
them) and `expected` (the model's features in order):

```json
{"error": {"code": "schema_error",
  "message": "Request does not match the model schema (missing: petal_length, petal_width; not a number: sepal_length; beyond the float32 range (±3.4e38): sepal_width)",
  "details": {"missing": ["petal_length", "petal_width"], "non_numeric": ["sepal_length"], "null": [],
              "non_finite": [], "out_of_range": ["sepal_width"],
              "fields": ["petal_length", "petal_width", "sepal_length", "sepal_width"],
              "expected": ["sepal_length", "sepal_width", "petal_length", "petal_width"]}}}
```

```json
{"error": {"code": "no_champion",
  "message": "Model 'wine-quality' has no champion version yet; train and promote one first",
  "details": {"model": "wine-quality"}}}
```

**Feedback** — the label is a class name, or a class index when the class names are words.
Labels are matched by name first: for a model whose classes are `1` and `2` (straight from a CSV),
`{"label": 2}` means class `"2"`, and `0` is rejected (`422 invalid_label`). Booleans are never
labels.

```bash
curl -s -X POST $B/predictions/c6174ea2-9f2c-4e1a-811c-c3ba234c05e0/feedback -H "$H" \
  -H 'Content-Type: application/json' -d '{"label":"virginica"}'
```

```json
{
  "id": "c6174ea2-9f2c-4e1a-811c-c3ba234c05e0",
  "model_name": "iris-classifier",
  "model_version": 3,
  "features": {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2},
  "prediction": "virginica",
  "class_index": 2,
  "probabilities": {"setosa": 0.0, "versicolor": 0.06, "virginica": 0.94},
  "latency_ms": 12.5976,
  "source": "ui",
  "created_at": "2026-12-20T16:29:43.329972Z",
  "label": "virginica",
  "label_at": "2026-12-20T16:31:32.405078Z",
  "correct": true
}
```

Bulk: `POST /models/{name}/feedback` with
`{"items": [{"prediction_id": "…", "label": 2}, …]}` → `{"updated": n}` (unknown ids → 404 listing
them).

**Live accuracy** shows the demo's drift episode — a dip when the petal measurements drifted on
12-17 and the recovery after the drift-triggered retrain:

```bash
curl -s "$B/models/iris-classifier/performance?days=5" -H "$H"
```

```json
[{"ts": "2026-12-16T00:00:00Z", "accuracy": 0.904,  "n_labeled": 125},
 {"ts": "2026-12-17T00:00:00Z", "accuracy": 0.65,   "n_labeled": 120},
 {"ts": "2026-12-18T00:00:00Z", "accuracy": 0.8898, "n_labeled": 118},
 {"ts": "2026-12-19T00:00:00Z", "accuracy": 0.885,  "n_labeled": 113},
 {"ts": "2026-12-20T00:00:00Z", "accuracy": 0.8716, "n_labeled": 109}]
```

```bash
curl -s "$B/models/iris-classifier/traffic?hours=3&bucket_minutes=60" -H "$H"    # one bucket shown
```

```json
{"ts": "2026-12-20T15:00:00Z", "count": 27, "avg_latency_ms": 8.5079, "p95_latency_ms": 15.2668,
 "class_counts": {"virginica": 8, "setosa": 10, "versicolor": 9}}
```

Empty buckets are included with `count: 0` and `null` latencies (draw them as gaps — `0 ms`
would read as an improvement). The series covers exactly the rolling window `[now - hours, now]`:
the first bucket is the one containing `now - hours` and counts only predictions from that instant
on, the last one is the current, still-filling bucket. A 24 h series therefore usually has 25
hourly buckets, and its counts add up to the model's `predictions_24h`.

### Explain a prediction

```bash
curl -s -X POST $B/models/iris-classifier/explain -H "$H" -H "Content-Type: application/json" \
  -d '{"instance": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}}'
```

The answer has `prediction`, `value` (the probability of the predicted class), `base_value` (the
average probability of that class for rows of the reference dataset), `n_samples` and `contributions`:
`[{feature, value, contribution}]`, largest effect first. `base_value` plus all contributions equals
`value`. Add `"version": 2` to ask another version than the champion; loading it takes a moment longer.

The contributions are sampled Shapley values with a fixed seed, so the same request always gets the
same answer. Nothing is written to the prediction log. Input errors are the same as for `predict`;
`403 feature_disabled` when the `explanations` part is off.

### Batch predictions

```bash
curl -s -X POST $B/batch-predictions -H "$H" -F file=@flowers.csv -F model_name=iris-classifier
curl -s $B/jobs/42 -H "$H"                      # until "status" is "succeeded"
curl -s $B/batch-predictions/42/download -H "$H" -o flowers-predictions.csv
```

The CSV needs a header with every input of the model; other columns are kept. The limits of dataset
uploads apply (`MAX_UPLOAD_MB`, 1,000,000 rows, 500 columns). A wrong file is refused at once:
`422 schema_mismatch`, `invalid_csv`, `duplicate_columns`, `empty_file`, `too_many_rows`,
`unsupported_file_type` or `file_too_large`. The version is fixed at upload: the champion of that
moment, or `version`.

The result has the uploaded columns plus `prediction`, `probability_<class>` for each class,
`model_version` and `error`. If the file already has such a column, the new one gets `_2`. A row with
an empty or invalid input stays in its place with the reason in `error`; the job fails only when no row
can be scored. Text that a spreadsheet could run as a formula gets a leading apostrophe; numbers stay
as they are.

The job's `result` is `{model_version, n_rows, n_failed, expires_at}`. The download answers
`409 result_not_ready` before the job has succeeded and `404 result_expired` after
`DRIFTWISE_BATCH_RETENTION_DAYS` (7). The upload is deleted when its job ends. The rows are not added to
the prediction log.

### Shadow tests

A version scores a sample of live requests in the background, next to the champion, and the two are
compared (feature switch `shadow`; off → `403 feature_disabled`). The champion's answer and latency
never wait for it: see [architecture](architecture.md#shadow-tests-scoring-in-the-background).

| Method and path | Role | |
|---|---|---|
| `GET /models/{name}/shadow-tests?version=&status=&limit=&offset=` | viewer | Newest first, each with its live numbers and verdict (`limit` ≤ 100, default 20) |
| `POST /models/{name}/shadow-tests` | editor | Start one: `{"version": 4, "sample_rate": 0.25, "max_requests": 5000, "ends_at": "2026-12-30T12:00:00Z"}`; only `version` is required |
| `GET /models/{name}/shadow-tests/{id}` | viewer | One test |
| `POST /models/{name}/shadow-tests/{id}/stop` | editor | Stop it; the numbers and verdict are frozen in `result` |
| `GET /models/{name}/shadow-tests/{id}/rows?disagreements=&limit=&offset=` | viewer | Both answers per row, newest first, linked by `prediction_id` |

Start and stop need a `full` API key (a `predict` key cannot). `sample_rate` is in (0, 1] and is drawn
per request; `ends_at` needs a time zone and must lie in the future. Refusals: `409 shadow_running`
(another test of the model runs; stop it first), `shadow_is_champion`, `no_champion`,
`model_archived`, `shadow_not_running` (stop on an ended test), `404` for an unknown version and
`422 invalid_shadow_test`.

```bash
curl -s -X POST $B/models/iris-classifier/shadow-tests -H "$H" -H 'Content-Type: application/json' \
  -d '{"version":5,"sample_rate":0.5,"max_requests":2000}'
curl -s $B/models/iris-classifier/shadow-tests/3 -H "$H"
```

```json
{"id": 3, "model_name": "iris-classifier", "version": 5, "champion_version": 4, "status": "running",
 "sample_rate": 0.5, "max_requests": 2000, "ends_at": null, "origin": "manual", "auto_promote": false,
 "requests_sampled": 412, "rows_scored": 412, "dropped": 0, "errors": 0, "last_error": null,
 "started_by": "editor@driftwise.dev", "started_at": "2026-12-27T15:02:11Z",
 "finished_at": null, "finished_by": null, "finish_reason": null,
 "stats": {"samples": 412, "agreements": 398, "labeled": 120, "champion_correct": 111, "shadow_correct": 113,
           "agreement_rate": 0.966019, "champion_accuracy": 0.925, "shadow_accuracy": 0.941667,
           "accuracy_delta": 0.016667,
           "champion_latency": {"mean_ms": 3.1, "p50_ms": 2.8, "p95_ms": 6.2},
           "shadow_latency": {"mean_ms": 4.4, "p50_ms": 4.1, "p95_ms": 8.9}},
 "verdict": {"passed": true, "reason": "passed",
             "message": "the shadow test passed: 412 rows, agreement 96.6%",
             "checks": [{"name": "samples", "required": 200, "actual": 412, "passed": true},
                        {"name": "agreement", "required": 0.9, "actual": 0.966019, "passed": true}]},
 "rule": {"min_samples": 200, "min_agreement": 0.9, "min_labeled": 0, "min_accuracy_delta": 0.0},
 "required_by_gate": false, "result": null}
```

* `stats` are computed over every stored row of the test (latency over the newest 5,000). Accuracy
  counts rows whose champion prediction got a label through `/feedback`, for both versions.
* `verdict` judges the live numbers with the model's current policy (`shadow_min_*`, see
  [policies](#9-policies)). Its `reason` is `passed`, `too_few_samples`, `too_few_labels`,
  `low_agreement` or `accuracy_dropped`; `checks` lists every requirement.
* `dropped` counts sampled requests that found the background queue full; `errors` the ones the
  version failed to score (`last_error` says why). Neither affects the champion's answer.
* `origin` is `gate` when training started the test for a candidate the gate holds back
  (`shadow_not_passed`); `auto_promote` then says whether a pass promotes it.
* `finish_reason`: `manual`, `budget`, `time`, `evidence` (a gate test with enough rows), `promoted`
  (the version became champion), `replaced` (a newer gate test), `archived`. The first three of the
  automatic ones end as `completed`, the others as `stopped`. The worker closes tests whose end time
  passed on its scheduler tick.
* Events: `shadow.started`, `shadow.stopped`, `shadow.completed` (payload with `test_id`, `verdict`,
  `stats`).
* Metric: `driftwise_shadow_requests_total{model, outcome}` with `queued`, `dropped`, `scored`,
  `failed`.

## 6. Monitoring and drift

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/models/{name}/drift/check` | editor | Queue a drift check (`{window_hours?, min_samples?}`) → `Job` |
| GET | `/models/{name}/drift/reports?limit=` | viewer | Report summaries, newest first |
| GET | `/drift/reports/{id}` | viewer | Per-feature statistics and histograms |
| GET | `/models/{name}/drift/timeline?days=30` | viewer | Drift share and PSI per feature over time |
| GET | `/monitoring/summary` | viewer | Drift status of every model |
| POST | `/models/{name}/demo-story` | editor | [Simulate drift](#simulate-drift): made-up drifted traffic, a check, the normal retrain → 202 `DemoStory` |
| GET | `/models/{name}/demo-story` | viewer | The latest demo story as four steps |

A drift check compares the model's reference data with the predictions of the last `window_hours`
(policy default 24 h; at least `min_samples`). Each feature gets a Kolmogorov–Smirnov test, the
Population Stability Index and the Jensen–Shannon distance; a feature drifts when
`PSI ≥ psi_threshold` or when `KS p-value < ks_pvalue_threshold` and `PSI ≥ 0.1`; the dataset
drifts when the share of drifted features reaches `drift_share_threshold`.

```bash
curl -s -X POST $B/models/iris-classifier/drift/check -H "$H" \
  -H 'Content-Type: application/json' -d '{"window_hours":24}'
```

```json
{"id": 37, "type": "drift_check", "model_name": "iris-classifier", "status": "queued", "trigger": "manual",
 "params": {"window_hours": 24}, "result": null, "error": null, "logs": "", "progress": 0.0,
 "created_by": "admin@driftwise.dev", "created_at": "2026-12-20T16:31:46.606551Z",
 "started_at": null, "finished_at": null, "duration_s": null, "cancel_requested": false}
```

Poll `GET /jobs/37` until it finishes (the in-process worker picked it up within a second):

```json
{
  "id": 37, "type": "drift_check", "status": "succeeded",
  "result": {"report_id": 30, "skipped": false, "dataset_drift": true, "drift_share": 1.0,
             "n_drifted": 4, "n_features": 4, "n_current": 596, "retrain_job_id": 38},
  "logs": "16:31:47 INFO    driftwise.job.drift_check: Job 37 (drift_check) started for iris-classifier …\n16:31:47 INFO    driftwise.services.monitoring: Comparing 120 reference rows with 596 production rows for iris-classifier\n16:31:47 INFO    driftwise.services.monitoring: Drift check for iris-classifier: dataset_drift=True drift_share=1.00 (4/4 features)\n16:31:47 INFO    driftwise.services.events: event retrain.triggered: Retraining triggered for Iris classifier\n…",
  "progress": 1.0, "duration_s": 0.036, "…": "…"
}
```

Because the policy has `auto_retrain` on, the check queued **retrain job 38** (trigger `drift`) —
see §7 for what happened next. When fewer than `min_samples` predictions are in the window the job
still succeeds with `{"skipped": true, "reason": "insufficient_samples"}`.

```bash
curl -s $B/drift/reports/15 -H "$H"          # one feature shown, histogram trimmed
```

```json
{
  "id": 15, "dataset_drift": true, "drift_share": 0.5,
  "thresholds": {"ks_pvalue": 0.01, "psi": 0.25, "psi_min_for_ks": 0.1, "drift_share": 0.5},
  "features": [{
    "feature": "petal_length",
    "ks_statistic": 0.5426470588235295,
    "p_value": 1.2103980658717106e-22,
    "psi": 4.8011385709803935,
    "js_distance": 0.7244541716731817,
    "drifted": true,
    "reference_stats": {"mean": 3.77, "std": 1.7685202474233135, "min": 1.1, "p25": 1.6, "p50": 4.25, "p75": 5.1, "max": 6.9},
    "current_stats": {"mean": 5.865565098039215, "std": 3.0188343266840656, "min": 1.109, "p25": 2.43255, "p50": 6.7339, "p75": 8.43695, "max": 11.3608},
    "histogram": {"bin_edges": [1.1, 1.61304, 2.12608, 2.63912, "…"],
                  "reference": [0.3, 0.0333, 0.0, 0.0083, "…"],
                  "current": [0.0235, 0.0941, 0.1922, 0.0627, "…"]}
  }, "…"],
  "prediction_drift": {"feature": "prediction", "…": "…"},
  "…": "…"
}
```

```bash
curl -s "$B/models/iris-classifier/drift/timeline?days=30" -H "$H"     # one point shown
```

```json
{"report_id": 15, "created_at": "2026-12-20T16:24:15.937008Z", "drift_share": 0.5, "dataset_drift": true,
 "features": {"sepal_length": 0.0300, "sepal_width": 0.0097, "petal_length": 4.8011, "petal_width": 3.6144}}
```

```bash
curl -s $B/monitoring/summary -H "$H"
```

```json
[{"model_name": "iris-classifier", "display_name": "Iris classifier", "drift_status": "drifting",
  "drift_share": 1.0, "last_check_at": "2026-12-20T16:31:47.505420Z", "n_drifted": 4, "n_features": 4},
 {"model_name": "breast-cancer-screening", "display_name": "Breast cancer screening", "drift_status": "warning",
  "drift_share": 0.13333333333333333, "last_check_at": "2026-12-20T16:24:15.937008Z", "n_drifted": 4, "n_features": 30}]
```

`drift.detected` and `drift.cleared` events are emitted only when a model's drift state changes.

### Live accuracy

Feature `accuracy_alerts` (on by default; `403 feature_disabled` while it is off).

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/models/{name}/accuracy?days=14` | viewer | State, the rule as it applies now, and the checks of the last `days` (1–365) |
| POST | `/jobs` with `{"type": "accuracy_check", "model_name": …}` | editor | Check now (`params`: `window_hours?`, `min_labels?`) |

A check counts the labelled predictions of the **current champion** made in the policy's
`accuracy_window_hours` and compares the share that was right with a threshold: the higher of
`accuracy_floor` and the champion's hold-out accuracy minus `accuracy_drop`. With fewer than
`accuracy_min_labels` labels the check decides nothing (`insufficient_labels`). Scheduled checks
run with the drift checks (`drift_check_interval_minutes`), while `accuracy_enabled` is on.

```bash
curl -s "$B/models/wine-cultivar-classifier/accuracy?days=1" -H "$H"
```

```json
{"model_name": "wine-cultivar-classifier", "state": "low", "state_since": "2026-12-26T12:00:02Z",
 "state_version": 2, "enabled": true, "action": "alert", "floor": null, "drop": 0.05,
 "window_hours": 48, "min_labels": 30, "champion_version": 2, "baseline": 0.9722, "threshold": 0.9222,
 "latest": {"id": 48, "model_name": "wine-cultivar-classifier", "model_version": 2, "job_id": 131,
            "created_at": "2026-12-27T12:00:02Z", "window_start": "2026-12-25T12:00:02Z",
            "window_end": "2026-12-27T12:00:02Z", "n_labeled": 105, "n_correct": 96,
            "accuracy": 0.9143, "baseline": 0.9722, "threshold": 0.9222, "status": "low"},
 "checks": ["…oldest first…"]}
```

| `status` of a check | Meaning |
|---|---|
| `ok` / `low` | At or above / below the threshold. These two decide the `state`. |
| `insufficient_labels` | Fewer labels than `min_labels`; the state stays as it was. |
| `no_threshold` | No rule applies (only `accuracy_drop`, and the champion has no recorded accuracy). |
| `no_champion` | The model has no champion yet. |

`accuracy.dropped` is emitted when the state turns `low`, `accuracy.recovered` when it turns `ok`
again; never twice in a row. Their payload is `{check_id, model_version, accuracy, threshold,
baseline, n_labeled, window_hours}`. `accuracy.dropped` is a `warning` when `accuracy_action` is
`alert` or `both`, and `info` for `retrain`, so alert channels with the default minimum severity
only page for the first two. With `retrain` or `both`, a low check queues a `retrain_pipeline` with
the trigger `accuracy` and `params: {"accuracy_check_id": …}` unless a `train` or
`retrain_pipeline` of the model is queued or running, or a drift or accuracy retrain succeeded
within `accuracy_window_hours`. Such a retrain skips the drift check; its result has `reason:
"accuracy"`, `live_accuracy`, `accuracy_threshold` and `n_labeled` next to the training result, and
the new version's `trigger` is `accuracy`.

### Simulate drift

For demonstrations ([user guide](user-guide.md#simulate-drift)); feature `simulate_drift`. The story
sends `n` made-up requests whose inputs moved by `drift` through the serving path (source
`simulator`, 60 % labelled), checks exactly that window for drift, and lets the policy queue the
retrain. With `retrain` (default `true`) it queues the retrain itself when the policy would not. The
approval gate decides as usual.

| Field | Default | Meaning |
|---|---|---|
| `n` | `600` | 1–5,000 requests; raised to the policy's `min_samples` when lower |
| `drift` | `0.7` | 0.1–1: the mean moves by `drift × 2` standard deviations and the spread grows |
| `drift_features` | `[]` | Inputs to move; empty = every input. Unknown names → `422 invalid_params` |
| `retrain` | `true` | Retrain even when the policy would not (auto-retrain off, or a drift retrain ran recently) |
| `seed` | — | Repeatable traffic |

```bash
curl -s -X POST $B/models/iris-classifier/demo-story -H "$H" \
  -H 'Content-Type: application/json' -d '{"drift":0.7}'
```

The answer (202) and every `GET /models/{name}/demo-story` have the same shape. Poll while `status`
is `running`; each step is `waiting`, `running`, `done`, `skipped` or `failed`, and names the job that
does it. A real answer of a second story, a few minutes after the first:

```json
{"job_id": 40, "model_name": "iris-classifier", "simulated": true, "status": "finished",
 "created_at": "2026-12-27T15:32:40.319169Z", "created_by": "admin@driftwise.dev",
 "params": {"n": 600, "drift": 0.7, "drift_features": [], "retrain": true},
 "steps": [
   {"key": "traffic", "label": "Send simulated drifted traffic", "state": "done",
    "detail": "600 requests, 341 with the right answer", "job_id": 40},
   {"key": "check", "label": "Run a drift check", "state": "done",
    "detail": "Drift found: 4 of 4 inputs (100%)", "job_id": 40},
   {"key": "retrain", "label": "Retrain on the labelled answers", "state": "done",
    "detail": "Queued by the demo story: a drift retrain ran recently; trained v5", "job_id": 41},
   {"key": "gate", "label": "Approval gate", "state": "done",
    "detail": "v5 was held back: Candidate accuracy 0.8500 vs champion 0.8625: improvement -0.0125 is below the required 0.0050 (higher is better).",
    "job_id": 41}],
 "report_id": 32, "retrain_job_id": 41, "new_version": 5, "promoted": false, "cooldown_s": 288}
```

The champion of the first story had already learned the shifted inputs, so the gate kept it. Errors:
`409 demo_story_running` (with `details.job_id`) while one runs for the model, `429
demo_story_cooldown` with `Retry-After` within `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS` (300) of the
last one, `409 no_champion`, `409 model_archived`. `GET` answers `null` while none has run. The
drift report of a story has `"simulated": true`, and its events say "(simulated)". The job type is
`demo_story`; it is not accepted by `POST /jobs`.

## 7. Jobs

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/jobs?model=&status=&type=&limit=&offset=` | viewer | Jobs, newest first (`status`/`type` accept comma lists; unknown values → 422) |
| POST | `/jobs` | editor | Launch a job → 201 `Job` |
| GET | `/jobs/{id}` | viewer | Status, progress, result and captured logs |
| POST | `/jobs/{id}/cancel` | editor | Cancel a queued job; flag a running one |

| `type` | `params` | `result` |
|---|---|---|
| `train` | `algorithm?` (`random_forest`, `gradient_boosting`, `logistic_regression`), `hyperparams?`, `include_feedback?`, `auto_promote?`, `seed?` | `version`, `metrics`, `champion_metrics`, `decision`, `promoted`, `n_production_rows`, … |
| `drift_check` | `window_hours?`, `min_samples?` | `report_id`, `dataset_drift`, `drift_share`, `retrain_job_id` |
| `retrain_pipeline` | train params + `force?`, `window_hours?`, `min_samples?` | drift result merged with the train result, `retrained` (an accuracy retrain: `reason`, `live_accuracy`, `accuracy_threshold` instead of the drift result) |
| `accuracy_check` (feature `accuracy_alerts`) | `window_hours?`, `min_labels?` | `check_id`, `status`, `model_version`, `accuracy`, `threshold`, `baseline`, `n_labeled`, `transition`, `retrain_job_id` |
| `simulate_traffic` | `n` (200), `drift` (0–1), `drift_features?`, `label_fraction` (0.5), `noise?`, `seed?` | `n`, `labeled` |
| `seed_demo` (admin) | — | seed summary |
| `tune` (feature `tuning`) | `algorithms?` (all three), `search?` (`grid` or `random`), `max_trials?` per algorithm (4, 1–20), `time_budget_s?` (300, 10–3600), `include_feedback?`, `auto_promote?`, `seed?` (42) | the `train` result of the winner + `tuning` (every trial, ranks, the winner, the budget) |
| `batch_predict` (not through `POST /jobs`, see [§5](#batch-predictions)) | `file`, `filename`, `n_rows`, `version` | `model_version`, `n_rows`, `n_failed`, `expires_at` |
| `demo_story` (not through `POST /jobs`, see [Simulate drift](#simulate-drift)) | `n`, `drift`, `drift_features`, `retrain`, `simulated`, `seed?` | `n`, `labeled`, `report_id`, `dataset_drift`, `drift_share`, `retrain_job_id`, `retrain_reason`, `simulated` |

`status` takes `queued`, `running`, `succeeded`, `failed`, `cancelled` and `type` takes `train`,
`drift_check`, `retrain_pipeline`, `simulate_traffic`, `seed_demo`, `batch_predict`, `accuracy_check`, `tune`, `demo_story` (one value or a comma list); an
unknown value answers `422 invalid_filter` (`details: {field, invalid, allowed}`) instead of an
empty page. `GET /events?severity=` is validated the same way (`422 validation_error`).

`hyperparams` of `train` and `retrain_pipeline` jobs are checked when the job is created, with
scikit-learn's own parameter validation for the chosen algorithm (default `random_forest`):
unknown names (`{"foo": 1}`) and bad values (`{"n_estimators": -5}`) answer
`422 invalid_params` with `details: {algorithm, errors: [{loc, msg}]}` and nothing is queued.

**Data checks** (feature `data_checks`). `train`, `retrain_pipeline` (when it trains) and `tune`
jobs check the rows they will use against the reference profile before training, and store the
report in the job's `data_checks` (also when the job fails on it; `null` when the part is off):

```json
{"status": "warning", "policy": "warn", "summary": "2 problems found (missing values, ranges).",
 "n_issues": 2, "source": "training", "checked_at": "2026-12-27T15:01:02+00:00", "job_id": 41,
 "model_name": "iris-classifier", "dataset_id": 1, "reference_dataset_id": 1,
 "n_rows": 160, "n_reference_rows": 120, "n_production_rows": 40,
 "thresholds": {"max_missing_share": 0.05, "max_out_of_range_share": 0.01, "range_margin": 0.1},
 "checks": [
  {"key": "missing_values", "label": "Missing values", "passed": false, "n_issues": 1,
   "issues": [{"message": "6.2% of sepal_width is empty (the reference has 0.0%)", "feature": "sepal_width", "value": 0.0625, "limit": 0.05}],
   "details": {"shares": {"sepal_length": 0.0, "sepal_width": 0.0625, "…": "…"}}},
  {"key": "types", "label": "Types", "passed": true, "n_issues": 0, "issues": [], "details": {}},
  {"key": "ranges", "label": "Ranges", "passed": false, "n_issues": 1,
   "issues": [{"message": "40 value(s) of petal_length (25.0%) lie outside 0.41 … 7.49", "feature": "petal_length", "value": 0.25, "limit": 0.01}],
   "details": {"bounds": {"petal_length": {"low": 0.41, "high": 7.49, "observed_min": 1.0, "observed_max": 40.0}, "…": "…"}}},
  {"key": "new_categories", "label": "New categories", "passed": true, "n_issues": 0, "issues": [], "details": {"checked": true}}
 ]}
```

`status` is `passed`, `warning` (problems; policy `warn`, the job goes on) or `failed` (problems;
policy `block`): the job then fails before training with `error` "Data checks failed and the policy
blocks training: …". Either outcome with problems records a `data_checks.failed` event (severity
`warning` or `error`). `issues` lists at most 50 problems per check; `n_issues` counts all.

**Tuning** (`tune`, feature `tuning`; `POST /jobs` answers `403 feature_disabled` while it is off,
and a queued job fails if the part is switched off before it runs). The result holds the winner's
training (`version`, `decision`, …) and `tuning`:

```json
{"metric": "accuracy", "search": "grid", "seed": 42, "algorithms": ["random_forest", "logistic_regression"],
 "max_trials": 2, "time_budget_s": 300, "parent_run_id": "8c1e…", "running": false,
 "n_trials": 4, "n_succeeded": 4, "n_failed": 0, "n_skipped": 0, "best_index": 2, "best_run_id": "51d0…",
 "notes": [], "n_fit_rows": 72, "n_validation_rows": 24, "search_s": 0.84, "budget_exhausted": false,
 "trials": [
  {"index": 0, "algorithm": "random_forest", "hyperparams": {}, "status": "ok",
   "metrics": {"accuracy": 0.9167, "log_loss": 0.21, "…": "…"}, "fit_s": 0.31, "error": null,
   "eligible": true, "rank": 2, "run_id": "a3f2…"},
  "…"
 ]}
```

Trials are fitted on part of the training rows and scored on the rest (`metrics` are validation
scores); the hold-out the gate uses is never part of the search. `hyperparams` holds what differs
from the algorithm's defaults (`{}` = the defaults). The winner has the best `metric` (the policy's
`promotion_metric`) among the trials within `guardrail_tolerance` of the best trial on every
guardrail metric (`eligible`); ties go to the guardrail metrics, then to the lower `index`. While
the job runs, `result.tuning` already lists the finished trials with `running: true` and no ranks.
Each trial is an MLflow run tagged `driftwise.kind=tuning_trial` and `driftwise.job_id`, nested
(`mlflow.parentRunId`) under a parent run tagged `driftwise.kind=tuning`, with metrics named
`val_<metric>` and `fit_seconds`. The registered version is tagged `driftwise.tuning_run_id`.

A failed job's `error` and `logs` hold a one-line summary (`Error: ValueError: …`, install paths
shown as `<python>`); the full traceback is written to the server log only, since every viewer
can read job logs.

The drift-triggered retrain from §6 trained v4 on 219 labelled production rows — and the
**promotion gate protected production**: the champion, re-scored on the candidate's own hold-out
set, was still better, so v4 was rejected:

```bash
curl -s $B/jobs/38 -H "$H"
```

```json
{
  "id": 38, "type": "retrain_pipeline", "model_name": "iris-classifier", "status": "succeeded", "trigger": "drift",
  "params": {"drift_report_id": 30},
  "result": {
    "report_id": 30, "dataset_drift": true, "drift_share": 1.0,
    "version": 4, "algorithm": "random_forest",
    "metrics": {"accuracy": 0.9, "f1_macro": 0.895988, "log_loss": 0.195473, "roc_auc_ovr": 0.98783, "…": "…"},
    "champion_version": 3,
    "champion_metrics": {"accuracy": 0.9375, "f1_macro": 0.93454, "log_loss": 0.227237, "…": "…"},
    "champion_metrics_source": "holdout",
    "decision": {"promote": false, "reason": "did_not_beat_champion",
                 "message": "Candidate accuracy 0.9000 vs champion 0.9375: improvement -0.0375 is below the required 0.0050 (higher is better).",
                 "metric": "accuracy", "candidate_value": 0.9, "champion_value": 0.9375, "delta": -0.0375,
                 "guardrails": [{"metric": "log_loss", "candidate": 0.195473, "champion": 0.227237, "tolerance": 0.05, "passed": true},
                                {"metric": "roc_auc_ovr", "candidate": 0.98783, "champion": 0.98911, "tolerance": 0.05, "passed": true}]},
    "promoted": false, "n_train": 320, "n_test": 80, "n_production_rows": 219, "trigger": "drift", "retrained": true
  },
  "logs": "…\n16:31:48 INFO    driftwise.services.training: Registered iris-classifier v4 as challenger\n16:31:48 INFO    driftwise.services.training: Promotion decision for v4: did_not_beat_champion — …\n16:31:49 INFO    driftwise.job.retrain_pipeline: Job 38 succeeded in 1.5s\n",
  "progress": 1.0, "duration_s": 1.476, "…": "…"
}
```

**The promotion gate** (`decision.reason`): `no_champion` (first version, promoted),
`beats_champion` (better by at least `promotion_min_delta` on `promotion_metric`, and every
guardrail held), `did_not_beat_champion`, `below_floor`, `metric_missing`, and
**`guardrail_failed`** — the candidate beat the champion on the primary metric but regressed on a
guardrail metric by more than `guardrail_tolerance` (for example accuracy +0.04 while log loss went
from 0.127 to 2.399: an overconfident, badly calibrated model), and **`shadow_not_passed`** — it
passed everything above, but the policy has `require_shadow` and there is no passed
[shadow test](#shadow-tests) of this version against this champion. Such a candidate is not
rejected: it stays the challenger, a test starts for it (the job result names it in
`shadow_test_id`) and `decision.shadow` holds `{required, test_id, rule, passed, reason, message,
checks}`. When the test completes it promotes the candidate (with auto-promote) or rejects it on
`low_agreement` / `accuracy_dropped`. Whenever a champion exists,
`decision.guardrails` reports each guardrail metric for both models (`candidate`/`champion` are
`null` when either side lacks the metric, which then passes). The champion is always re-scored on
the candidate's own hold-out (`champion_metrics_source: "holdout"`), so both sides of every
comparison see the same rows.

Launch jobs directly:

```bash
curl -s -X POST $B/jobs -H "$H" -H 'Content-Type: application/json' \
  -d '{"type":"simulate_traffic","model_name":"iris-classifier","params":{"n":300,"drift":0.6,"drift_features":["petal_length"]}}'
curl -s -X POST $B/jobs -H "$H" -H 'Content-Type: application/json' \
  -d '{"type":"train","model_name":"iris-classifier","params":{"algorithm":"gradient_boosting"}}'
```

Invalid parameters return `422 invalid_params` with per-field errors; cancelling a finished job
returns `409 job_finished`. Jobs launched with an API key get `trigger: "api"`, scheduled drift
checks `schedule`, automatic retrains `drift`.

## 8. Datasets

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/datasets?model=` | viewer | Datasets, newest first |
| POST | `/datasets` (multipart: `file`, `name?`, `model_name?`, `kind?`) | editor | Upload a CSV |
| GET | `/datasets/{id}` | viewer | Metadata + profile + first 50 rows + `checks` (the newest data check) |
| POST | `/datasets/{id}/checks` | editor | Check the file against its model's reference → `DataCheckReport` (feature `data_checks`) |
| DELETE | `/datasets/{id}` | admin | Delete the dataset and its file → 204 (`409 dataset_in_use` while it is a model's reference) |
| POST | `/models/{name}/reference` | editor | Make a dataset the model's reference (`{dataset_id}`) |

```bash
curl -s -X POST $B/datasets -H "$H" -F file=@week51.csv \
  --form-string name=iris-week-51 --form-string model_name=iris-classifier --form-string kind=training
```

```json
{"id": 5, "name": "iris-week-51", "model_name": "iris-classifier", "kind": "training", "n_rows": 3, "n_cols": 5,
 "columns": ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"],
 "created_by": "admin@driftwise.dev", "created_at": "2026-12-20T16:33:19.091329Z"}
```

With `model_name` the file is validated against the model's schema (`reference`/`training` kinds also
need a valid target column):

```json
{"error": {"code": "schema_mismatch",
  "message": "The CSV does not match the model schema: missing columns: sepal_width, petal_width; non-numeric columns: sepal_length",
  "details": {"missing": ["sepal_width", "petal_width"], "non_numeric": ["sepal_length"], "invalid_labels": [],
              "expected_columns": ["sepal_length", "sepal_width", "petal_length", "petal_width"]}}}
```

`checks` in `GET /datasets/{id}` is the newest data check of the file (the report shape is in
[§7](#7-jobs)): a training that used it as reference (`source: "training"`, with `job_id`), or
`POST /datasets/{id}/checks` (`source: "dataset"`), which compares the file with the profile of its
model's reference and stores the result. An upload with `model_name` (kind `upload` or `training`)
is checked on arrival. A dataset without a model answers `409 no_model`, a model without a
reference `409 no_reference`. Both are `null` / `403 feature_disabled` while `data_checks` is off.

Files are stored under `DATA_DIR` with generated names; nothing is ever overwritten, and an upload
that fails at any step leaves no file behind. A model's reference data only changes through
`POST /models/{name}/reference`, which records a `reference.changed` event
(`payload: {dataset_id, previous_dataset_id}`; setting the current reference again is a no-op).

`DELETE /datasets/{id}` (admin) removes the row and its file under `DATA_DIR` and records
`dataset.deleted`. A dataset that is any model's current reference is refused:

```json
{"error": {"code": "dataset_in_use",
  "message": "Dataset 3 is the reference of iris-classifier; point those models at another reference first",
  "details": {"models": ["iris-classifier"]}}}
```

**A reference must be able to train a model.** Creating a model from an upload
(`"dataset": "dataset:<id>"`) and `POST /models/{name}/reference` refuse a dataset with fewer than
20 complete rows, fewer than two classes, a class with a single row, a feature column with no
values, or infinite / beyond-float32 values — with every problem at once:

```json
{"error": {"code": "invalid_reference",
  "message": "This dataset cannot be a reference: 5 complete rows (at least 20 are needed)",
  "details": {"problems": ["too_few_rows"], "n_rows": 5, "n_complete_rows": 5, "min_rows": 20,
              "min_rows_per_class": 2, "class_counts": {"setosa": 3, "versicolor": 2},
              "rare_classes": [], "empty_features": [], "non_finite_features": [],
              "out_of_range_features": []}}}
```

Problem codes: `too_few_rows`, `single_class`, `rare_classes`, `empty_features`,
`non_finite_values`, `out_of_range_values`.

A model created from an upload uses the numeric columns as features; `ignored_columns` in the
model (on `POST /models` and `GET /models/{name}`) lists the columns it left out (text or boolean
columns — categorical features are out of scope), e.g. `["color"]`. Class names come from the
target values (`1.0` → `"1"`, numeric classes sorted numerically).

Upload limits: UTF-8 CSV text (a leading byte-order mark is fine) with a `.csv`, `.txt` or no
extension (`422 unsupported_file_type` otherwise), no binary content (`422 invalid_csv`), at most
1,000,000 rows (`422 too_many_rows`) and 500 columns, unique column names
(`422 duplicate_columns`, checked before parsing so `x` and `x.1` never appear), and
`MAX_UPLOAD_MB` (`413` while streaming). Any directory part of the client's file name is
discarded. Values pandas can read but statistics cannot bin (±1e308) still upload; their
histogram is simply empty.

## 9. Policies

`GET /models/{name}/policy` (viewer) and `PUT /models/{name}/policy` (editor). `PUT` accepts any
subset of the fields; omitted fields keep their value, and so does `null`, except for
`accuracy_floor` and `accuracy_drop`, which `null` clears. Ranges are validated (422
`invalid_policy` with `details.fields`). Changing an `accuracy_*` field while the feature
`accuracy_alerts` is off answers `403 feature_disabled`; sending their current values is fine.

```bash
curl -s -X PUT $B/models/iris-classifier/policy -H "$H" -H 'Content-Type: application/json' \
  -d '{"drift_check_interval_minutes":30,"promotion_min_delta":0.01}'
```

```json
{"model_name": "iris-classifier", "enabled": true, "drift_check_interval_minutes": 30, "window_hours": 24,
 "min_samples": 100, "drift_share_threshold": 0.5, "ks_pvalue_threshold": 0.01, "psi_threshold": 0.25,
 "auto_retrain": true, "auto_promote": true, "promotion_metric": "accuracy", "promotion_min_delta": 0.01,
 "guardrail_metrics": ["log_loss", "roc_auc_ovr"], "guardrail_tolerance": 0.05,
 "include_feedback": true, "accuracy_enabled": true, "accuracy_floor": null, "accuracy_drop": 0.05,
 "accuracy_window_hours": 24, "accuracy_min_labels": 30, "accuracy_action": "alert",
 "updated_at": "2026-12-20T16:33:08.181034Z", "updated_by": "admin@driftwise.dev"}
```

| Field | Meaning | Range |
|---|---|---|
| `enabled` | Scheduler runs drift checks for this model | — |
| `drift_check_interval_minutes` | Scheduled check cadence | 1 – 10080 |
| `window_hours` | Production window compared with the reference (also the auto-retrain cooldown) | 1 – 2160 |
| `min_samples` | Predictions needed in the window | 2 – 1 000 000 |
| `drift_share_threshold` | Share of drifted features that flags dataset drift | 0.01 – 1 |
| `ks_pvalue_threshold` / `psi_threshold` | Per-feature tests | 0.0001 – 0.5 / 0.01 – 10 |
| `auto_retrain` | Queue a `retrain_pipeline` when drift is detected | — |
| `auto_promote` | Promote candidates that pass the gate | — |
| `promotion_metric` | `accuracy`, `f1_macro`, `precision_macro`, `recall_macro`, `roc_auc_ovr`, `log_loss` (lower is better) | — |
| `promotion_min_delta` | Required improvement over the champion | 0 – 0.5 |
| `guardrail_metrics` | Secondary metrics (same names as `promotion_metric`) a candidate may not regress on while it beats the champion; `[]` turns guardrails off. Default `["log_loss", "roc_auc_ovr"]` | no repeats |
| `guardrail_tolerance` | Largest allowed regression of each guardrail metric, in its own units (log loss may rise, ROC AUC may drop, by at most this much). Default `0.05` | 0 – 1 |
| `include_feedback` | Train on labelled production rows as well as the reference | — |
| `accuracy_enabled` | Scheduler runs live accuracy checks for this model (feature `accuracy_alerts`) | — |
| `accuracy_floor` | Lowest acceptable live accuracy; `null` = no absolute floor. Default `null` | 0 – 1 |
| `accuracy_drop` | Largest allowed fall below the champion's hold-out accuracy, in accuracy points; `null` = only the floor. Default `0.05`. At least one of the two must be set; with both, the higher threshold counts | 0 – 0.5 |
| `accuracy_window_hours` | Labelled predictions made in this time are counted (also the accuracy-retrain cooldown). Default `24` | 1 – 2160 |
| `accuracy_min_labels` | Fewer labels decide nothing. Default `30` | 1 – 1 000 000 |
| `accuracy_action` | `alert`, `retrain` or `both`. Default `alert` | — |
| `data_check_policy` | `warn` (default) or `block`: what problems found by the data checks before training do | — |
| `require_shadow` | The gate also wants a passed [shadow test](#shadow-tests) (decision `shadow_not_passed` otherwise). Default `false` | — |
| `shadow_min_samples` | Rows a shadow test must score with both versions. Default `200` | 10 – 1 000 000 |
| `shadow_min_agreement` | Lowest agreement rate; `0` does not check it. Default `0.9` | 0 – 1 |
| `shadow_min_labeled` | Labelled rows needed to compare accuracy; `0` does not compare accuracy. Default `0` | 0 – 1 000 000 |
| `shadow_min_accuracy_delta` | Shadow accuracy minus champion accuracy must be at least this. Default `0` | −1 – 1 |

## 10. Overview, events, experiments

```bash
curl -s $B/overview -H "$H"       # kpis shown; also models[], recent_events[], traffic[] (hourly, last 24 h)
```

```json
{"models": 2, "predictions_24h": 981, "avg_latency_ms_24h": 4.0267, "p95_latency_ms_24h": 16.1489,
 "drift_alerts_7d": 1, "jobs_running": 0, "live_accuracy_7d": 0.9205, "labeled_24h": 312}
```

`predictions_24h` and the latency KPIs cover the rolling window `[now - 24 h, now]`, the same
window as `traffic[]`, so the traffic buckets add up to `predictions_24h` (see the traffic notes in
§5 for bucket alignment and `null` latencies). On Postgres the p95 is computed in the database
(`percentile_cont(0.95)`); SQLite computes it in Python.

**Live** — `GET /live?model=` (viewer) is one snapshot of what happens now; the console asks for it every
two seconds. Without `model` it covers all models. An unknown model gives `404`; an archived one still answers. `403
feature_disabled` means that both the Live page and the system map are off.

| Field | Content |
|---|---|
| `ts` | When the snapshot was taken. Callers share it for about a second |
| `traffic` | `per_second` (mean of the last 60 s); `count`, `p50_latency_ms`, `p95_latency_ms` (last 5 min); `series` of 5-second buckets |
| `labels` | `count`, `correct`, `share` of the newest 1,000 answers checked in 24 h |
| `predictions`, `events`, `jobs` | The newest 12 and 8, and up to 10 unfinished jobs, running ones first |

It counts stored predictions, not requests, and has no error share, because failed predictions are not
stored. `/metrics` counts failed requests.

**Events** — `GET /events?model=&severity=&type=&limit=&offset=`; `type` may be a prefix ending
in `.` (`drift.`, `model.`). Types: `model.created`, `model.trained`, `model.promoted`,
`model.rejected`, `model.rolled_back`, `model.archived`, `model.restored`, `model.card_updated`, `drift.detected`,
`drift.cleared`, `accuracy.dropped`, `accuracy.recovered`, `retrain.triggered`,
`job.failed`, `dataset.uploaded`, `dataset.deleted`, `reference.changed`, `policy.updated`,
`api_key.created`, `api_key.revoked`, `user.created`, `user.password_changed`,
`alert_channel.created`, `alert_channel.updated`, `alert_channel.deleted`, `feature.changed`,
`ai.settings_changed`, `ai.disconnected`, `data_checks.failed`, `demo.started`, `shadow.started`,
`shadow.stopped`, `shadow.completed`. An alert channel's `event_types` takes the same values and
prefixes; anything else answers `422 invalid_alert_channel`.

```bash
curl -s "$B/events?type=drift.&limit=2" -H "$H"
```

```json
{"items": [{"id": 10, "type": "drift.detected", "severity": "warning", "model_name": "iris-classifier",
            "title": "Data drift detected on Iris classifier",
            "message": "2 of 4 features drifted (50%): petal_length, petal_width",
            "payload": {"report_id": 12, "drift_share": 0.5, "features": ["petal_length", "petal_width"]},
            "actor": "scheduler", "created_at": "2026-12-17T23:30:00Z"}],
 "total": 1}
```

**Experiments and runs** (MLflow, read-only): `GET /experiments` →
`[{id, name, n_runs, last_run_at}]`; `GET /runs?model=&experiment_id=&limit=` → runs linked to the
model version they registered; `GET /runs/{run_id}` adds `metric_history` and the `artifacts` list
(`confusion_matrix.json`, `feature_importance.json`, `schema.json`, `dataset.json`, the model).

## 11. Users, API keys and alert channels

| Method | Path | Role |
|---|---|---|
| POST | `/auth/password` | any role (your own password) |
| GET / POST | `/users` | admin |
| PATCH / DELETE | `/users/{id}` | admin |
| GET / POST | `/api-keys` | editor (own keys; admins see all) |
| DELETE | `/api-keys/{id}` | editor (revoke) |
| GET | `/system/features` | viewer |
| PATCH | `/system/features/{key}` | admin, session only |
| GET / POST | `/alert-channels` | admin |
| PATCH / DELETE | `/alert-channels/{id}` | admin |
| POST | `/alert-channels/{id}/test` | admin |

All of these need a console session (`Authorization: Bearer`); an API key gets
`403 session_required`:

```json
{"error": {"code": "session_required",
  "message": "This action needs a signed-in console session; API keys cannot manage API keys, users, alert channels or passwords",
  "details": {"auth": "api_key"}}}
```

```bash
curl -s -X POST $B/users -H "$H" -H 'Content-Type: application/json' \
  -d '{"email":"dana@example.com","name":"Dana Scientist","password":"<at least 8 characters>","role":"editor"}'
```

```json
{"id": 4, "email": "dana@example.com", "name": "Dana Scientist", "role": "editor", "is_active": true,
 "created_at": "2026-12-20T16:33:19.371130Z", "last_login_at": null}
```

Guards: you cannot delete or deactivate yourself (`409 cannot_delete_self`), and the last active
admin cannot be demoted, deactivated or deleted (`409 last_admin`). Passwords need at least 8
characters.

```bash
curl -s -X POST $B/api-keys -H "$H" -H 'Content-Type: application/json' \
  -d '{"name":"ci-pipeline","access":"predict","expires_in_days":90}'
```

```json
{"id": 1, "name": "ci-pipeline", "prefix": "dw_AbCdE", "created_at": "2026-12-20T16:31:32.465263Z",
 "last_used_at": null, "revoked_at": null, "access": "predict", "expires_at": "2027-03-20T16:31:32.465263Z",
 "user_email": "admin@driftwise.dev",
 "key": "dw_AbCdE<27 more characters>"}
```

The plaintext `key` (`dw_` + 32 URL-safe characters) is shown **once**; only its SHA-256 digest is
stored, together with the 8-character `prefix` for recognition. `last_used_at` is updated on every
use, and `DELETE /api-keys/{id}` revokes the key immediately. `access` is `read`, `predict` or `full`
(the default); `expires_in_days` is 1 to 3650, and without it the key never expires.

---

### Alert channels

A channel posts events from the [activity log](#10-overview-events-experiments) to a URL.

```bash
curl -s -X POST $B/alert-channels -H "$H" -H 'Content-Type: application/json' -d '{
  "name": "incidents", "kind": "webhook", "url": "https://example.com/hooks/driftwise",
  "secret": "<a long random string>", "min_severity": "warning", "event_types": ["drift.", "job.failed"]}'
```

```json
{"id": 1, "name": "incidents", "kind": "webhook", "url_hint": "https://example.com/…wise", "has_secret": true,
 "min_severity": "warning", "event_types": ["drift.", "job.failed"], "enabled": true,
 "created_by": "admin@driftwise.dev", "created_at": "2026-12-25T17:00:00Z", "updated_at": "2026-12-25T17:00:00Z",
 "last_success_at": null, "last_error": null, "last_error_at": null}
```

`url` and `secret` are write-only: responses carry `url_hint` and `has_secret` instead.
`event_types` takes full types or groups ending in a dot; empty means every type. `min_severity`
is `info` (everything), `warning` or `error`. In a `PATCH`, fields left out keep their value and
`"secret": ""` removes the secret. An address that alerts may not be sent to, or an unknown event
type, gives `422 invalid_alert_channel` with the reason per field.

`POST /alert-channels/{id}/test` sends a sample now, also when the channel is off, and answers
`{"ok": true, "error": null}` or, for example, `{"ok": false, "error": "HTTP 404"}`.

A `webhook` channel receives this body (a `slack` channel gets `{"text": "…"}`):

```json
{"delivery_id": "42", "source": "Driftwise",
 "event": {"id": 317, "type": "drift.detected", "severity": "warning", "title": "…", "message": "…",
           "model_name": "iris-classifier", "payload": {}, "actor": "system", "created_at": "…"},
 "url": "https://mlops.example.com/models/iris-classifier"}
```

| Header | Content |
|---|---|
| `X-Driftwise-Event` | The event type |
| `X-Driftwise-Delivery` | Id of the delivery, the same on every retry: use it to ignore duplicates |
| `X-Driftwise-Timestamp` | Unix time of the attempt (with a secret only) |
| `X-Driftwise-Signature` | `sha256=` + hex HMAC-SHA256 of `<timestamp>.<raw body>` (with a secret only) |

Verify the signature over the raw bytes, and refuse old timestamps so that a recorded request
cannot be replayed:

```python
import hashlib, hmac, time

def is_from_driftwise(headers, raw_body: bytes, secret: str) -> bool:
    timestamp = headers["X-Driftwise-Timestamp"]
    signed = timestamp.encode() + b"." + raw_body
    expected = "sha256=" + hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    fresh = abs(time.time() - int(timestamp)) < 300
    return fresh and hmac.compare_digest(expected, headers["X-Driftwise-Signature"])
```

Answer with any `2xx` within 10 seconds. `408`, `429`, `5xx` and connection problems are retried
after 30 s, 2 min, 10 min and 1 h; every other answer is final. Redirects are not followed.

### MCP server

`driftwise-mcp` (in the [Python client](../clients/python/README.md#mcp-server)) offers part of this API
to AI tools over the Model Context Protocol. It calls the `GET` routes above with the user's API key, so
roles, access levels and errors are the same. Before each call it reads `GET /system/features` and refuses
while `mcp` is off. Set-up: [user guide](user-guide.md#asking-an-ai-tool).

### Python example

The [Python client](../clients/python/README.md) in this repository does the same with less code. Without
it, any HTTP library works:

```python
import os

import httpx

api = httpx.Client(base_url="http://localhost:8000/api/v1",
                   headers={"X-API-Key": os.environ["DRIFTWISE_API_KEY"]})
response = api.post("/models/iris-classifier/predict", json={"instances": [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}]})
prediction = response.json()["predictions"][0]
# … later, when the true label is known:
api.post(f"/predictions/{prediction['id']}/feedback", json={"label": "setosa"})
```

---

## 12. AI connection, insights and assistant

Off by default: insights need the `ai_insights` switch, the assistant `ai_assistant` (otherwise
`403 feature_disabled`). The connection itself is managed by admins in a console session.
Background and what is sent: [user guide](user-guide.md#ai-in-the-console),
[`SECURITY.md`](../SECURITY.md#ai-providers-insights-and-assistant).

| Method & path | Role | Notes |
|---|---|---|
| `GET /ai/status` | viewer | `{configured, provider, provider_label, model, limit_reached, allow_raw_rows}`; no address, key or numbers |
| `GET /ai/settings` | admin, session | The connection plus the list of `providers`. Never a key: `has_key`, `key_hint` (`…a1b2`), `has_service_account`, `service_account_email`, `secrets_readable` |
| `PUT /ai/settings` | admin, session | Fields left out keep their value; `""` for `api_key` or `service_account_json` removes it; another `provider` drops the old credentials. `422 ai_key_required` / `invalid_ai_settings` with `details.field` |
| `DELETE /ai/settings` | admin, session | Disconnect: deletes the stored secrets and cached AI notes |
| `POST /ai/settings/test` | admin, session | One tiny request with the stored settings, or with the fields in the body (not saved). Refusals are `200 {"ok": false, "code": "ai_auth_failed", …}` |
| `GET /ai/usage` | admin, session | Tokens this month, per part (`insights`, `assistant`, `test`), the limit and six months of history |
| `GET /insights/overview`, `GET /insights/models/{name}`, `GET /insights/drift-reports/{id}` | viewer | `{source: "rule" \| "ai", label, notes: [{text, tone}], cached, model, fallback_reason}` |
| `GET /assistant/conversations` | viewer, session | Your chats, newest first |
| `POST /assistant/conversations` | viewer, session | `{title?}` → `201` |
| `GET` / `PATCH` / `DELETE /assistant/conversations/{id}` | viewer, session | A chat with its messages; rename with `{title}`; delete. Someone else's chat is `404` |
| `POST /assistant/conversations/{id}/messages` | viewer, session | `{content, page?}` → Server-Sent Events (below) |

```bash
curl -X PUT http://localhost:8000/api/v1/ai/settings -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"provider": "openai_compatible", "base_url": "http://ollama:11434/v1", "model": "llama3.1"}'
```

**Streaming answers.** `POST …/messages` stores the question and answers with
`Content-Type: text/event-stream` (and `X-Accel-Buffering: no`, `Cache-Control: no-store,
no-transform`, so nginx and other proxies pass each event on at once). Errors before the stream
starts are normal JSON errors (`409 ai_not_configured`, `429 ai_limit_reached`, `404`). Events:

```text
event: start
data: {"conversation_id": 7, "message_id": 31}

event: tool
data: {"name": "get_drift_report", "label": "Reading a drift report"}

event: delta
data: {"text": "Three of eight inputs drifted"}

event: done
data: {"message": {"id": 32, "role": "assistant", "content": "…", "sources": [{"label": "Drift report #12", "href": "/monitoring/reports/12"}], "tools": ["get_drift_report"], "error": null, …}}
```

An `error` event (`{code, message}`, for example `ai_rate_limited` or `ai_limit_reached`) comes
before `done` when the answer stopped early; the partial answer is stored with that `error`. A
browser's `EventSource` cannot send a POST with a token, so read the body of `fetch` instead.

The assistant's tools are the read-only scope of the MCP server, run inside the API with the
asker's role and the current switches: `workspace_overview`, `monitoring_summary`, `list_events`,
`list_models`, `get_model`, `list_versions`, `compare_versions`, `live_accuracy`,
`list_drift_reports`, `get_drift_report`, `list_jobs`, `get_job`, `live_now` (with `live` or
`system_map` on), `list_experiments` and `list_runs` (with `experiments` on) and `list_predictions`
(only with `allow_raw_rows`).
