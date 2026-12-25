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

### R-05, R-06, R-17 (features), R-18, R-20, R-21 — Input validation  (2026-12-25)
**What:**
- **R-05 references must be able to train.** `services.datasets.check_reference` runs on model
  creation from an upload and on `POST /models/{name}/reference`: at least `MIN_REFERENCE_ROWS`
  (20) complete rows, ≥ 2 classes with ≥ `MIN_ROWS_PER_CLASS` (2) rows each, no all-empty
  feature, no infinite or beyond-float32 values. One `422 invalid_reference` lists every problem
  (`problems`: `too_few_rows`, `single_class`, `rare_classes`, `empty_features`,
  `non_finite_values`, `out_of_range_values`) with the counts behind them. A constant target is
  caught before schema inference, so it is `invalid_reference` too (not `schema_mismatch`).
- **R-06 float32 range.** `core.schema.MAX_FEATURE_MAGNITUDE` (float32 max): predict with `1e39`
  is a 422, not a 500. Uploads with `±1e308` profile fine (the histogram is empty instead of
  `np.histogram` raising; overflowing stats become `null`). `create_from_upload` profiles before
  writing and deletes the file if the row/event/commit fails; `create_model` removes its
  reference snapshot if its transaction fails — no orphan files on any failure path.
- **R-17/R-18 one `schema_error` shape.** Predict validation classifies every value
  (`classify_feature_value`) and reports all problems at once through `schema_error()`:
  `details` always has `missing`, `non_numeric` (text, booleans, lists, objects), `null` (`null`,
  empty string), `non_finite` (`NaN`, `Infinity`, `1e999`, also as strings), `out_of_range`,
  `fields`, `expected`; the message lists the same groups. Booleans are no longer coerced to 1.
  The fast path (all finite numbers within range) is unchanged in speed.
- **R-20 `ignored_columns`** on `ModelDetail` (`POST /models`, `GET /models/{name}`): columns of the
  source upload the model does not use (text/boolean). Computed from the source dataset's stored
  columns, so it is empty for built-ins or when that upload was deleted.
- **R-21 duplicate headers** are detected with the `csv` module before pandas renames them
  (`422 duplicate_columns`, `details.columns`), including names that only differ by spaces.
**Why:** review R-05, R-06, R-17, R-18, R-20, R-21.
**Tests:** written first, seen failing: `test_references_that_cannot_train_are_rejected` (1 row,
constant target, all-NaN column, single-row class, `1e39`, small reference via
`POST /reference`), `test_model_lists_the_columns_it_ignores`,
`test_duplicate_headers_are_rejected_before_parsing`,
`test_extreme_values_upload_without_a_500_or_orphans`, `test_failed_upload_leaves_no_file`,
`test_every_bad_value_gets_the_same_detail_shape` (17 values), `test_problems_are_grouped_across_rows`,
`test_largest_float32_values_are_accepted`, predict with `1e39`/`"NaN"`/`true` over HTTP. The spy
test for wide frames now checks the width of the frame handed to the model.
Full run: ruff/format/mypy clean; `pytest --cov` → 597 passed, 2 skipped, 97 %.
**Docs:** `docs/api.md` (error table, `schema_error` shape, `invalid_reference`, `ignored_columns`,
duplicate headers, label matching), `backend/README.md` (untrusted input), OpenAPI regenerated.
**Spec deviations:** `ModelDetail.ignored_columns` (W4 contract item 5); prediction
`schema_error.details` no longer carries the unused `invalid_labels` key (it now has the fixed keys
above).

### R-07, R-11 — Password changes and session-only routes  (2026-12-25)
**What:**
- `POST /api/v1/auth/password {current_password, new_password}` (any role, W4 contract item 1):
  checks the current password (`400 invalid_password`, counted by the login limiter under a
  separate `password|…` key → `429 rate_limited`), refuses an unchanged password
  (`422 password_unchanged`) or a short one (`422 validation_error`), sets `password_changed_at`
  (every older token → `401 token_revoked`) and returns a fresh `TokenResponse`.
- Admin `PATCH /users/{id} {password}` keeps working, now through the same `_set_password`
  helper; `driftwise reset-password EMAIL [--password]` (prompts, with confirmation) for operators.
  All three emit the new event `user.password_changed` (`payload {user_id, reason}`).
- `require_session()` in `api/deps.py` → `ViewerSession` / `EditorSession` / `AdminSession`.
  `/api-keys` (all methods), `/users` (all methods) and `/auth/password` answer
  `403 session_required` (`details.auth = "api_key"`) to any API key, checked before the role.
**Why:** review R-07 (no way to change a password, setup guide promised one) and R-11 (an API key
could mint its own successor and manage users).
**Tests:** written first, seen failing: `test_change_own_password` (old token revoked, fresh token
works, new password logs in, event recorded), `test_change_password_errors` (4 cases),
`test_change_password_needs_a_session`, `test_wrong_current_password_is_throttled`,
`test_admin_reset_revokes_and_is_recorded`, `test_api_keys_cannot_use_session_only_routes`
(admin, editor and viewer keys × 8 routes), CLI `reset-password` (prompt, `--password`,
case-insensitive e-mail, short password and unknown user fail). The RBAC matrices list the new
route; `test_api_key_follows_its_owner` now probes with an editor action (`POST /jobs`) instead of
`POST /api-keys`.
Full run: ruff/format/mypy clean; `pytest --cov` → 610 passed, 2 skipped, 97 %.
**Docs:** `docs/api.md` (§1 session-only rule and password change, §2 error codes, §11 table),
`backend/README.md` (CLI table, security notes), OpenAPI regenerated.
**Spec deviations:** event type `user.password_changed` (not in the contract list; added because
R-07 asks for events; SPEC §7.10 lists it).

### R-09, R-34 — Guardrail metrics in the promotion gate; one source of metric direction  (2026-12-25)
**What:**
- `core.promotion`: `Guardrail(metric, tolerance, higher_is_better)` (`Guardrail.for_metric`),
  `GuardrailResult(metric, candidate, champion, tolerance, passed)`,
  `PromotionPolicy.guardrails`, `PromotionDecision.guardrails` and the reason code
  `guardrail_failed`. `decide()` evaluates every guardrail whenever a champion exists; a candidate
  that beats the champion on the primary metric but regresses a guardrail by more than its
  tolerance (absolute, in the metric's units) is rejected. Missing metrics on either side are
  reported with `null` values and pass. `PromotionDecision` also accepts its JSON form.
- Policy fields `guardrail_metrics` (JSON list, default `["log_loss", "roc_auc_ovr"]`) and
  `guardrail_tolerance` (default `0.05`, range 0–1); migration **0004** adds them with server
  defaults, so existing policies get the guardrails on upgrade. `PUT /policy` validates names
  and repeats (`[]` switches guardrails off); `services.policies.promotion_policy()` builds the
  core gate from a stored policy (used by training).
- R-34: `core/metrics.py` (`METRIC_DIRECTIONS`, `METRICS`, `higher_is_better`, no heavy
  imports) is the single source; `core.evaluation` re-exports it, `services.policies` no longer
  keeps its own `LOWER_IS_BETTER`.
- `policy.updated` titles use the model's display name (part of R-35).
**Why:** review R-09 (a forced retrain was promoted on +0.0375 accuracy while log loss went from
0.127 to 2.399) and R-34.
**Tests:** written first: `test_reported_case_is_rejected_by_the_guardrails` (exact reported
numbers → `guardrail_failed`, both guardrails failed, promoted without guardrails),
`test_small_regressions_within_tolerance_pass`, `test_guardrails_are_reported_even_when_the_primary_metric_decides`,
`test_guardrail_on_a_lower_is_better_primary_metric`, `test_guardrail_validation`,
`test_all_reason_codes_covered` (now incl. `guardrail_failed`), and the API test
`test_guardrail_policy_and_decisions` (defaults, 4 invalid updates, zero-tolerance guardrail in a
real training job's decision, `[]` disables, display-name event title). The Alembic
autogenerate parity test covers migration 0004; the seed story is unchanged.
**Docs:** `docs/api.md` §7 (gate reason codes, `decision.guardrails`), §9 (policy fields),
OpenAPI regenerated.
Full run: ruff/format/mypy clean (79 files); `pytest --cov` → 618 passed, 2 skipped, 97 %.

### R-12, R-19 — Hyperparameters validated at enqueue, path-free job logs, enum filters  (2026-12-25)
**What:**
- `core.training.validate_hyperparams(algorithm, overrides)`: resolves overrides (unknown names
  raise) and runs scikit-learn's own `_validate_params()` on the estimator, without fitting.
  `POST /jobs` calls it for `train` and `retrain_pipeline` → `422 invalid_params`
  (`details: {algorithm, errors: [{loc, msg}]}`), nothing queued.
- Job logs: `JobLogHandler` formats a copy of each record without `exc_info`/`stack_info`, and
  `sanitize()` replaces absolute Python install paths (site-packages, stdlib, prefixes) with
  `<python>`. `log_exception` writes one `Error: Type: message` line to the job log and the full
  traceback to the server log through the `driftwise_worker.errors` logger (outside the
  `driftwise` tree that job logs capture). `job.error` is sanitised too.
- `GET /jobs?status=&type=`: every comma-separated value must be a known status/type →
  `422 invalid_filter` (`details: {field, invalid, allowed}`); `events?severity=` already
  answered 422 (regex), now covered by a test.
**Why:** review R-12 (`n_estimators: -5` → 201 then a failed job whose logs showed a traceback with
absolute site-packages paths; unknown keys) and R-19 (typos looked like "no jobs").
**Tests:** written first, seen failing: `test_hyperparameters_are_validated_at_enqueue` (5 bad
cases incl. retrain and unknown names, none queued; a valid LR `C` still works),
`test_enum_filters_reject_unknown_values`, `test_failed_job_records_error_and_event` (no
`Traceback` in the job log, traceback in the server log record), `test_job_logs_hide_install_paths`.
Full run: ruff/format/mypy clean; `pytest --cov` → 621 passed, 2 skipped, 97 %.
**Docs:** `docs/api.md` §2/§7, OpenAPI regenerated (filter descriptions, 422 on `GET /jobs`).

### R-13, R-14, R-38 — Traffic buckets that add up, null latency, percentile in Postgres  (2026-12-25)
**What:**
- `services.predictions.rolling_window(now, hours)` is the one definition of "last N hours":
  `[now - hours, now]`, both ends inclusive. `predictions_24h` (overview KPI and per-model
  summary) and the traffic series use it, so `sum(traffic.count) == predictions_24h` on the
  overview and on `/models/{name}/traffic` (W4 contract item 3). The series' first bucket is the
  one containing `now - hours` (partial: only rows from that instant), the last is the current
  bucket — a 24 h hourly series usually has 25 points. Rows stamped in the future (clock skew)
  count nowhere.
- Empty buckets: `avg_latency_ms` / `p95_latency_ms` are `null` (schemas `float | None`).
- `overview.latency_kpis()`: on Postgres one query with `count`, `avg` and
  `percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)` (same linear interpolation as numpy);
  SQLite keeps the Python fallback.
**Why:** review R-13 (latency charts dipped to 0 ms on empty hours), R-14 (KPI 1001 vs chart sum
977), R-38 (all 24 h latencies loaded into Python per overview request).
**Tests:** written first, seen failing: `test_series_sum_to_the_rolling_kpis` (rows just before /
exactly at / inside / at the end of / after the window; fleet and per-model sums equal the KPIs;
25 buckets; null exactly for empty buckets), `test_traffic_buckets` (partial first bucket, null
latency), `test_latency_kpis_empty_window`, and `test_overview` now asserts the sum over HTTP.
The aggregation tests also run against Postgres (see the final verification entry).
Full run: ruff/format/mypy clean; `pytest --cov` → 623 passed, 2 skipped, 97 %.
**Docs:** `docs/api.md` §5 (traffic notes), §10 (KPI window), OpenAPI regenerated (nullable
latencies, descriptions).

### R-23, R-24, contract item 4 — `reference.changed`, `DELETE /datasets/{id}`, `max_upload_mb`  (2026-12-25)
**What:**
- `set_reference` emits **`reference.changed`** (severity `info`, payload
  `{dataset_id, previous_dataset_id}`) instead of `dataset.uploaded`; setting the current
  reference again is a no-op without an event. SPEC §7.10 lists the new event types.
- **`DELETE /api/v1/datasets/{id}`** (admin, W4 contract item 8) → 204: deletes the row and its
  file (only ever inside `DATA_DIR`, after the commit) and emits `dataset.deleted`
  (`payload {dataset_id, kind}`). A model's current reference → `409 dataset_in_use`
  (`details.models`).
- `GET /system/info` adds **`max_upload_mb`** (W4 contract item 4).
**Why:** review R-23 (audits could not tell an upload from a reference switch), R-24 (junk
uploads and their files accumulated forever), contract item 4 (client-side size checks).
**Tests:** written first: `test_delete_dataset` (editor 403, admin 204, file gone, 404 after,
event payload, reference → 409 with the model listed), `test_reference_change_has_its_own_event`
(payload, idempotent), `test_system_info_reports_the_upload_limit`; the RBAC matrices list the
new route.
Full run: ruff/format/mypy clean; `pytest --cov` → 627 passed, 2 skipped, 97 %.
**Docs:** `docs/api.md` §2/§3/§8/§10, `docs/design/SPEC.md` §7.10, OpenAPI regenerated.

### R-16, R-35 — A fresh demo does not retrain at once; one consistent seed timeline  (2026-12-25)
**What:**
- R-16: `_final_scheduled_check` ends each seeded model's history with a real drift check (policy
  window) recorded as a `schedule` job one minute before seeding time, unless that day's
  end-of-day check is already that recent. Seeding early in the day used to leave yesterday's
  check as the latest, so the first scheduler tick after start-up checked at once, found the
  drift and retrained within seconds (a rejected v4, and the 24 h auto-retrain cooldown spent).
  Now the first scheduled check waits one interval; the tutorial's manual "Run drift check" still
  queues the auto-retrain (the seeded drift retrain is days old).
- R-35: one actor (`seed`) for every seeded event and job; `model.trained` 30 s and the gate
  decision (`model.promoted`/`model.rejected`) 40 s after a training job starts, and the
  version's `promoted_at` tag equals the `model.promoted` event (`run_training(decision_time=)`);
  demo users (and a fresh bootstrap admin) plus their `user.created` events move to the story's
  first morning; the labelled sample upload and its `dataset.uploaded` event are stamped two
  minutes before seeding time, after the newest label it contains; `label_at` never lies in the
  future (or before its prediction). `policy.updated` titles use the display name (R-09 commit).
**Why:** review R-16 and R-35.
**Tests:** written first and seen failing against the previous seed:
`test_seeding_early_in_the_day_does_not_trigger_an_immediate_check` (seed at 02:00: latest check
within the last minutes and a real report; tick at +30 min queues nothing, at +61 min one check),
and in `test_seed_demo_is_rich_and_idempotent`: `_assert_timeline_is_consistent` (nothing in the
future, actors == {seed}, users backdated, sample upload just before now, display-name titles,
retrain.triggered < model.trained < model.promoted, promoted_at == event time, labels between
prediction and now), no check queued 5 min after seeding, iris due after 61 min, and a manual
drift check right after seeding reports drift and queues a retrain.
Full run: ruff/format/mypy clean; `pytest --cov` → 628 passed, 2 skipped, 97 %.
**Docs:** `backend/README.md` (demo timeline and scheduler behaviour).

### R-33, R-36 — Pinned, integrity-checked API docs assets; rollback toggling documented  (2026-12-25)
**What:**
- `api/docs.py` serves `/api/docs`, `/docs/oauth2-redirect` and `/api/redoc` itself (FastAPI's
  `docs_url`/`redoc_url` are off): `swagger-ui-dist@5.36.0` (bundle + CSS) and
  `redoc@2.5.4` from jsDelivr, each with a SHA-384 `integrity` attribute,
  `crossorigin="anonymous"` and `referrerpolicy="no-referrer"`. Hashes were computed from the
  npm package files (`npm pack`, `openssl dgst -sha384`); jsDelivr serves npm files unmodified.
  ReDoc no longer loads Google Fonts (no SRI possible), so the docs CSP drops
  `fonts.googleapis.com`/`fonts.gstatic.com`.
- R-36: `docs/api.md` §4 explains that rollback swaps champion and `previous` (v3 → v2 → v3) and
  how to go further back (`{"version": n}`), plus the alias-derived status from R-03.
**Why:** review R-33 (unpinned `swagger-ui-dist@5` without SRI) and R-36.
**Tests:** `test_docs_pages_pin_their_assets_with_integrity` (every external asset of both pages
is the pinned URL with an exact version, its hash and `crossorigin`; the OAuth2 redirect page
works); the existing docs/CSP/public-route tests still pass.
**Caveats:** the hashes could not be cross-checked against jsDelivr itself from this sandbox (the
proxy refuses `cdn.jsdelivr.net`); they match the files of the published npm packages. The docs
pages still need internet access (self-hosting the ~2 MB of assets was judged not worth the repo
weight).
Full run (tree including this commit and the lock files of the next): ruff/format/mypy clean
(80 files); `pytest --cov` → 629 passed, 2 skipped, 97 %.
**Docs:** `docs/api.md` §4, `backend/README.md` (security notes: how to bump a version and hash).

### R-10 — Locked backend dependencies  (2026-12-25)
**What:** `backend/requirements.lock` (runtime + `[postgres]`, 384 lines) and
`backend/requirements-dev.lock` (+ `[dev]`) generated with
`uv pip compile backend/pyproject.toml --extra postgres [--extra dev] --universal --python-version 3.11`
(uv 0.14.0): one file per profile for Python 3.11 and 3.12 on every OS, with environment markers
where versions fork (numpy 2.4.6 / 2.5.5, scikit-learn 1.9.1 / 1.10.0, scipy, contourpy for
< / ≥ 3.12). They are used as **constraints**: `docker/backend.Dockerfile` installs
`--constraint requirements.lock ".[postgres]"` (the lock is copied with `pyproject.toml`, so the
dependency layer is cached until either changes) and the CI backend job installs
`--constraint requirements-dev.lock -e ".[dev,postgres]"` (and keys its uv cache on the lock).
`backend/README.md` documents both files and how to refresh them (`--upgrade-package` for a
single bump). The security job keeps auditing a fresh resolve (unchanged, not owned here).
**Why:** review R-10 — every image build resolved whatever was newest that day.
**Tests / dry run:** the 3.12 pins equal the environment every test in this log ran in (`uv pip
freeze` of the venv vs the lock: no difference). Image build with the proxy CA as BuildKit secret:
`docker build --secret id=extra_ca,src=~/.ccr/ca-bundle.crt -f docker/backend.Dockerfile -t driftwise/backend:w4 .`
→ success; every distribution in the image equals its lock pin (108 locked, only `driftwise` and
`pip` extra); `docker run driftwise/backend:w4 version` → `driftwise 1.0.0 (python 3.12.16)`; a
container answered `/healthz`, `/api/v1/system/info` (with `max_upload_mb`) and served the pinned
docs page (container removed afterwards; the image `driftwise/backend:w4` is kept for the
coordinator).
Full run on this tree: ruff/format/mypy clean; `pytest --cov` → 629 passed, 2 skipped, 97 %.
**Docs:** `backend/README.md` (*Dependency lock files*, quick start uses the dev lock).

### Final verification (before the last commit)  (2026-12-25)
* **Full suite (SQLite)** on the final tree: ruff check / ruff format --check / mypy (80 files)
  clean; `pytest --cov=driftwise` → **629 passed, 2 skipped, 97 %** (5 822 statements, 307 s; baseline
  was 531 passed).
* **Postgres subset** against a throwaway `postgres:16-alpine` container (`w4b-pg`, free host
  port, removed afterwards), `DRIFTWISE_TEST_POSTGRES_URL=postgresql+psycopg://…/driftwise_test`:
  `tests/unit/api/test_db.py` (migration 0001–0004 parity, incl. the previously skipped Postgres
  test), `test_policies_events`, `test_aggregations` (the `percentile_cont` path and the rolling
  window sums), `test_api_models`, `test_api_datasets`, `test_api_auth`, `test_api_rbac`,
  `test_api_jobs`, `test_api_serving`, `test_seed`, `test_api_system` → **153 passed** (76 s).
* **Live no-Docker dry run**: `driftwise dev --demo --port <free>` in a temp dir (seeded two
  models), then an httpx script: password change → 200 with a fresh token, the older token →
  `401 token_revoked`, wrong current password → `invalid_password`, login with the new password →
  200; an admin API key on `GET/POST /api-keys`, `GET /users`, `POST /auth/password` →
  `403 session_required` (and `GET /auth/me` → 200); predict with `1e39` → `422 schema_error`
  (`out_of_range: ["sepal_length"]`), a normal row → 200; overview `predictions_24h` 658 ==
  sum of 25 buckets 658 (empty buckets have null latency), iris 292 == 292, breast cancer
  366 == 366; no job queued or running after start-up (R-16), `status=bogus` → 422,
  `max_upload_mb` 50.0, docs page with 2 integrity attributes, policy guardrails present; no
  500s or tracebacks in `dev.log`. Server stopped.
* **Image**: `driftwise/backend:w4` built from the lock (see R-10).

## Status summary (for the coordinator)
* **Fixed:** R-03, R-04, R-05, R-06, R-07 (backend), R-09, R-10, R-11, R-12, R-13, R-14, R-16,
  R-17, R-18, R-19, R-20, R-21, R-23, R-24, R-33, R-34, R-35, R-36, R-38, and W4 contract items
  1–9.
* **Not done here:** console, docs-guide and screenshot follow-ups belong to `w4-web` / docs
  (e.g. `docs/user-guide.md` step 5 can now keep "Run drift check" as the main path; the setup
  guide's "Settings → Users" password note is true once the console ships the form).
* **Migrations:** `0004_policy_guardrails` (adds two `policies` columns with server defaults).

## Contract notes for the frontend (`w4-web`)
* `POST /api/v1/auth/password {current_password, new_password}` → `TokenResponse`; **replace the
  stored token with the returned one** (older tokens are revoked). Errors: `400 invalid_password`,
  `422 password_unchanged`, `422 validation_error` (< 8 chars), `429 rate_limited`
  (`Retry-After`), `403 session_required`.
* `/api-keys*`, `/users*`, `/auth/password` → `403 session_required` for API keys only; console
  (JWT) users are unaffected.
* Traffic points: `avg_latency_ms` / `p95_latency_ms` are `number | null` (null ⇔ `count == 0`);
  a 24 h series usually has **25** buckets (first one partial) and sums to `predictions_24h`.
* `GET /system/info` → `max_upload_mb: number` (e.g. `50.0`).
* `ModelDetail.ignored_columns: string[]` (POST and GET).
* Events: `reference.changed` (`payload {dataset_id, previous_dataset_id}`), `dataset.deleted`
  (`{dataset_id, kind}`), `user.password_changed` (`{user_id, reason}`), all severity `info`.
* Promotion: reason `guardrail_failed`; `decision.guardrails: [{metric, candidate, champion,
  tolerance, passed}]` (values may be null). `Policy.guardrail_metrics: string[]` and
  `Policy.guardrail_tolerance: number` (0–1); `PUT /policy` accepts both (`[]` disables).
* `DELETE /api/v1/datasets/{id}` (admin) → 204; `409 dataset_in_use` with `details.models`.
* `GET /jobs?status=&type=` unknown values → `422 invalid_filter` (`details {field, invalid,
  allowed}`).
* Predict `422 schema_error` details: `missing`, `non_numeric`, `null`, `non_finite`,
  `out_of_range`, `fields`, `expected` (the unused `invalid_labels` key is gone).
* New 422 codes: `invalid_reference` (`details.problems`, counts), `duplicate_columns`
  (`details.columns`), `invalid_params` for hyperparameters (`details {algorithm, errors}`).
* Feedback `label` is `string | integer` with strict types (`true` → 422). For models whose class
  names are numbers (e.g. `"1"`, `"2"`), an integer label means that class name, never an index.
* `ModelVersion.status` is derived from the `champion` alias (exactly one champion).

## Spec deviations
* All API changes are the coordinator-approved W4 contract, recorded in `docs/design/SPEC.md`
  §11 (and §7.10 for the event types). Beyond the contract list: the event
  `user.password_changed` (R-07 asked for events), the policy fields `guardrail_metrics` /
  `guardrail_tolerance` (contract item 7 left the policy shape open), and the fixed
  `schema_error.details` keys (R-18; drops the unused `invalid_labels` key from predict errors).
* §5.2 `build_training_frame` / §5.7 `generate_traffic(include_target=True)` / §5.3
  `TrainResult.train_df|test_df` now carry class **names** in the target column (was encoded
  indices), so frames can be validated again without ambiguity (R-04). Inputs are unchanged.
