# Performance

Measured for roadmap **P6-02** on 2026-12-20. The scripts are in
[`backend/benchmarks/`](../backend/benchmarks/README.md), so every number here can be reproduced.

## Setup

* Data: the demo seed (2 models, ~10 k predictions) grown to **50,000 predictions** (40 %
  labelled, last 14 days), 5,000 events and 1,000 drift reports with
  `python -m benchmarks.generate --predictions 50000`.
* Databases: SQLite (WAL, the dev default) and **Postgres 16** (`postgres:16-alpine`), MLflow on a
  local SQLite store.
* Machine: shared 4-CPU Linux container **under heavy load from other jobs (load average ≈ 11)**.
  Absolute numbers are therefore pessimistic and noisy: endpoints whose code did not change moved
  by up to ±40 % between rounds. Before/after runs were interleaved three times and the best
  median of the three is reported.

## Read endpoints (in-process, median ms)

`python -m benchmarks.bench_api --repeat 15` — before = code at the start of P6-02, after = with
the changes below, same database.

| Endpoint | SQLite before | SQLite after | Postgres before | Postgres after |
|---|---:|---:|---:|---:|
| overview | 108.5 | 105.3 | 130.7 | 128.8 |
| models list | 55.0 | 51.3 | 78.7 | 71.5 |
| traffic 24h | 19.4 | 13.4 | 23.6 | 18.1 |
| traffic 7d | 104.1 | 65.7 | 130.7 | 74.0 |
| predictions page 1 | 6.3 | 5.1 | 12.2 | 12.1 |
| predictions labelled | 13.2 | 11.4 | 20.7 | 20.2 |
| predictions offset 20k | 32.1 | 45.4 | 23.5 | 35.2 |
| performance 14d | 100.7 | 55.4 | 74.4 | 44.8 |
| events page 1 | 3.3 | 4.1 | 5.4 | 7.2 |
| events by model | 3.5 | 3.5 | 5.9 | 6.7 |
| events drift.* | 3.7 | 3.7 | 7.2 | 6.6 |
| monitoring summary | 3.2 | 3.1 | 6.5 | 14.0 |
| drift timeline 30d | 49.8 | 55.6 | 74.5 | 92.3 |
| drift reports | 7.1 | 7.7 | 18.9 | 22.1 |
| jobs page 1 | 4.4 | 4.0 | 6.9 | 6.9 |

What changed:

* **Traffic and daily accuracy are bucketed in SQL.** A portable `epoch_seconds()` expression
  (`strftime('%s', …)` on SQLite, `EXTRACT(EPOCH …)` on Postgres) replaces per-row Python
  `datetime` arithmetic. Daily accuracy is now a `GROUP BY` in the database (≤ 365 rows come back);
  traffic still needs latency percentiles, so it fetches plain `(second, latency, class)` tuples
  and aggregates them with numpy. **Traffic 7 d: −37 % (SQLite) / −43 % (Postgres); performance
  14 d: −45 % / −40 %.** Results are identical on both engines
  (`tests/integration/test_aggregations.py`, incl. rows exactly on bucket boundaries).
* **Indexes** (migration `0003`): `predictions.label_at` (the "labelled in the last 24 h" KPI was
  a sequential scan: 13 ms → 0.24 ms index-only scan on Postgres at 50 k rows, and it grows with
  the table) and `events (model_name, created_at)` for the per-model activity feed (index scan
  backward, 0.1 ms; replaces the single-column `model_name` index).
* The drift timeline selects plain columns instead of ORM objects. Its cost is dominated by
  decoding each report's JSON result (see *Known limits*).
* No N+1 query patterns were found in the database layer: model summaries, the overview and the
  monitoring summary use batched aggregates (one query per KPI, one for the latest report per
  model). The remaining per-model cost of `/models` and `/overview` is MLflow (see below).

## Single-row predictions

`python -m benchmarks.bench_predict --requests 200` (after 10 warm-up calls).

| Model (champion) | Path | p50 before | p50 after | p95 before | p95 after |
|---|---|---:|---:|---:|---:|
| Breast cancer — logistic regression (30 features) | in-process (TestClient) | 24.9 | **6.8** | 31.9 | **10.0** |
| Iris — random forest (200 trees) | in-process (TestClient) | 21.5 | **15.2** | 26.9 | **21.3** |
| Breast cancer — logistic regression | uvicorn + httpx | 23.9 | **6.4–10.8** | 36.5 | **11.4–19.5** |
| Iris — random forest | uvicorn + httpx | 21.6 | **16.4–19.7** | 34.0 | **24.4–30.0** |

(ms; "after" over HTTP is the range of two runs bracketing the "before" run.) Inference itself
(`latency_ms` returned by the API) is ≈ 1.1 ms for the logistic regression and ≈ 9–10 ms for the
200-tree forest.

What changed: `DatasetSchema.validate_frame` (per-column coercion, written for whole CSV files)
dominated single-row requests — ~29 ms of a 36 ms profiled request on the 30-feature model. The
predict path now builds the feature matrix directly when every value is already a finite JSON
number (the normal case) and falls back to full validation for anything unusual (missing keys,
numeric strings, bools, null/NaN/∞), so error messages are unchanged
(`tests/unit/api/test_serving_frames.py`). The rest of a request is auth (one user lookup), the
model lookup, one INSERT + commit and JSON (de)serialisation.

## MLflow outages and serving

* A cached champion is re-checked every `MODEL_CACHE_TTL_SECONDS` on a **daemon thread**. The
  request that triggers the re-check waits at most `MODEL_REFRESH_WAIT_SECONDS` (default 1 s) and
  then serves the cached model; requests arriving while a re-check is in flight do not wait at
  all and do not start more lookups. A hanging MLflow therefore costs one request at most one
  second, instead of MLflow's HTTP timeout × retries (`test_hanging_registry_does_not_block_serving`).
* Errors from MLflow keep serving the cached model (existing behaviour,
  `test_serving_survives_registry_outage`). Only a cold start (nothing cached yet) answers
  `503 registry_unavailable`.
* Unless set by the operator, Driftwise sets `MLFLOW_HTTP_REQUEST_TIMEOUT=30` and
  `MLFLOW_HTTP_REQUEST_MAX_RETRIES=2` (MLflow's defaults are 120 s and 7 retries with backoff,
  which can stall a worker for many minutes).

## Large uploads and the event loop

`POST /api/v1/datasets` reads the multipart body asynchronously, then parses, profiles and stores
the CSV in the threadpool (`run_in_threadpool`). Before this change the parsing ran inside the
`async def` handler and blocked uvicorn's event loop, so every other request — health probes,
predictions — waited for it. Measured on 2026-12-25 with a 48 MB, 950,000-row CSV (just under the
50 MB `MAX_UPLOAD_MB` default), one uvicorn worker on SQLite, `/healthz` polled every 50 ms during
the upload (three runs each):

| | upload | `/healthz` p50 | `/healthz` p95 | `/healthz` worst |
|---|---:|---:|---:|---:|
| Before (parse on the event loop) | 4.2 s | 2.3 ms | 7–51 ms | **3,930–3,970 ms** |
| After (parse in the threadpool) | 4.7 s | 14 ms | 37 ms | **48–65 ms** |

The probe now answers throughout; the remaining tens of milliseconds are GIL contention with
pandas. `tests/integration/test_api_concurrency.py` guards this with a real uvicorn server (a probe
must answer in < 750 ms while an upload is being processed) and fails if a new `async def` route
appears without review — sync `def` routes run in the threadpool automatically.

## Live snapshot

`GET /live` is polled every two seconds, so its queries are limited by a short time window or a row count.
Measured on 2026-12-27 in a shared 4-CPU container: median time to build one snapshot without the
cache, for all models / one model.

| Prediction log | SQLite | Postgres 16 |
|---|---:|---:|
| 20,000 rows | 2.3 / 2.0 ms | 3.7 / 3.1 ms |
| 200,000 rows over 14 days | 5.5 / 7.1 ms | 7.1 / 8.9 ms |
| the same, plus 100,000 rows in the last 5 minutes | 221 / 76 ms | 131 / 73 ms |

Each API process keeps a snapshot for at least 1 s and at least ten times as long as it took to compute.

## Known limits and next steps

* **Random-forest inference** (~9–10 ms for 200 trees) is scikit-learn's per-tree dispatch; a
  smaller forest or a compiled runtime (ONNX/treelite) would be the next step.
* **`/models` and `/overview`** spend most of their time in MLflow (registered model + version
  search + one `get_run` per version, per model). A short-lived cache of version listings,
  invalidated on promote/train, would remove most of it; not done because a cache shared across
  processes needs care to stay consistent with the worker.
* **Drift timeline** decodes every report's full JSON (histograms included) to extract per-feature
  PSI; with hourly checks over 30 days (~720 reports) a small `feature_psi` summary column would
  make it cheap.
* Deep `offset` pagination of predictions is linear in the offset (keyset pagination would fix
  it); the console only pages near the start.
