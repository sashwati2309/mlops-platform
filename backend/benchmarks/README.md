# Benchmarks

Reproducible performance checks for the API (roadmap P6-02). They are plain scripts, not part of
the test suite. Results and analysis live in [`docs/performance.md`](../../docs/performance.md).

Run them from `backend/` with the backend installed (`pip install -e ".[dev,postgres]"`). Every
script reads the usual `DRIFTWISE_*` settings, so point them at a throw-away database:

```bash
export DRIFTWISE_DATABASE_URL=sqlite:///./bench/app.db          # or postgresql+psycopg://…
export DRIFTWISE_MLFLOW_TRACKING_URI=sqlite:///./bench/mlflow.db
export DRIFTWISE_MLFLOW_ARTIFACT_ROOT=./bench/mlartifacts DRIFTWISE_DATA_DIR=./bench/data
export DRIFTWISE_LOG_LEVEL=WARNING MLFLOW_DISABLE_AGENT_HINT=1

python -m benchmarks.generate --predictions 50000     # demo seed + synthetic rows (~30 s)
python -m benchmarks.bench_api --repeat 15            # list/aggregate endpoints, in-process
python -m benchmarks.bench_predict --requests 200     # single-row predict, in-process

driftwise api --port 8000 &                           # or against a real server:
python -m benchmarks.bench_predict --requests 200 --url http://127.0.0.1:8000
```

PowerShell: set the variables with `$env:DRIFTWISE_DATABASE_URL = "sqlite:///./bench/app.db"`
etc.; the `python -m …` commands are identical.

| Script | Measures |
|---|---|
| `generate.py` | Seeds the demo when the DB is empty, then bulk-inserts predictions (40 % labelled, spread over 14 days), events and drift reports up to the requested counts. |
| `bench_api.py` | Median and p95 wall time of 15 read endpoints (overview, traffic, predictions pages, performance, events, monitoring, drift timeline, jobs) after two warm-up calls. `--json` saves the results. |
| `bench_predict.py` | Client-observed p50/p95/mean of single-row predictions for the random-forest and logistic-regression demo models, plus the inference time the API reports. |
