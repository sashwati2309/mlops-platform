# Research: what a standout MLOps product needs

> Written 2026-12-20 as input to [`ROADMAP.md`](ROADMAP.md) and [`design/SPEC.md`](design/SPEC.md).

## 1. Audit of the starting point

The original project is a working Iris pipeline built from separate scripts and containers:

| Area | What existed | Gap found |
|---|---|---|
| Training (`src/training/train.py`) | RandomForest on `load_iris`, logs to MLflow, registers `IrisClassifier` | Always trains on the built-in dataset and **overwrites `data/reference/reference.csv`**, so "retraining on drift" never learns from production data |
| Promotion (`src/promotion/evaluate_promote.py`) | Promotes latest version if accuracy beats Production by `PROMOTION_MIN_DELTA`; idempotent; dry run | Uses MLflow **stages**, which MLflow replaced with **aliases**; nothing runs it after a retrain |
| Inference (`src/inference/main.py`) | FastAPI `/predict`, appends rows to `data/production.csv` | Loads the model at import (service crashes if no Production model); never reloads after promotion; **opens an MLflow run per prediction**; writes CSV without locking |
| Drift (`src/monitoring/detect_drift.py`) | Evidently `DataDriftPreset`, HTML report + `drift_summary.json` | Whole-file comparison (no window), no history, uses deprecated `datetime.utcnow` |
| Automation (`src/automation/retrain_if_drift.py`) | Shells out to `docker compose run trainer` | Host must have Docker CLI; no promotion afterwards; no audit trail |
| Dashboard (`src/dashboard/app.py`) | Streamlit page embedding Evidently HTML | Single view, no registry/experiments/serving/actions |
| API (`src/api/*`) | Health endpoint; `deps.py`/`schema.py` empty | No control plane |
| Infra (`docker-compose.yml`) | MLflow + MinIO + jobs | MinIO volume hard-coded to `D:/project/mlops-platform`; credentials inline; bucket created by hand (see legacy `misc` notes); typo `MLFOW_REGISTRY_URI` in `Dockerfile.inference`; no healthchecks |
| Quality | — | No tests, no CI, no lint config, README covers training/promotion only |

## 2. Market scan

| Product | Category | What users value | Take-away for Driftwise |
|---|---|---|---|
| **MLflow** (OSS) | Tracking + registry | De-facto standard; registry with **aliases** (`models:/name@champion`) as mutable pointers to versions | Keep MLflow as the system of record; build a friendlier product layer on top; use aliases |
| **Weights & Biases** | Experiment tracking | Beautiful, fast run comparison and charts | Invest in run/version comparison UX |
| **ClearML / ZenML** | Orchestration | Pipelines, queues, agents, reproducibility | DB-backed job queue + worker; every action is a job with logs |
| **Arize / Fiddler / WhyLabs** | Observability | Drift (PSI, KL, JS, KS), performance vs ground truth, data quality; baselines from training or moving windows; prediction drift as proxy when labels are delayed | Native per-feature KS + PSI + JS with history, prediction drift, live accuracy from feedback |
| **Evidently** | Drift reports (OSS) | Rich HTML reports | Optional export, not a hard dependency |
| **Seldon / BentoML / KServe** | Serving | Hot model swaps, canary, latency metrics | Alias hot-reload, latency histograms, Prometheus metrics |
| **Vertex AI / SageMaker** | Managed suites | One console for the whole lifecycle | A single, cohesive console is the product |

Gap in the market for a portfolio piece: most OSS projects cover one stage. Very few close the loop
(**drift → retrain on fresh labeled data → gated promotion → hot reload**) in a single, self-hostable
product with a polished UI. That loop is Driftwise's core story.

## 3. Presentation patterns of polished open-source products

* README hero: logo, one-line value proposition, badges (CI, coverage, license, Python, TypeScript),
  animated demo GIF, "Quickstart in 60 seconds", feature grid, architecture diagram, screenshots in light and dark.
* Docs split by intent: get started, guides, reference, concepts (Diátaxis).
* Live demo or a mock mode that runs without a backend.
* Clean history: Conventional Commits, small PRs with descriptions, CHANGELOG, ADRs.
* Visible quality signals: tests + coverage in CI, typed code, lint, security policy.

## 4. Design direction for the console

Neutral zinc surfaces, one violet/indigo accent, generous spacing, Inter + JetBrains Mono, dense but
calm data tables, skeleton loaders, meaningful empty states, ⌘K palette, dark/light parity,
motion only where it explains change. References: Linear, Vercel, Grafana, W&B.

## Sources
* MLflow Model Registry docs — aliases: https://mlflow.org/docs/latest/ml/model-registry
* MLflow issue on stage deprecation: https://github.com/mlflow/mlflow/issues/10336
* Migrating stages to aliases (2026): https://oneuptime.com/blog/post/2026-11-25-mlflow-migrate-registry-stages-aliases-model-uris/view
* Arize — choosing monitor metrics (PSI, KL, JS, KS; drift/performance/data quality): https://arize.com/docs/ax/machine-learning/machine-learning/how-to-ml/monitors/choosing-your-metrics
* Fiddler — ML observability concepts: https://docs.fiddler.ai/glossary/product-concepts/ml-observability
* MLOps tools overviews: https://www.datacamp.com/blog/top-mlops-tools · https://lakefs.io/mlops/mlops-tools/ · https://www.truefoundry.com/blog/mlops-tools
* Survey of MLOps platforms (2025): https://link.springer.com/article/10.1007/s10462-025-11164-3
