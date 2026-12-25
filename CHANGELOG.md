# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - Unreleased

The first product release: the side project `mlops-platform` becomes **Driftwise**, a
self-healing MLOps platform that trains, ships, monitors and retrains models on autopilot.

### Added

- **Closed-loop ML lifecycle** — train → register → evaluate → gated promotion → serve → log
  predictions → collect ground truth → detect drift → retrain on production data → promote,
  with one-click rollback to the previous champion.
- **ML core library** (`driftwise.core`) — dataset schemas and validation, built-in datasets
  (iris, wine, breast cancer), deterministic training (random forest, gradient boosting,
  logistic regression), full evaluation metrics, a native drift engine (KS, PSI and
  Jensen–Shannon per feature plus prediction drift), a promotion policy engine and a synthetic
  traffic simulator with controllable drift.
- **MLflow 3 registry integration** using model aliases (`champion`, `challenger`, `previous`)
  instead of the deprecated stages.
- **Control-plane REST API** (FastAPI) — models and versions, compare, promote, rollback,
  serving with hot reload of the champion, predictions and feedback, live accuracy, drift
  reports and timelines, datasets with profiling, automation policies, jobs, activity log,
  OpenAPI docs, `/healthz`, `/readyz` and Prometheus `/metrics`.
- **Security** — bcrypt-hashed passwords, JWT sessions, hashed API keys, role-based access
  control (viewer, editor, admin) and an audit trail of every lifecycle action.
- **Worker and scheduler** — database-backed job queue with atomic claiming, live job logs and
  progress, scheduled drift checks and automatic retraining.
- **Web console** (React 19 + TypeScript) — overview dashboard, models, version detail and
  comparison, experiments and runs, jobs with live logs, monitoring with drift heatmaps and
  feature histograms, prediction playground, datasets, activity log and settings; dark and
  light themes, command palette and a fully mocked demo mode.
- **One-command setup** on Windows, macOS and Linux — rewritten Docker Compose stack
  (Postgres, RustFS object storage, MLflow, API, worker, web) with health-gated startup, automatic bucket
  creation, a `demo` profile with seeded models and live traffic, `Makefile`, `scripts/dev.sh`
  and `scripts/dev.ps1`, a no-Docker dev mode and full-stack smoke tests.
- **Production deployment** — non-root multi-stage images, nginx with security headers, a Caddy
  HTTPS overlay, configuration reference, deployment guide with backups and upgrades.
- **CI/CD** — GitHub Actions for lint, type checks, unit/integration/component/e2e tests with
  coverage, Docker builds and a compose smoke test; a tag-triggered release workflow that
  publishes multi-arch images to GHCR.
- **Project hygiene** — pre-commit hooks, Dependabot, issue and PR templates, contributing
  guide, security policy and code of conduct.
- **Documentation** — setup guide, user guide, use cases, architecture, API reference, testing
  guide, ADRs and a task-by-task handoff log.

### Changed

- Training now uses the reference dataset **plus labeled production data**, so retrained models
  learn the drifted distribution.
- Prediction logging writes one database row per prediction instead of one MLflow run.
- Configuration comes from environment variables with documented defaults instead of values
  hard-coded in scripts and compose files.

- **Object storage:** the default S3 store is now [RustFS](https://github.com/rustfs/rustfs)
  (Apache-2.0) instead of MinIO, whose Community Edition images are no longer published. The
  compose services are `objectstore` / `objectstore-init` (volume `objectstore-data`), settings
  are `DRIFTWISE_OBJECT_STORE_*` (image, endpoint, credentials, ports, console URL) and the API
  field `minio_console_url` is now `object_store_console_url`. MinIO or any external S3 service
  is a configuration change; `DRIFTWISE_MINIO_CONSOLE_URL` is still read as a deprecated alias.

### Removed

- The Streamlit dashboard, the per-script Docker images (`docker/Dockerfile.*`) and the
  host-specific `D:/…` volume mount.

### Fixed

- The reference dataset is no longer overwritten by retraining.
- The inference service no longer crashes when no model has been promoted yet.
- `MLFOW_REGISTRY_URI` typo in the legacy inference image.
- Manual steps on a fresh install (exporting `.env` in PowerShell, creating the artifact bucket
  by hand in the MinIO console) are automated.

[Unreleased]: https://github.com/sashwati2309/mlops-platform/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/sashwati2309/mlops-platform/releases/tag/v1.0.0
