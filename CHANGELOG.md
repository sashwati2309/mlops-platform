# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Feature switches:** admins turn optional parts on and off under Settings → Features. Operators can
  fix a part with `DRIFTWISE_FEATURES`. The Experiments page and the Playground are the first two.
- **System map and Live page:** the map shows the whole loop, from data to retraining, with the state of
  each step. The Live page shows predictions per second, latency, right answers, jobs and events, updated
  every two seconds (`GET /api/v1/live`). Both cover all models or one, and each has a feature switch.
- **Model cards:** a one-page summary per version (purpose, limits, data, scores, approval, live
  health) to read, print or download as Markdown.
- **"Why this prediction?"** in the Playground and the prediction log: how far each input pushed the
  result (`POST /models/{name}/explain`).
- **Batch predictions:** upload a CSV and download it with predictions (console and
  `POST /batch-predictions`). Files are deleted after `DRIFTWISE_BATCH_RETENTION_DAYS`.
- **Accuracy alerts:** a scheduled check of the champion's live accuracy on labelled predictions,
  next to the drift check. Below an absolute floor or a set distance under the champion's hold-out
  accuracy, Driftwise records `accuracy.dropped` for the alert channels, queues a retrain with the
  trigger `accuracy`, or both; `accuracy.recovered` follows when it is back. Too few labels decide
  nothing. Policy fields `accuracy_*`, `GET /models/{name}/accuracy`, job type `accuracy_check`, a
  status badge, a card on the Monitoring tab and a threshold line on the accuracy chart. Feature
  switch `accuracy_alerts`. Database version 0011.
- **Lineage:** each version traced from its dataset and training job through its MLflow run to the
  predictions it served and the drift reports about them, on the version page and as a layer on the
  system map, with a list view for phones and screen readers (`GET /models/{name}/lineage`).
- **Data checks before training:** missing values, types, ranges and new classes, compared with the
  reference's profile. Results show on the job and dataset pages; the policy field
  `data_check_policy` decides whether problems warn or block the training. Datasets can be checked by
  hand (`POST /datasets/{id}/checks`). Migration `0012`.
- **Try all algorithms:** a `tune` job trains every algorithm over a small grid or random search
  (bounded, seeded, with a time budget), logs each trial as a nested MLflow run, registers the best
  as a candidate and runs the normal promotion gate. The job page shows a leaderboard.
- **Shadow tests:** a challenger answers a share of live requests in the background, next to the
  champion, and the console compares agreement, accuracy on labelled rows and latency as they come in
  (`/models/{name}/shadow-tests`). Callers only get the champion's answer and never wait for the
  shadow; a slow or failing shadow is dropped or counted. The promotion gate can require a passed
  shadow test (`require_shadow` in the policy, decision `shadow_not_passed`): the winning candidate
  then waits as the challenger, is tested and promoted or rejected by the result. Feature switch
  `shadow`; settings `DRIFTWISE_SHADOW_WORKERS`, `DRIFTWISE_SHADOW_QUEUE_SIZE`,
  `DRIFTWISE_SHADOW_REFRESH_SECONDS`; migration `0013`.
- **Alert channels:** send drift warnings, failed jobs and other events to Slack-compatible or
  generic webhooks (Settings → Alerts, `/api/v1/alert-channels`, admin only). Filter by severity
  and event type, sign requests with HMAC-SHA256, send a test. Failed deliveries are retried for
  about an hour, and alerts survive restarts. Links use the new setting `DRIFTWISE_PUBLIC_URL`.
- **Archive models:** put a model away and restore it later (console, `POST /models/{name}/archive`
  and `/restore`). Archived models serve nothing and run no jobs; their history is kept.
- **Static demo:** `npm run build:demo` now works on any static host, also under a sub-path such as
  GitHub Pages. See [the deployment guide](docs/deployment.md#static-demo).
- **Helm chart** for Kubernetes in `deploy/helm/driftwise`, with bundled or external Postgres and
  object storage, network policies and the `restricted` pod security standard. See
  [the Kubernetes guide](docs/kubernetes.md).
- **Limited API keys:** a key gets an access level (`read`, `predict` or `full`) and an optional expiry.
  Existing keys keep full access. The new **Connect** page shows the address, the way to a key and
  code for curl, Python and JavaScript with a real example.
- **Python client** in `clients/python`: predict, send feedback, follow jobs and read drift reports.
- **MCP server:** Claude and other AI tools can read the workspace and answer questions about it, with an
  API key and without changing anything. `driftwise-mcp` runs on a user's computer, or for a team with
  `make mcp`. Off by default (Settings → Features).
- **AI connection** under Settings → AI (admins): Claude, OpenAI, Gemini, Vertex AI (service account
  `service.json`) or any OpenAI-compatible server (vLLM, Ollama, LM Studio, gateways), with a connection
  test, a monthly token limit and usage per part. Keys are encrypted at rest (`DRIFTWISE_ENCRYPTION_KEY`,
  `driftwise rotate-secrets`; in the Helm chart `secrets.encryptionKey` and `secrets.encryptionOldKeys`)
  and never returned or logged. Single predictions are only sent when an
  admin allows it.
- **Insights:** short notes next to the overview, a model and a drift report, rule-based without an AI
  and written by the AI from the same numbers with one (notes with other numbers are dropped). Feature
  `ai_insights`, off by default.
- **Assistant:** a side panel that answers questions about the workspace with streamed answers, read-only
  tools that run with the asker's rights, links to the data it used, and a chat history per user. Feature
  `ai_assistant`, off by default. New settings `DRIFTWISE_ENCRYPTION_KEY`,
  `DRIFTWISE_ENCRYPTION_OLD_KEYS` and `DRIFTWISE_AI_TIMEOUT_SECONDS`; database version `0010`.
- **Simulate drift:** a button for editors on the model page and the system map sends made-up drifted
  traffic, checks it and lets the normal loop retrain and decide, so an audience can watch the loop at
  work. Clearly marked as simulated; one story per model at a time, with a cooldown
  (`DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS`). `POST /models/{name}/demo-story`, and
  `scripts/demo-story.sh` / `.ps1` for presenters.
- **JupyterLab workspace (optional):** `make notebooks` starts JupyterLab with the Python client,
  MLflow and scikit-learn, and three example notebooks. It binds to `127.0.0.1`, always needs a token
  or password and gets no platform secrets. With `DRIFTWISE_NOTEBOOK_URL` and the switch *Notebooks*
  on, the console links to it and offers "Open in notebook" code for models and datasets.
  The image installs from its own lock (`docker/notebooks/requirements.lock`), compiled against the
  backend's lock so shared libraries have the platform's versions.

### Changed

- **User guide rewritten for 1.1:** a [tour in 10 minutes](docs/user-guide.md#tour-in-10-minutes)
  with the demo and **Simulate drift**, every screen and feature grouped by task, a *Needs* line per
  feature (role and feature switch), the Python client, what the AI parts share and their limits,
  screenshots of the 1.1 screens in both themes, and
  [troubleshooting per feature](docs/user-guide.md#troubleshooting). The old tutorial is kept as
  [The closed loop by hand](docs/user-guide.md#the-closed-loop-by-hand); its old link still works.
- `require_feature` checks only that the caller is signed in; role, key access and the session-only rule
  stay with each route, so a switch never changes which error a key gets.
- **Console on phones:** tables keep their most important columns in view, the version timeline and
  long button rows wrap properly, and the active settings tab is scrolled into view.
- Comparing versions starts with the champion and the newest other version already selected.
- Every page has its own browser-tab title. Experiment charts show times when runs are close together.

### Fixed

- **Alerts:** drift events of live drift checks (`drift.detected`, `drift.cleared` and the
  `retrain.triggered` they cause) never reached alert channels, because they were stored like the
  demo's back-dated history.
- **Alerts:** the "Only about" choices of an alert channel now cover every kind of event, including
  the new ones: data checks, shadow tests, the AI connection, feature switches, the demo story,
  reference data and alert channels. Before, a channel could only be narrowed to them through the API.
- The content security policy blocked the script that applies the saved theme, so every page logged
  an error and could flash in the wrong theme. The script is now a file of its own.
- **Promotion gate:** two trainings of one model on different workers, or a promotion or rollback
  during a training, could let a candidate replace a champion it was never compared with.
- **Last admin:** two concurrent requests could remove the last two admins.
- **Sign-in limit:** parallel wrong passwords were all checked before the first failure counted.
- Creating the same user or model twice at the same moment answers `409` instead of `500`, and
  several API processes can start on an empty database.
- The Activity page grouped events by UTC day, so other time zones could see a day twice.
- The System page no longer links to Prometheus metrics that the web container does not serve.
- The OpenAPI document no longer points to a `LICENSE` file that does not exist.

- **Jobs lost with their worker** now write a `job.failed` event, so alert channels report a crashed
  worker too.
- An unexpected error while an alert is sent uses up its attempts instead of being retried forever.
- The logo was invisible on phones.
- `backups/`, which the backup guide creates in the repository folder, is now ignored by git, so a
  database dump cannot be committed by accident.
- The optional `[evidently]` extra installed a pandas version that Evidently cannot use.
- **Drift alerts:** drift checks never sent `drift.detected`, `drift.cleared` and `retrain.triggered`
  to alert channels, because these events were stored like replayed history. Only the demo seed's
  history is skipped now.

## [1.0.0] - Unreleased

The first product release: the side project `mlops-platform` becomes **Driftwise**, a
self-healing MLOps platform that trains, ships, monitors and retrains models on autopilot.
The per-workstream build logs behind this entry are in [`docs/HANDOFF.md`](docs/HANDOFF.md).

### Added

- **Closed-loop ML lifecycle** — train → register → evaluate → gated promotion → serve → log
  predictions → collect ground truth → detect drift → retrain on production data → promote,
  with one-click rollback to the previous champion.
- **ML core library** (`driftwise.core`) — dataset schemas and validation, built-in datasets
  (iris, wine, breast cancer), deterministic training (random forest, gradient boosting,
  logistic regression), full evaluation metrics, a native drift engine (KS, PSI and
  Jensen–Shannon per feature plus prediction drift), a promotion gate with six decision codes
  (including guardrail metrics) that re-scores the champion on the candidate's hold-out set, and
  a synthetic traffic simulator with controllable drift. Optional Evidently HTML export (`[evidently]` extra).
- **MLflow 3 registry integration** using model aliases (`champion`, `challenger`, `previous`)
  instead of the deprecated stages; models are logged in the skops format.
- **Control-plane REST API** (FastAPI, 47 paths, 58 operations) — models and versions, compare,
  promote, rollback, serving with hot reload of the champion, predictions and feedback, live
  accuracy, drift reports and timelines, datasets with profiling and deletion, automation
  policies, jobs, activity log, overview and traffic aggregates, OpenAPI docs (exported to
  `docs/api/openapi.json` and kept current by a snapshot test), `/healthz`, `/readyz` and
  Prometheus `/metrics`.
- **Accounts and access** — bcrypt-hashed passwords, JWT sessions, hashed API keys, role-based
  access control (viewer, editor, admin) and an audit trail of every lifecycle action.
- **Password management** — self-service password change (`POST /api/v1/auth/password`;
  Settings → Profile → *Change password* in the console, with a strength meter), an admin
  *Reset password* action in Settings → Users with a password generator, and
  `driftwise reset-password EMAIL` for operators. Every change revokes older sessions and is
  recorded as `user.password_changed`.
- **Guardrail metrics in the promotion gate** — a candidate must beat the champion on the
  primary metric *and* not regress any guardrail metric (default `log_loss` and `roc_auc_ovr`)
  by more than the policy's tolerance (default 0.05); otherwise the decision is
  `guardrail_failed`. Policies gain `guardrail_metrics` and `guardrail_tolerance` (migration
  `0004`; `[]` switches them off), job results and the console show every guardrail check, and
  the version page shows the gate's own verdict apart from any manual promotion reason.
- **Dataset lifecycle** — admins can delete uploads (`DELETE /api/v1/datasets/{id}`, refused
  with `409 dataset_in_use` while a model uses it as its reference; event `dataset.deleted`),
  a reference switch is recorded as its own event (`reference.changed`), and models can be
  created from an uploaded CSV with a target-column picker; columns that are not numeric are
  reported as `ignored_columns` instead of being dropped silently.
- **Worker and scheduler** — database-backed job queue with atomic claiming, live job logs and
  progress, cancellation, orphan recovery, scheduled drift checks and automatic retraining with
  a cooldown.
- **`driftwise` CLI** — `api`, `worker`, `dev [--demo]` (SQLite, local MLflow, in-process
  worker), `migrate`, `seed [--demo]`, `train`, `promote`, `drift`, `simulate [--forever]`,
  `create-user`, `reset-password`, `export-openapi`, `version`; `driftwise api
  --forwarded-allow-ips` (env `FORWARDED_ALLOW_IPS`) names the proxies whose
  `X-Forwarded-For` is trusted.
- **Demo data** — `driftwise seed --demo` replays a 14-day story (iris drifts and recovers
  after an automatic retrain; breast-cancer screening shows a warning) with ~10k predictions,
  29 drift reports, jobs, events and demo users, in about 20 seconds.
- **Database migrations** — Alembic `0001` (schema), `0002` (`users.password_changed_at`),
  `0003` (indexes for hot queries) and `0004` (policy guardrails), applied on start-up under a
  Postgres advisory lock.
- **Web console** (React 19 + TypeScript) — overview dashboard, models, version detail and
  comparison, experiments and runs, jobs with live logs, monitoring with drift heatmaps and
  feature histograms, prediction playground, datasets, activity log and settings; dark and
  light themes that follow the operating system until you pick one, ⌘K command palette, mobile
  layout with a scrolling model tab bar, a `/__ui` component gallery and a fully mocked demo
  mode (MSW). API error codes become friendly messages (for example a live countdown on the
  sign-in form while it is rate-limited, and a "signed out everywhere" notice after a password
  change); detail pages that fail offer a way back; schedule and autopilot copy is derived from
  the models' policies; charts draw real time axes and show gaps where there was no traffic.
- **One-command setup** on Windows, macOS and Linux — Docker Compose stack (Postgres, RustFS
  object storage, MLflow, API, worker, web) with health-gated start-up, automatic bucket
  creation, a `demo` profile with seeded models and live traffic, `Makefile`, `scripts/dev.sh`
  and `scripts/dev.ps1`, a `doctor` prerequisite check, a no-Docker dev mode (`make dev`, and
  `make dev-demo` / `.\scripts\dev.ps1 dev-demo` with the demo data seeded) and full-stack smoke
  tests (`scripts/smoke.sh`, `scripts/smoke.ps1`).
- **Production deployment** — non-root multi-stage images, nginx with security headers, a Caddy
  HTTPS overlay, configuration reference, deployment guide with backups and upgrades.
- **Tests** — 776 backend tests (774 passed, 2 skipped, 97 % coverage: unit, integration, the
  full closed loop, an RBAC matrix over every route, SQLite and PostgreSQL), 255 frontend
  unit/component/page tests in 25 files with an axe audit (91 % line coverage), and a
  Playwright suite of 126 end-to-end tests (desktop and mobile, axe checks on 18 pages in both
  themes, a console-clean sweep over 31 routes) plus an opt-in real-backend spec.
- **CI/CD** — GitHub Actions for lint, type checks, backend tests on Python 3.11/3.12 with
  SQLite and PostgreSQL (85 % coverage floor), frontend tests and builds, Playwright e2e, a
  security job (`pip-audit`, `bandit`, `npm audit`), infra checks, Docker builds and a compose
  smoke test (Bash and PowerShell); a tag-triggered release workflow that publishes multi-arch
  images to GHCR (prepared, not yet triggered).
- **Benchmarks** — `backend/benchmarks/` generates 50,000 predictions of synthetic history and
  measures 15 read endpoints and single-row predict latency; results in
  [`docs/performance.md`](docs/performance.md).
- **Docs assets generated by script** — 42 screenshots (20 pages × dark/light plus phone
  layouts), the README hero and an animated demo tour (`docs/assets/demo.webp`), captured from
  the console's built-in demo data via `npm run screenshots` and `npm run demo:record` with a
  pinned clock for reproducible images.
- **Project hygiene** — pre-commit hooks, Dependabot, issue and PR templates, contributing
  guide, security policy and code of conduct.
- **Documentation** — setup guide, user guide with a 10-minute closed-loop tutorial, use cases,
  architecture with diagrams, API reference, ML core and drift maths, configuration,
  deployment, performance, testing guide, glossary, ADRs, a showcase kit and a task-by-task
  handoff log.

### Changed

- Training now uses the reference dataset **plus labeled production data** (capped by
  `max_feedback_fraction`), so retrained models learn the drifted distribution.
- Prediction logging writes one database row per prediction instead of one MLflow run.
- Configuration comes from `DRIFTWISE_*` environment variables with documented defaults instead
  of values hard-coded in scripts and compose files.
- **Object storage:** the default S3 store is now [RustFS](https://github.com/rustfs/rustfs)
  (Apache-2.0) instead of MinIO, whose Community Edition images are no longer published. The
  compose services are `objectstore` / `objectstore-init` (volume `objectstore-data`), settings
  are `DRIFTWISE_OBJECT_STORE_*` (image, endpoint, credentials, ports, console URL) and the API
  field `minio_console_url` is now `object_store_console_url`. MinIO or any external S3 service
  is a configuration change; `DRIFTWISE_MINIO_CONSOLE_URL` is still read as a deprecated alias.
- `driftwise api` binds to `127.0.0.1` by default; the Docker image passes `--host 0.0.0.0`
  explicitly.
- The compose stack disables MLflow 3's GenAI job runner by default
  (`MLFLOW_ENABLE_JOB_EXECUTION=false`; idle MLflow memory 2.2 GiB → 0.7 GiB) and the demo
  simulator sends 20 predictions every 10 seconds instead of 200.
- Every file Driftwise writes (stored CSVs, the exported OpenAPI document) is UTF-8 with LF
  line endings on every OS, and SQLite URLs are built portably from Windows or POSIX paths.
- The web container no longer proxies `/readyz` and `/metrics` (they answer `404` on the public
  port); probe and scrape the API on the internal network (`api:8000`) or `127.0.0.1:8000`.
  `scripts/smoke.sh` / `smoke.ps1` read readiness from `GET /api/v1/system/health` instead.
- nginx's request-body limit follows `DRIFTWISE_MAX_UPLOAD_MB` + 1 MB (it was a fixed `100m`;
  `DRIFTWISE_MAX_UPLOAD_SIZE` is now an optional override), and `GET /api/v1/system/info`
  reports `max_upload_mb` so the console checks uploads against the server's own limit.
- The hardening settings (`DRIFTWISE_LOGIN_MAX_ATTEMPTS`, `DRIFTWISE_LOGIN_WINDOW_SECONDS`,
  `DRIFTWISE_MAX_REQUEST_MB`, `DRIFTWISE_MODEL_REFRESH_WAIT_SECONDS`) set in `.env` reach the
  containers.
- Traffic series use the same rolling window as the KPIs, so the buckets of a 24 h chart add up
  to `predictions_24h` (the first bucket is partial); empty buckets report `null` latency
  instead of `0`.
- A version's status is derived from the `champion` alias, and promotions of one model are
  serialised, so concurrent promotions can never leave two champions.
- Backend dependencies are locked (`backend/requirements.lock`, `requirements-dev.lock`) and
  used as constraints by the Docker image and CI, so builds are reproducible.
- The production web bundle carries no mock or development artefacts (no MSW worker or chunk,
  no component gallery, no source maps): `dist/` shrank from 13 MB to 2.6 MB, and a build check
  fails if any of them comes back.
- A freshly seeded demo waits one policy interval before its first scheduled drift check, and
  every seeded event and job sits on one consistent timeline (actor `seed`).

### Security

- **Model loading no longer trusts artifact contents:** models are loaded only as skops files
  with Driftwise's own type allow-list; pickle artifacts, bundled code and paths outside the
  model directory are refused (`500 untrusted_model`). Previously anyone able to write to MLflow
  or the object store could get code execution in the API and worker.
- A password change revokes every access token issued before it (`401 token_revoked`).
- Sign-in is rate-limited per e-mail and client address (`429 rate_limited` with `Retry-After`;
  `DRIFTWISE_LOGIN_MAX_ATTEMPTS`, `DRIFTWISE_LOGIN_WINDOW_SECONDS`) and takes the same time for
  unknown e-mails and wrong passwords.
- Request bodies are limited while they stream (`DRIFTWISE_MAX_REQUEST_MB`, uploads
  `DRIFTWISE_MAX_UPLOAD_MB`) and refused with `413 payload_too_large`.
- Production start-up refuses weak or placeholder secret keys (including the compose default),
  short admin passwords and `DRIFTWISE_CORS_ORIGINS=*`.
- CORS no longer allows credentials and lists explicit methods and headers; API responses carry
  `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, a deny-all CSP and `no-store`.
- Uploads accept CSV text only (extension allow-list, no binary content, at most 1,000,000
  rows); client paths never reach dataset names; predictions copy only schema features and
  refuse non-finite values; the events type filter escapes `LIKE` wildcards.
- Client request ids are validated and text logs escape control characters (no log injection).
- Dependency floors raised to the first releases without known advisories (`starlette>=1.3.1`,
  `mlflow>=3.18`, `scikit-learn>=1.5`, `python-multipart>=0.0.31`, `pyjwt>=2.15`,
  `pytest>=9.0.3`); `pip-audit`, `npm audit` and `bandit` are clean.
- Tests enumerate every API route and fail if one answers without credentials or allows a role
  below the one in the specification.
- API keys cannot use session-only routes: `/api-keys`, `/users` and `/auth/password` answer
  `403 session_required` to any key, so a leaked key cannot mint its successor or manage users.
- Login rate limiting sees the real client address behind the bundled nginx: nginx overwrites
  `X-Forwarded-For`, the API trusts it only from private-network peers
  (`DRIFTWISE_FORWARDED_ALLOW_IPS`), and proxies in front of nginx are listed in
  `DRIFTWISE_TRUSTED_PROXIES`.
- Stricter input validation, each with a clear `422`: references must be able to train
  (`invalid_reference`), values beyond the float32 range are refused (`schema_error` with one
  stable `details` shape), duplicate CSV headers are refused (`duplicate_columns`), booleans are
  no longer read as numbers or labels, integer class labels are matched by name before being
  read as indices, hyperparameters are validated when a job is queued (`invalid_params`; job
  logs no longer contain tracebacks), and unknown `status` / `type` filters are refused
  (`invalid_filter`).
- The API docs pages load pinned `swagger-ui-dist` and `redoc` versions with Subresource
  Integrity hashes (and no Google Fonts).
- CI runs `pip-audit`, `bandit` and `npm audit --omit=dev` on every push; accepted advisories
  are listed with their reason in the workflow.

### Performance

- New indexes (`ix_predictions_label_at`, `ix_events_model_created`): the labelled-predictions
  KPI on Postgres went from a 13 ms sequential scan to a 0.24 ms index-only scan.
- Traffic and live-accuracy aggregates are bucketed in SQL: 7-day traffic 104 → 66 ms (SQLite)
  and 131 → 74 ms (Postgres), 14-day performance 101 → 55 ms (SQLite) on 50,000 predictions.
- Predict fast path for all-numeric rows: logistic-regression single-row predict p50 25 → 7 ms
  in-process.
- Dataset uploads are parsed off the event loop: during a 48 MB upload the worst `/healthz`
  response gap went from 3.9 s to 65 ms, so health probes and predictions keep answering.
- The overview's p95 latency is computed in SQL on Postgres (`percentile_cont`) instead of
  loading every 24 h latency into Python.
- Champion re-checks run in the background: a slow or unreachable MLflow delays at most one
  request by `DRIFTWISE_MODEL_REFRESH_WAIT_SECONDS` (1 s) instead of blocking serving; MLflow
  HTTP calls get a 30 s timeout and two retries by default.

### Removed

- The legacy `src/` scripts (training, promotion, inference, drift detection, automation and
  the empty API skeleton), replaced by the `driftwise` package.
- The Streamlit dashboard, the per-script Docker images (`docker/Dockerfile.*`), the root
  `requirements.txt`, `data/reference/`, `reports/` and the host-specific `D:/…` volume mount.

### Fixed

- The reference dataset is no longer overwritten by retraining.
- The inference service no longer crashes when no model has been promoted yet (`409` instead).
- `MLFOW_REGISTRY_URI` typo in the legacy inference image.
- Manual steps on a fresh install (exporting `.env` in PowerShell, creating the artifact bucket
  by hand in the MinIO console) are automated.
- Workers send heartbeats during long jobs, and jobs of killed workers are recovered without
  another restart.
- Cancelling a training job never hides a promotion; cancelling a finished job answers `409`.
- A champion that cannot be scored is no longer replaced automatically.
- On SQLite, traffic and accuracy buckets no longer round rows into the next bucket, and the
  token of a deleted user no longer works for a later account that reuses the id.

[Unreleased]: https://github.com/sashwati2309/mlops-platform/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/sashwati2309/mlops-platform/releases/tag/v1.0.0
