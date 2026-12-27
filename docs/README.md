# Driftwise documentation

Everything about Driftwise, organised by what you are trying to do — following the
[Diátaxis](https://diataxis.fr/) split into tutorials, how-to guides, reference and explanation.
Working on the project itself? Start with the [project status](STATUS.md). New here? Start with the [setup guide](setup-guide.md), then the
[tour in 10 minutes](user-guide.md#tour-in-10-minutes).

## Tutorials — learn by doing

| Document | You will… |
|---|---|
| [Setup guide → first run with demo data](setup-guide.md#6-first-run-with-demo-data) | Start the full stack with two weeks of demo history on Windows, macOS or Linux. |
| [Tour in 10 minutes](user-guide.md#tour-in-10-minutes) | Sign in to the demo, follow the loop on the system map, press **Simulate drift** and watch the drift check, the retrain and the promotion gate decide. |
| [The closed loop by hand](user-guide.md#the-closed-loop-by-hand) | Send drifted traffic, run a drift check, trigger a retrain on production data, read the gate's decision and roll back, one step at a time. |

## How-to guides — get a task done

| Document | Covers |
|---|---|
| [Setup guide](setup-guide.md) | Prerequisites per OS, Docker and no-Docker modes, verifying, stopping, resetting, upgrading, troubleshooting. |
| [User guide](user-guide.md) | Every screen and feature, each with what it is for, the steps, what it needs (role, feature switch) and what to watch out for: overview, system map, Live, models, training, "try all algorithms", data checks, lineage, model cards, compare, promotion gate, shadow tests, serving, explanations, batch predictions, feedback, drift, live accuracy, simulate drift, Connect and API keys, Python client, MCP server, AI connection, insights and assistant, JupyterLab, jobs, datasets, alerts, feature switches, settings, and [troubleshooting per feature](user-guide.md#troubleshooting). |
| [Use cases](use-cases.md) | Personas, six real-world scenarios with recommended policy settings, when not to use Driftwise, comparison with other tools. |
| [Deployment guide](deployment.md) | A single production VM with HTTPS (Caddy), published images, backups and restore, upgrades, monitoring, production checklist. |
| [Kubernetes guide](kubernetes.md) | The Helm chart: trying it out, production values, scaling, security, upgrades, testing the chart. |
| [Testing guide](testing.md) | Running every suite (backend, Postgres mode, frontend, Playwright, compose smoke), coverage, CI, conventions. |
| [Contributing](../CONTRIBUTING.md) | Development setup, branches, Conventional Commits, pull requests, testing rules, releasing. |
| [Frontend how-tos](frontend.md#7-how-to) | Add an endpoint, a page or a mock scenario to the console. |

## Reference — look something up

| Document | Covers |
|---|---|
| [REST API guide](api.md) | Authentication, roles, conventions, error codes and every endpoint with curl examples and real responses. |
| [OpenAPI document](api/openapi.json) | The machine-readable API schema (also served live at `/api/v1/openapi.json`, with Swagger UI at `/api/docs`). |
| [Configuration reference](configuration.md) | Every environment variable: secrets, application settings, MLflow and object storage, ports, images, demo, frontend build. |
| [CLI reference](../backend/README.md#cli-reference) | The `driftwise` command: `dev`, `api`, `worker`, `seed`, `train`, `promote`, `drift`, `simulate`, `create-user`, `export-openapi`, … |
| [Backend README](../backend/README.md) | Package layout, quick start, settings, migrations, running tests. |
| [Console README](../frontend/README.md) | Stack, scripts, environment, mock mode, project structure. |
| [Python client](../clients/python/README.md) | Install, methods and errors of the small client for your own programs, and the MCP server. |
| [Performance](performance.md) | Measured endpoint and predict latency on 50,000 predictions (SQLite and Postgres), the benchmark scripts and tuning suggestions. |
| [Glossary](glossary.md) | Champion, challenger, PSI, KS, JS, reference data, feedback, drift share and more. |
| [Technical specification](design/SPEC.md) | The v1.0 contract: architecture, settings, ML core API, database, REST API, closed-loop behaviour. |
| [Changelog](../CHANGELOG.md) | Release notes. |
| [Security policy](../SECURITY.md) | Reporting vulnerabilities, the security model, model-artifact trust, operator responsibilities, known limitations. |

## Explanation — understand how and why

| Document | Covers |
|---|---|
| [Architecture](architecture.md) | Components, request flow, the closed loop, job lifecycle, data model (ERD), registry aliases and tags, security model, deployment topology, extensibility. |
| [ML core](ml-core.md) | Schemas, datasets, the closed-loop training frame, training, evaluation, the drift statistics and decision rule, the promotion gate, the MLflow registry wrapper, the simulator — with the maths. |
| [Frontend architecture](frontend.md) | Layers, routing, data fetching, auth, design system, mock mode, accessibility, testing. |
| [Architecture decision records](adr/) | [0001 aliases over stages](adr/0001-mlflow-aliases-over-stages.md) · [0002 native drift engine](adr/0002-native-drift-engine.md) · [0003 DB-backed job queue](adr/0003-db-backed-job-queue.md) · [0004 React console](adr/0004-react-console.md) · [0005 Postgres + S3 storage](adr/0005-postgres-and-minio.md) · [0006 monorepo](adr/0006-monorepo-layout.md) · [0007 polling over WebSockets](adr/0007-polling-over-websockets.md) · [template](adr/0000-template.md) |
| [Research](research.md) | Audit of the original project, market scan of MLOps tools, presentation patterns, design direction. |

## Project history and planning

| Document | Covers |
|---|---|
| [Roadmap](ROADMAP.md) | The task breakdown from side project to product, phase by phase, and the post-v1.0 backlog. |
| [Project status](STATUS.md) | **Start here to continue the work:** branches, action list, how to go back to a working version. |
| [Plan for 1.1](PLAN-v1.1.md) | How each part of version 1.1 is meant to work, with the design decisions. |
| [Handoff log](HANDOFF.md) | The consolidated, task-by-task log of what changed and how it was tested. |
| Workstream handoffs | Detailed logs per workstream — wave 1: [core](handoff/core.md) · [api](handoff/api.md) · [web](handoff/web.md) · [infra](handoff/infra.md); wave 2: [platform](handoff/platform.md) · [e2e](handoff/e2e.md) · [docs](handoff/docs.md) · [hardening](handoff/hardening.md); wave 3: [fix-platform](handoff/fix-platform.md) · [fix-web](handoff/fix-web.md) · [fix-docs](handoff/fix-docs.md) · [review](handoff/review.md); wave 4: [w4-backend](handoff/w4-backend.md) · [w4-web](handoff/w4-web.md) · [w4-docs](handoff/w4-docs.md) |

## Showcase

Material for presenting the project (drafts written for the owner; nothing here is published
automatically):

| Document | Covers |
|---|---|
| [Project summary](showcase/project-summary.md) | Elevator pitch, problem, solution, architecture highlights, measured results. |
| [Resume bullets](showcase/resume-bullets.md) | Quantified bullets in several lengths. |
| [LinkedIn post drafts](showcase/linkedin-post.md) | Three draft posts in different tones, with suggested media. |
| [Interview talking points](showcase/interview-talking-points.md) | Design decisions, trade-offs, what's next, likely questions with answers. |

## Images

Screenshots (both themes), the hero image and the animated demo tour (`demo.webp`) live in
[`assets/`](assets/). They are generated from the console in mock mode by `npm run screenshots`
and `npm run demo:record` — see [`assets/README.md`](assets/README.md) and
[testing](testing.md#5-end-to-end-tests-playwright).
