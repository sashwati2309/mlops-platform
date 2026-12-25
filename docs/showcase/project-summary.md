# Driftwise — project summary

> A one-page overview for recruiters, hiring managers and anyone evaluating the project.
> Every number below was measured on the code in this repository (see the
> [testing guide](../testing.md) and the [handoff logs](../handoff/)).

## Elevator pitch

**Driftwise is a self-hosted MLOps platform that keeps machine-learning models healthy on its
own.** It serves predictions, collects ground truth, detects when production data drifts away
from what a model was trained on, retrains on the new production data, and only promotes the
new model if it is measurably better — all visible in a polished web console and fully
scriptable through a REST API and CLI. One command starts it on Windows, macOS or Linux.

## The problem

Models degrade silently. The data they see in production drifts — a sensor is recalibrated, a
marketing campaign brings in different customers, fraudsters change tactics — and accuracy falls
long before anyone notices. Most open-source tools solve one slice of the problem: MLflow tracks
experiments, Evidently produces drift reports, serving frameworks serve. Wiring them into a
reliable loop (detect → retrain on fresh labelled data → validate → deploy → roll back if needed)
is left to every team, usually as fragile scripts and cron jobs.

My starting point was exactly that: a side project made of separate scripts. It retrained on the
original dataset instead of production data (so "retraining on drift" never learned anything new),
used MLflow's deprecated stages, opened an MLflow run for every prediction, and crashed when no
model was in production.

## The solution

Driftwise closes the loop in one product:

| Step | What happens |
|---|---|
| **Serve** | `POST /models/{name}/predict` answers with the current champion, validates input against the model's schema, and logs every prediction with one database insert. |
| **Learn the truth** | Ground-truth labels are attached to stored predictions whenever they arrive, giving live accuracy. |
| **Monitor** | Scheduled drift checks compare recent traffic with the reference data, feature by feature (KS, PSI, Jensen–Shannon) plus prediction drift. |
| **Retrain** | On drift, a retrain job trains on the reference data **plus labelled production data** (capped so the model does not forget the original distribution). |
| **Gate** | The candidate is compared with the champion on the *same* held-out rows; only real improvements are promoted, automatically or after human review. |
| **Recover** | Serving hot-swaps to the new champion; one click rolls back. Every step lands in an audit log. |

## Architecture highlights

* **Clean layering.** A pure ML library (`driftwise.core`: no web or database imports, tested on
  its own) under a service layer shared by the FastAPI API, the background worker and the CLI —
  so a promotion behaves identically from the console, a CI pipeline or a terminal.
* **MLflow 3 with aliases.** `champion`, `challenger` and `previous` aliases replace deprecated
  stages and make rollback a pointer move.
* **No extra infrastructure for jobs.** A database-backed queue with an atomic conditional
  `UPDATE` claim works on both SQLite and Postgres; jobs stream logs and progress into their row;
  heartbeats recover jobs from crashed workers.
* **A fair promotion gate with guardrails.** The champion is re-scored on the candidate's
  hold-out set, so a candidate whose test data contains new production rows is not compared with
  stale metrics, and guardrail metrics (log loss, ROC AUC by default) reject a candidate that wins
  on accuracy but becomes badly calibrated.
* **Production-shaped platform.** Non-root multi-stage Docker images, a health-gated Compose stack
  (Postgres, S3-compatible storage, MLflow, API, worker, nginx-served console), Prometheus metrics,
  JSON logs, an optional HTTPS overlay, and a tag-triggered multi-arch release workflow.
* **Product-grade UI.** React 19 + strict TypeScript, a token-based design system with light and
  dark themes, ~20 screens, a command palette, mobile layout, automated accessibility audits, and
  a mock mode that runs the whole console without a backend.

```mermaid
flowchart LR
  UI["React console"] --> API["FastAPI control plane"]
  CI["Apps / CI (API keys)"] --> API
  API <--> PG[("Postgres")]
  W["Worker + scheduler"] <--> PG
  API <--> MLF["MLflow 3 registry"]
  W <--> MLF
  MLF --> S3[("S3 artifacts")]
```

Full details: [architecture](../architecture.md).

## Results, by the numbers

| | |
|---|---|
| **Automated tests** | 637 backend tests (unit + integration, SQLite and PostgreSQL) at **97 %** coverage; 241 frontend tests at **91 %** line coverage; 118 Playwright end-to-end tests on desktop and mobile with axe accessibility checks and a console-error sweep over 29 routes; a CI security audit and a compose smoke test of the real stack |
| **Security review** | 13 findings fixed — 1 high (models are loaded only as skops files with Driftwise's own allow-list, so a write to MLflow cannot execute code), 5 medium (token revocation on password change, login rate limiting, streaming body limits, weak-secret refusal, bounded predict input), 7 low; `bandit`, `pip-audit` and `npm audit` clean and enforced in CI |
| **Independent review** | A fresh-eyes staff-engineer review found 39 issues (promotion race, label handling, input validation, a single-metric gate, unscoped API keys, mock text in the real UI, unlocked dependencies, …); 36 were fixed with tests, 2 partly (the licence is the owner's choice; models cannot be archived yet) and 1 is an owner decision — tracked in [the review](../handoff/review.md#resolution-2026-12-25) |
| **Closed loop, measured** | In the core integration test, after drift the old champion is right ≈ 56 % of the time on drifted traffic; the automatically retrained champion ≈ 96 %. In the demo seed, live accuracy drops from ≈ 0.95 to ≈ 0.65 during a drift episode and recovers after the drift-triggered retrain. |
| **API surface** | 42 REST paths (51 operations), OpenAPI documented and snapshot-tested, uniform error envelope, role-based access on every endpoint (tested as a matrix) |
| **Serving latency** | Single-row inference ≈ 6 ms (logistic regression) to ≈ 7–12 ms (200-tree random forest) on a shared 4-CPU container |
| **Setup time** | One command (`make demo` / `.\scripts\dev.ps1 demo`); the demo seed builds two weeks of realistic history — two models, six versions, ~10,000 predictions — in about 20 seconds |
| **Codebase** | ≈ 13k lines of typed Python in the `driftwise` package (ruff + mypy), ≈ 26k lines of strict TypeScript in `frontend/src` (tests next to the code included), 6 architecture decision records, full docs set |

## Tech stack

Python 3.11/3.12 · scikit-learn · pandas · SciPy · MLflow 3 · FastAPI · Pydantic v2 ·
SQLAlchemy 2.0 · Alembic · Typer · PostgreSQL · React 19 · TypeScript · Vite · Tailwind CSS v4 ·
Radix UI · TanStack Query · Recharts · MSW · Docker · Docker Compose · nginx · GitHub Actions ·
pytest · Vitest · Playwright · Ruff · mypy · ESLint.

## What I would build next

Alerting (Slack, email, webhooks) on drift and failed jobs; regression tasks; canary and shadow
deployments; SSO with OIDC; a Helm chart; importing externally trained models; and a hosted,
read-only demo built from the existing mock mode.

## Links

* [README](../../README.md) · [Setup guide](../setup-guide.md) · [User guide](../user-guide.md)
* [Use cases](../use-cases.md) · [Architecture](../architecture.md) · [API](../api.md)
* Source: <https://github.com/sashwati2309/mlops-platform>
