# Resume bullets

Drafts for the owner's resume and portfolio, in several lengths. Each claim maps to something in
this repository, and the numbers come from the test runs recorded in the
[testing guide](../testing.md).

> **Before you use these:** keep only what you can explain in depth in an interview, adjust the
> wording to your own role in building it, and refresh the numbers if the test counts change.
> If parts were built with AI coding assistants, say so when asked — the design decisions,
> trade-offs and verification are what interviewers will probe (see
> [interview talking points](interview-talking-points.md)).

## Project line

**Driftwise — self-healing MLOps platform** · Python, FastAPI, MLflow 3, scikit-learn, React,
TypeScript, PostgreSQL, Docker · [github.com/sashwati2309/mlops-platform](https://github.com/sashwati2309/mlops-platform)

## One-liners (pick one)

* Built **Driftwise**, a self-hosted MLOps platform that detects data drift in production,
  retrains models on labelled production data and promotes them only through a fair promotion gate.
* Turned a collection of ML scripts into a full-stack MLOps product with a FastAPI control plane,
  MLflow 3 registry, background job system and a React/TypeScript console, backed by ~1,000 tests.

## Standard bullets (pick 3–5)

1. **Designed and built a closed-loop ML lifecycle** — serve → log predictions → collect ground
   truth → detect drift → retrain on production data → gated promotion → hot reload — that
   recovered accuracy on drifted traffic from ≈ 56 % (old champion) to ≈ 96 % (retrained champion)
   in an automated integration test.
2. **Implemented a native drift engine** (per-feature Kolmogorov–Smirnov, Population Stability
   Index and Jensen–Shannon distance, plus prediction drift) with stored history, scheduled checks
   and an explicit decision rule that guards against KS over-sensitivity on large samples.
3. **Built a FastAPI control plane** with 42 REST paths, JWT sessions, hashed API keys, role-based
   access control (tested as a matrix over every endpoint), a uniform error envelope, OpenAPI
   docs, health probes and Prometheus metrics.
4. **Replaced deprecated MLflow stages with aliases** (`champion` / `challenger` / `previous`),
   enabling one-click rollback, and designed a promotion gate that re-scores the champion on the
   candidate's hold-out set for an apples-to-apples comparison and rejects candidates that
   regress guardrail metrics (log loss, ROC AUC).
5. **Engineered a database-backed job queue** with atomic claiming (race-tested with concurrent
   workers on SQLite and PostgreSQL), live log streaming, cooperative cancellation, heartbeats and
   orphan recovery — no message broker required.
6. **Delivered a product-grade React 19 + TypeScript console** (~20 screens, light/dark design
   system, command palette, mobile layout) with automated axe accessibility audits and a mock
   mode that runs the full UI without a backend.
7. **Reached 97 % backend coverage across 637 pytest tests and 91 % frontend line coverage
   across 241 Vitest tests**, plus 118 Playwright end-to-end tests with accessibility and
   console-error checks, a CI security audit and a CI smoke test of the full Docker stack.
8. **Packaged the platform for one-command setup on Windows, macOS and Linux** — non-root
   multi-stage Docker images, a health-gated Compose stack (Postgres, S3 storage, MLflow, API,
   worker, nginx), cross-platform scripts and a tag-triggered multi-arch release workflow.
9. **Fixed critical flaws in the original pipeline**: retraining that ignored production data,
   one MLflow run per prediction, a service that crashed without a production model, and
   host-specific infrastructure paths.
10. **Documented the system end to end** — setup and user guides, API reference, architecture with
    sequence/state/ER diagrams, six architecture decision records and a use-case guide.

## Short variants (for a skills-dense resume)

* Self-healing MLOps platform: drift detection → retraining on production data → gated promotion → hot reload.
* FastAPI + MLflow 3 control plane; React/TypeScript console; Postgres; Docker; GitHub Actions CI.
* 637 backend tests (97 % coverage), 241 frontend tests (91 % lines), 118 Playwright e2e tests.
* Native drift engine (KS, PSI, JS); fair promotion gate; DB-backed job queue with atomic claims.

## Matching the job description

| If the role emphasises… | Lead with bullets |
|---|---|
| ML engineering / MLOps | 1, 2, 4, 5 |
| Backend / platform | 3, 5, 8, 7 |
| Full-stack | 6, 3, 1, 7 |
| Data science moving to production | 1, 2, 9, 4 |
| Quality / reliability | 7, 5, 8, 3 |
