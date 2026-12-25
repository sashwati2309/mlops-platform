# Interview talking points

Notes for discussing Driftwise in interviews: a two-minute walkthrough, the design decisions and
trade-offs, what I would do next, and likely questions with answers. Everything here matches the
code; file references point to where to look if asked to go deeper.

## The two-minute walkthrough

1. **Problem.** Models degrade when production data drifts, and most tools only cover one stage
   (tracking, serving or drift reports). My original side project had the classic gaps: it
   "retrained on drift" using the original dataset, used MLflow's deprecated stages, opened an
   MLflow run per prediction and crashed without a production model.
2. **What Driftwise does.** It closes the loop: serve and log predictions → collect ground truth
   → scheduled drift checks → retrain on reference + labelled production data → promotion gate →
   hot reload, with one-click rollback and an audit trail.
3. **How it is built.** A pure ML library (`driftwise.core`) under a service layer shared by a
   FastAPI API, a background worker and a CLI; MLflow 3 as the registry using aliases; Postgres
   (SQLite in dev mode); a React + TypeScript console; Docker Compose for one-command setup.
4. **How I know it works.** An integration test runs the whole loop and checks that the retrained
   champion is right ≈ 96 % of the time on drifted traffic versus ≈ 56 % for the old one; 637
   backend tests at 97 % coverage, 241 frontend tests, 118 Playwright end-to-end tests, a CI job
   that boots the real stack and smoke-tests it, and an independent review whose findings were
   fixed and tracked.
5. **Demo.** `make demo`, open the overview, show the drifting model, the drift report, a retrain
   job's promotion decision, and the compare view.

## Design decisions and trade-offs

| Decision | Why | Trade-off / what I'd revisit |
|---|---|---|
| **MLflow aliases, not stages** ([ADR 0001](../adr/0001-mlflow-aliases-over-stages.md)) | Stages are deprecated; aliases are mutable pointers (`champion`, `challenger`, `previous`), so promotion and rollback are pointer moves and serving loads `models:/name@champion`. | Three aliases cover the workflow today; canary or shadow deployments would add more (e.g. `canary`) and traffic splitting in serving. |
| **Fair promotion gate** | A candidate's metrics come from a test split that includes recent production rows; the champion's logged metrics come from an older split. Re-scoring the champion on the candidate's hold-out makes the comparison apples to apples. | Costs one extra evaluation per training run (cheap for tabular models). The hold-out still mixes reference and production rows; a time-based split would be a good option. |
| **Guardrail metrics in the gate** | An independent review caught a retrain that gained 3.75 points of accuracy while its log loss went from 0.13 to 2.40 — a badly overconfident model the single-metric gate promoted. Now the candidate must also not regress log loss or ROC AUC by more than a tolerance (`guardrail_failed`). | One tolerance for all guardrails, in each metric's own units; per-metric tolerances or confidence intervals on the hold-out would be finer. |
| **Native drift engine** ([ADR 0002](../adr/0002-native-drift-engine.md)) | KS, PSI and JS are a few dozen lines with SciPy, fully testable, with an explicit decision rule and chart-ready output. Evidently stays optional for rich HTML reports. | Univariate only — no multivariate drift or concept-drift detection yet. |
| **KS + PSI guard** | KS p-values become tiny on large windows even for irrelevant shifts; requiring PSI ≥ 0.1 alongside KS keeps alerts meaningful. | Thresholds still need tuning per data volume; I documented recommended settings per scenario. |
| **Retrain on reference + production, capped at 70 % production** | The model must learn the new distribution without forgetting the reference one, and a burst of traffic should not dominate. | The cap is a fixed fraction; weighting by recency would be a refinement. Label bias (only reviewed cases get labels) is a known risk, called out in the use cases. |
| **Cooldown after a drift retrain** | The reference doesn't change after retraining, so a persisting shift would retrain on every check. | A smarter approach would compare against the *new* champion's training distribution, or prompt the user to adopt a new reference. |
| **Database-backed job queue** ([ADR 0003](../adr/0003-db-backed-job-queue.md)) | No Redis/RabbitMQ to operate; the claim is an atomic conditional `UPDATE … WHERE status='queued'` that works on SQLite and Postgres; jobs are auditable rows with logs and progress. | Polling (2 s) instead of push; fine for training-scale workloads, not for high-throughput task queues. Postgres `SKIP LOCKED` or a broker would be the next step at scale. |
| **One DB insert per prediction request** | Prediction logs feed drift checks, live accuracy and retraining; an insert is cheap compared with the legacy MLflow run per prediction. | At thousands of requests per second you'd batch writes or stream to a log/queue and aggregate. |
| **Champion cache with TTL** | Serving re-resolves the alias every 15 s (immediately after a promotion in the same process) and keeps serving the cached model if MLflow blips. | Multiple API replicas converge within the TTL rather than instantly; a pub/sub invalidation would make it immediate. |
| **Pure `core` library** | ML logic has no web or DB imports, so it is unit-testable and reusable from a notebook; API, worker and CLI share one service layer. | Slightly more plumbing between layers. |
| **React console with a mock mode** ([ADR 0004](../adr/0004-react-console.md)) | The same MSW handlers drive dev mode, tests, Playwright and a static demo, so the UI could be built and tested in parallel with the backend. | Mock fixtures must be kept in step with the API — a contract test drives every endpoint through the typed client to catch drift. |

## What I would do next

1. **Alerting** — Slack/email/webhook notifications on `drift.detected`, `model.promoted` and
   `job.failed` (the event bus is already there).
2. **Better drift science** — multivariate drift (e.g. a domain classifier), performance-based
   triggers on live accuracy, and adaptive thresholds by sample size.
3. **Safer deployment** — shadow and canary releases with traffic splitting and automatic rollback
   on live-accuracy regressions.
4. **Broader models** — regression tasks, categorical features with encoders in the pipeline, and
   importing externally trained models.
5. **Scale** — batched prediction logging, Postgres `SKIP LOCKED`, horizontal API replicas, a Helm
   chart.
6. **Enterprise** — OIDC single sign-on, workspaces, retention policies for prediction logs.

## Likely questions, with answers

**"How do you know drift actually hurt the model, and isn't just noise?"**
Two signals: the drift statistics (with a PSI guard on KS and a minimum sample size per window)
and live accuracy from ground-truth feedback. Drift alone queues a retrain, but the promotion gate
only promotes if the new model is measurably better on the same held-out data — so a false alarm
costs a training run, not a bad deployment.

**"What if labels arrive months later?"**
Then live accuracy lags, so feature drift and prediction drift (the predicted-class mix) are the
early signals. I'd turn auto-promote off, review challengers, and retrain once outcomes have
accumulated — the use-case guide's credit-risk scenario describes that setup.

**"How does the system avoid promoting a worse model?"**
The gate: configurable metric (accuracy, macro F1/precision/recall, ROC AUC or log loss with
direction awareness), a minimum improvement, guardrail metrics (by default log loss and ROC AUC
may not get worse beyond a tolerance, so a more accurate but overconfident model is rejected),
and six explicit decision codes. With auto-promote off, candidates wait as challengers for a
human. Promotions are serialised per model and a version's status is derived from the
`champion` alias, so concurrent promotions cannot leave two champions. And rollback is one click
because `previous` is always tracked.

**"Why not Airflow/Kubeflow/a message queue?"**
For this scope the database already guarantees what the queue needs: atomic claims, durability,
and visibility. Fewer moving parts makes the self-hosted, one-command experience possible. The
trade-off is polling and throughput; I'd revisit it at scale.

**"How do you handle concurrency between workers?"**
The claim is a single conditional `UPDATE`; only one worker's update matches `status='queued'`. A
test races three threads for one job. Running jobs heartbeat; jobs of a silent worker are failed
after two minutes. The scheduler runs in one worker only, and it never queues a drift check if one
is already queued or running for that model.

**"How is it secured?"**
bcrypt passwords, JWT sessions revoked on password change, API keys stored only as SHA-256
digests (shown once) that cannot mint keys or manage users, roles enforced per endpoint and
tested as a matrix, login rate limiting by real client IP behind the proxy, models loaded only
through a skops allow-list, a production mode that refuses default secrets, an audit log, ports
bound to localhost by default, `/readyz` and `/metrics` off the public port, CSP and security
headers, non-root containers, locked dependencies and a CI security audit.
MLflow and the object-store console have no auth of their own, so they stay on the private network.

**"What was the hardest bug?"**
Good candidates from the project history: PSI on discrete measurements (iris petal widths are
recorded to 0.1 cm, so values sat exactly on bin edges and identical-but-jittered data showed PSI
above 1 — fixed by moving edges to midpoints between distinct reference values); and the unfair
gate comparison that made retrained models look worse than they were until the champion was
re-scored on the same hold-out.

**"How did you test the UI?"**
Page tests render real pages with the real router against MSW mocks; an axe audit runs on every
main page; a token-contrast test checks WCAG AA in both themes; Playwright covers the core
journeys on desktop and mobile.

**"Did you use AI tools?"**
Answer honestly and specifically: which parts were generated or assisted, and what you did —
defining the architecture and contracts, reviewing and testing, debugging, and the decisions in
the table above. Interviewers care most that you understand and can defend the design.

**"What would you change if you started again?"**
A time-based hold-out for the gate, categorical feature support from day one, and an
event/notification abstraction before the UI, since alerting is the most requested next feature.

## Numbers to remember

* 637 backend tests · 97 % coverage · 241 frontend tests · 91 % line coverage · 118 Playwright tests
* Security review: 13 findings fixed (1 high — model loading no longer trusts MLflow artifacts)
* Independent review: 39 findings — 36 fixed, 2 partly (the licence is the owner's choice;
  models cannot be archived yet), 1 owner decision
* Retrained champion ≈ 96 % vs old champion ≈ 56 % on drifted traffic (integration test)
* 42 REST paths · 3 roles · 6 ADRs · ~20 console screens
* Demo seed: 2 models, 6 versions, ~10,000 predictions in ~20 s
* Single-row inference ≈ 6–12 ms depending on the model
