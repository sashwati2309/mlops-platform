# ADR 0003: Database-backed job queue

* Status: Accepted
* Date: 2026-12-20

## Context
Retraining used to shell out to `docker compose run trainer`, which needs the Docker CLI on the host and
leaves no record. Celery/Redis would add two moving parts to a self-hosted product.

## Decision
Jobs are rows in the `jobs` table. Workers claim them with an atomic conditional `UPDATE`, capture logs
into the row and record results. A scheduler in the worker enqueues policy-driven drift checks.
In dev mode the worker can run as a thread inside the API process.

## Consequences
Works on SQLite and Postgres, observable from the UI, no extra infrastructure. Throughput is modest by
design; a broker-based runner can implement the same interface later.
