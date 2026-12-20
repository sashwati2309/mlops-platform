# ADR 0005: Postgres for state, MinIO for artifacts, SQLite for dev

* Status: Accepted
* Date: 2026-12-20

## Context
The legacy stack stored MLflow metadata in SQLite inside a bind mount with a Windows-only path.

## Decision
Compose runs Postgres (databases `driftwise` and `mlflow`) and MinIO (bucket created automatically).
Without Docker, everything falls back to SQLite files and a local artifact directory under `.driftwise/`.

## Consequences
Portable named volumes, concurrent access, and a zero-dependency dev mode.
