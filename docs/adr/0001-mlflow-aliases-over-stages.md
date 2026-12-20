# ADR 0001: Use MLflow aliases instead of stages

* Status: Accepted
* Date: 2026-12-20

## Context
The legacy promoter moved versions between the `Staging`/`Production` **stages**. MLflow has replaced
stages with **aliases**: named, mutable pointers such as `models:/iris-classifier@champion`.

## Decision
Use three aliases: `champion` (serving), `challenger` (latest candidate) and `previous` (last champion,
used for one-click rollback). Version tags (`driftwise.status`, `driftwise.reason`, `driftwise.promoted_at`,
`driftwise.promoted_by`) record the decision trail.

## Consequences
Serving resolves `@champion` and hot-reloads when it moves. Rollback is a single alias move.
Code never calls `transition_model_version_stage`.
