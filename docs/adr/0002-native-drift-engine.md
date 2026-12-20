# ADR 0002: Native drift engine; Evidently optional

* Status: Accepted
* Date: 2026-12-20

## Context
Evidently produced an HTML report per run. The console needs numbers it can chart over time
(per-feature drift, history, heatmaps), and Evidently's API changed substantially between 0.4 and 0.7.

## Decision
Compute KS statistic/p-value, PSI and Jensen-Shannon distance per feature with numpy/scipy, plus
prediction drift, and store the results as JSON in `drift_reports`. Offer Evidently HTML export
behind an optional `[evidently]` extra.

## Consequences
Small dependency footprint, native charts, full control of thresholds. Methods are documented and tested.
