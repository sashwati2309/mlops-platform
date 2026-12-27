# ADR 0007: Poll for live data instead of WebSockets

* Status: Accepted
* Date: 2026-12-27

## Context
The Live page and the system map show what happens now: traffic, checked answers, events and jobs.
A page that is a few seconds behind is fine. The data comes from two kinds of processes (API and
worker) that share only the database, and the console must also work as a static demo without a server.

WebSockets or server-sent events would need a connection per open tab, a way to pass changes between
processes (for example a message broker or Postgres `LISTEN`, which SQLite lacks), sign-in for long
connections, and proxies that keep them open. Behind all that, the numbers would still be queries.

## Decision
`GET /api/v1/live` returns one snapshot, and the console asks for it every two seconds.

* Each query is limited by a short time window or a row count and uses an existing index.
* Each API process shares a snapshot between callers for at least one second, and for at least ten
  times as long as it took to compute.
* The console stops asking while its tab is hidden, while the user has paused it, and after a `4xx`.

## Consequences
* No broker, no open connections and no special proxy settings. Normal sign-in, roles and feature
  switches apply, and the mock API can answer it.
* Data is two to three seconds old, more when the database is under heavy load.
* Each visible tab sends one small request every two seconds. More viewers cost requests, not
  database work: a process computes one snapshot at a time for each model in view.
* Something that needs an answer within a second, or streams text, needs another way. That would be
  a new decision.
