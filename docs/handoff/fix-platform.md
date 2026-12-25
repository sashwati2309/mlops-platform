# Handoff log — workstream `fix-platform` (wave 3: platform follow-up fixes)

Branch `wip/fix-platform`. Scope: the follow-up fixes from `docs/RESUME.md` §4 step 2 (on branch
`wip/resume`) that fall in backend/, docker/, compose, scripts/, CI and the operator docs. One
entry per task, newest at the bottom. Docker work used the compose project `fixplat` and
`DRIFTWISE_IMAGE_TAG=fixplat` only. Baseline before any change: `pytest -q` → 526 passed,
2 skipped.

---

### FP-03 — Keep the event loop free during large dataset uploads  (2026-12-25)
**What:** `POST /api/v1/datasets` (`api/routers/datasets.py`) still awaits the multipart body but
now runs `dataset_service.create_from_upload` (CSV parse, profile, schema check, file write, DB
insert) through `fastapi.concurrency.run_in_threadpool`. The streaming body-size limit
(`BodySizeLimitMiddleware`, `MAX_UPLOAD_MB` + 1 MB) and the in-service size check are unchanged.
Audit of every other route: it was the only `async def` handler; all others (predict, training
enqueue, MLflow-backed reads, `/metrics`) are sync `def` and already run in the threadpool.
**Why:** review finding — the handler parsed the CSV on the event loop, so a large upload stalled
every other request, `/healthz` included (an orchestrator could restart a healthy API).
**Reproduction (before/after):** `driftwise api` on SQLite, 48 MB / 950,000-row CSV, `/healthz`
polled every 50 ms during the upload, 3 runs each (scripts kept outside the repo):
before — worst gap **3,933 / 3,937 / 3,972 ms** (p50 2.3 ms); after — worst **65 / 48 / 50 ms**
(p50 14 ms, p95 37 ms). Upload time 4.2 s → 4.7 s.
**Tests:** new `tests/integration/test_api_concurrency.py`:
`test_healthz_answers_while_a_large_upload_is_processed` (real uvicorn server in a thread; the
CSV processing is slowed by 1.5 s; every `/healthz` probe issued while the upload is processing
must answer in < 750 ms — fails on the old code with no probe answering before the upload
finished) and `test_only_reviewed_handlers_are_async` (walks all API routes, also inside
FastAPI's nested included routers, and fails when an unreviewed `async def` handler appears).
`ruff check`, `ruff format --check`, `mypy` (77 files) clean; `pytest --cov` → **528 passed,
2 skipped, 97 %** (baseline 526 + 2 new).
**Docs updated:** `docs/performance.md` (new "Large uploads and the event loop" section).
**Next / caveats:** CHANGELOG line for fix-docs: "Fixed: a large dataset upload no longer blocks
the API's event loop (health probes and predictions kept answering; worst `/healthz` gap 3.9 s →
65 ms)."

### FP-04 — `integration` marker on every integration module  (2026-12-25)
**What:** `tests/integration/conftest.py` gains a `pytest_collection_modifyitems` hook that adds
`pytest.mark.integration` to every item whose path is under `tests/integration` (the hook sees
all items, so it filters by path). The three per-module `pytestmark` lines it replaces were
removed (`test_registry.py`, `test_registry_trust.py`, `test_closed_loop.py`). New guard
`tests/unit/test_markers.py` asserts, for every collected item, marked ⇔ under
`tests/integration`.
**Why:** `pytest -m integration` selected only 3 of the (now 23) integration modules.
**Tests:** collection — all 531; `-m integration` 229; `-m "not integration"` 302
(229 + 302 = 531). Runs — `pytest -q -m integration` → 229 passed (130 s);
`pytest -q -m "not integration"` → 300 passed, 2 skipped (11 s); sum = 531 = full suite.
`ruff`, `ruff format --check`, `mypy` clean.
**Docs updated:** `backend/README.md` (test commands).
**Next / caveats:** `docs/testing.md` (fix-docs) may want the same two commands.
