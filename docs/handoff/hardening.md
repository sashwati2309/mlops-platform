# Handoff log — workstream `hardening` (branch `wip/hardening`, wave 2)

Scope: roadmap Phase 6 — P6-01 security review (backend), P6-02 performance, P6-03
cross-platform notes. Commands run from `backend/` in the Python 3.12 venv
(`-e "backend[dev,postgres]"`) with `MLFLOW_DISABLE_AGENT_HINT=1`. Baseline before any change:
`pytest -q` → 411 passed, 2 skipped (1 min 58 s).

`SECURITY.md` is edited by workstream `platform` this wave; the wording this review proposes for
it is collected at the end of this file.

## Status summary (for the coordinator and the next workstreams)

* **Done:** P6-01 (security review: 13 issues fixed — 1 high, 5 medium, 7 low — plus verified
  controls and a dependency/static-analysis audit), P6-02 (indexes, SQL bucketing, predict fast
  path, outage-proof serving, benchmarks + `docs/performance.md`), P6-03 (Windows paths,
  encodings, line endings).
* **Merge notes:** migrations `0002` (users.password_changed_at) and `0003` (indexes) are new;
  `docs/api/openapi.json` was regenerated (login documents 429, error descriptions know 413/429,
  `predict?source` is nullable) — platform also regenerates it for the
  `object_store_console_url` rename, so re-export after merging. I did not touch the
  `MINIO_CONSOLE_URL`/`minio_console_url` lines.
* **For platform:** stop proxying `/metrics` through the public web port (see *Chosen not to
  fix*); production now refuses the compose default `DRIFTWISE_SECRET_KEY`
  (intended); set `FORWARDED_ALLOW_IPS` for uvicorn behind nginx so the login limiter sees real
  client IPs; keep nginx `client_max_body_size` ≥ `MAX_UPLOAD_MB` + 1 MB; consider
  `bandit -r backend/src -q` and `pip-audit` in CI (both clean). New settings:
  `MAX_REQUEST_MB`, `LOGIN_MAX_ATTEMPTS`, `LOGIN_WINDOW_SECONDS`, `MODEL_REFRESH_WAIT_SECONDS`.
* **For e2e/frontend:** new error codes `token_revoked` (401 → sign-in page), `rate_limited`
  (429, show `error.message`), `payload_too_large` (413), `unsupported_file_type` /
  `too_many_rows` (422 on upload), `untrusted_model` (500). `driftwise api` binds `127.0.0.1` by
  default now.
* **Final verification:** SQLite `pytest -q` and Postgres (`hardening-pg`) runs are listed in
  the last entry.

### Findings overview (P6-01)

| # | Severity | Issue | Entry |
|---|---|---|---|
| 1 | High | Model artifacts from MLflow loaded with pickle / bundled code / the artifact's own skops allow-list (code execution for anyone who can write to MLflow or MinIO) | P6-01e |
| 2 | Medium | Password change did not revoke existing tokens | P6-01a |
| 3 | Medium | Unlimited login attempts (online guessing) | P6-01b |
| 4 | Medium | Request bodies unbounded; uploads spooled to disk before the size check | P6-01c |
| 5 | Medium | Production accepted the public compose `SECRET_KEY` and trivially weak keys | P6-01c |
| 6 | Medium | Predict built a DataFrame from all request keys (memory/CPU exhaustion) | P6-01d |
| 7 | Low | Login timing revealed whether an e-mail exists | P6-01a |
| 8 | Low | `CORS_ORIGINS=*` and 1-char admin password accepted in production; credentialed CORS | P6-01c |
| 9 | Low | No security headers on API responses | P6-01c |
| 10 | Low | Log injection via `X-Request-ID` and CR/LF in logged values | P6-01c |
| 11 | Low | Non-finite feature values caused 500s | P6-01d |
| 12 | Low | Uploads: any extension/binary content, unbounded rows, Windows client paths in names | P6-01d |
| 13 | Low | `LIKE` wildcards not escaped in the events type filter | P6-01d |
| — | Info | Asserts in production code, API bound to 0.0.0.0 by default | P6-01f |
| — | Deps | Vulnerable versions allowed by the declared floors (installed env was clean) | P6-01g |

### Chosen not to fix (and why)

* **Token in `localStorage` (frontend, read-only for this workstream):** an XSS would expose it;
  mitigated by the web container's strict CSP and the 12 h expiry/password-change revocation.
  Moving to an `HttpOnly` cookie would need CSRF protection and a frontend change.
* **`/metrics`, `/readyz` unauthenticated:** by SPEC (Prometheus/orchestrators); they expose
  model names and counters only. **But the web container's nginx proxies `/metrics` (and
  `/readyz`) on the public port** (`docker/nginx/templates/default.conf.template`, location
  `^/(api/|healthz$|readyz$|metrics$)`) — platform should drop `metrics` from that location (or
  `allow` only private ranges) and let Prometheus scrape `api:8000` on the compose network.
* **MLflow and MinIO have no Driftwise authentication:** by design of the stack; documented as
  an operator responsibility, and the loader no longer trusts their content (finding 1).
* **Login limiter is per process and keyed on e-mail + IP:** dependency-free as requested; an
  attacker who knows an e-mail can lock that e-mail *from their own IP* only (from every IP if
  the proxy hides client addresses — hence the `FORWARDED_ALLOW_IPS` note).
* **HSTS:** belongs on the TLS-terminating proxy (Caddy overlay), not the API.
* **1-second `iat` granularity:** a token issued in the same second as a password change
  survives; acceptable.
* **CSV formula injection:** Driftwise never exports CSVs back to users (previews are JSON).

---

### P6-01a — Token and API key hardening  (2026-12-20)
**Findings:**

| Severity | Issue | Fix | Test |
|---|---|---|---|
| Medium | A password change did not invalidate existing sessions: a stolen token stayed valid for up to 12 h after an admin reset the password. | New column `users.password_changed_at` (migration `0002`), set on every password change; `get_principal` rejects tokens whose `iat` predates it with `401 token_revoked`. `iat` is now a required claim. | `test_password_change_revokes_existing_tokens`, `test_renaming_a_user_does_not_revoke_tokens`, `test_tokens_without_issued_at_are_rejected`, `test_token_predates_uses_whole_seconds` |
| Low | Account enumeration through timing: an unknown e-mail returned without running bcrypt (≈ 250 ms faster than a wrong password at cost 12). | `security.dummy_password_check()` runs bcrypt against a cached dummy hash of the same cost. | `test_login_with_unknown_email_still_runs_bcrypt`, `test_dummy_password_check_matches_real_cost` |
| Info | API key lookup relied on the database equality only. | Digest re-checked with `hmac.compare_digest` after the indexed lookup (defence in depth; the lookup itself is on a SHA-256 of a 190-bit secret, so it is not exploitable). | `test_api_key_digest_is_compared_in_constant_time` |
| Verified | Algorithm pinning (`none`, HS384/HS512 refused), role taken from the DB not the token, disabled users and disabled key owners refused, key role follows owner demotion, disabled state only revealed with the right password. | — (already correct) | `test_only_hs256_tokens_are_accepted`, `test_role_comes_from_the_database_not_the_token`, `test_api_key_follows_its_owner`, `test_disabled_account_is_reported_only_with_the_right_password` |
| Verified | Every non-public route rejects anonymous, garbage-bearer and unknown-key requests. | New guard test enumerates every operation of the OpenAPI document (49 operations) and fails if a route answers without credentials or a new public route appears. | `test_every_non_public_route_rejects_anonymous_requests`, `test_public_routes_answer_anonymously` |

**Why:** P6-01 asks for a security-engineer review of authN/authZ; these are the gaps found.
**Tests / dry run:** new tests written first and seen failing (4 of 13), then green.
`ruff check src tests`, `ruff format --check src tests`, `mypy` (75 files) clean;
`pytest -q` → 426 passed, 2 skipped. Alembic autogenerate parity test still empty after `0002`.
**Docs updated:** `backend/README.md` (new *Security notes*), `docs/api.md` (`token_revoked`).
**Next / caveats:** `iat` has one-second resolution — a token issued in the same second as the
password change survives (documented in `token_predates`). Tokens issued before this release
have an `iat`, so nobody is signed out by the upgrade. API keys are not revoked by a password
change (they are separate credentials; revoke them explicitly).

### P6-01b — Login brute-force protection  (2026-12-20)
**Findings:**

| Severity | Issue | Fix | Test |
|---|---|---|---|
| Medium | `POST /auth/login` accepted unlimited guesses (online password guessing; bcrypt cost alone allows ~4 guesses/s/core). | Dependency-free `services/ratelimit.AttemptLimiter`: sliding window of failures per `email|client-ip`, `429 rate_limited` + `Retry-After` once `LOGIN_MAX_ATTEMPTS` (5) failures fall inside `LOGIN_WINDOW_SECONDS` (300); success resets; key count bounded (LRU, 10 000) so e-mail spraying cannot exhaust memory; `0` disables. Domain errors can now carry headers (`DriftwiseError.headers`). | `tests/unit/api/test_ratelimit.py` (7), `test_login_is_rate_limited_after_repeated_failures`, `test_successful_login_resets_the_failure_count`, `test_lockout_expires`, `test_rate_limit_can_be_disabled` |

**Why:** P6-01 "login brute force"; kept in-process and dependency-free as requested.
**Tests / dry run:** unit tests written first (module missing → fail); the two lock-out
integration tests fail against the previous router and pass with the fix. `ruff`, `ruff format
--check`, `mypy` (76 files) clean; `pytest -q` → 437 passed, 2 skipped (1 min 27 s).
`docs/api/openapi.json` regenerated (login documents `429`; `error_responses` knows `413`/`429`).
**Docs updated:** `backend/README.md` (settings + security notes), `docs/api.md` (429).
**Next / caveats (platform):** the limiter is per process (effective limit × uvicorn workers).
Behind nginx every request comes from the proxy address unless uvicorn trusts
`X-Forwarded-For`: set `FORWARDED_ALLOW_IPS` (uvicorn env var) to the web container's address
or network in compose, otherwise the key degrades to "per e-mail" — which still stops guessing
but lets an attacker lock a known account for 5 minutes. The frontend should show the 429
message (`error.message`) on the login form; it already renders error envelopes generically.

### P6-01c — HTTP layer, configuration guard rails and logging  (2026-12-20)
**Findings:**

| Severity | Issue | Fix | Test |
|---|---|---|---|
| Medium | Request bodies were unbounded: Starlette spools multipart files to disk before the upload endpoint sees them (the 50 MB check ran *after* the whole file was received), and JSON bodies had no limit — disk/memory exhaustion by any editor or, for `/auth/login`, anonymously. | Pure-ASGI `BodySizeLimitMiddleware`: refuses a declared `Content-Length` above the limit at once and counts chunked bodies as they stream, answering `413 payload_too_large` itself and signalling a disconnect to the app. New setting `MAX_REQUEST_MB` (10); uploads get `MAX_UPLOAD_MB` + 1 MB. | `tests/unit/api/test_middleware.py` (stops reading after the 4th 1 KB chunk with a 3 KB limit), `test_oversized_json_body_is_rejected_before_parsing`, `test_body_limit_is_enforced_while_streaming`, `test_upload_limit_uses_max_upload_mb`; curl dry run against uvicorn (chunked and declared, both 413) |
| Medium | Production accepted any `SECRET_KEY`, including the public compose default `dev-only-insecure-secret-key-change-me-…` (anyone could forge admin tokens) or a 1-character key. | `config.secret_key_problem()`: ≥ 32 chars, ≥ 10 distinct characters, no placeholder markers (`change-me`, `insecure`, `dev-only`, `example`, …). | `test_production_rejects_weak_secret_keys` (4 cases), `test_weak_secret_keys_are_fine_outside_production` |
| Low | Production accepted `CORS_ORIGINS=*` and a 1-character bootstrap admin password. | Both refused at start-up. | `test_production_rejects_wildcard_cors`, `test_production_rejects_short_admin_password` |
| Low | CORS sent `Access-Control-Allow-Credentials: true` with `allow_methods/headers=*`; credentials are never cookies here. | `allow_credentials=False`, explicit method/header lists, `Retry-After` exposed, preflight cached 10 min. | `test_cors_allows_only_configured_origins_without_credentials` |
| Low | No security headers on API responses. | `SecurityHeadersMiddleware`: `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `COOP same-origin`, deny-all CSP for JSON (docs pages get a CSP allowing jsDelivr), `Cache-Control: no-store` under `/api/v1`. | `test_security_headers_on_api_responses`, `test_docs_pages_keep_a_csp_that_lets_them_render` |
| Low | Log injection: client `X-Request-ID` (any 64 chars) was echoed and logged; URL-decoded paths and names with `\n` could forge text log lines. | Request ids must match `[A-Za-z0-9._:-]{1,64}` (else a fresh id); `TextFormatter` escapes CR/LF/ESC in messages (tracebacks stay multi-line). JSON logs were already safe. | `test_unsafe_request_ids_are_replaced` (4), `test_safe_request_ids_are_kept`, `test_text_formatter_neutralises_log_injection`, `test_text_formatter_keeps_tracebacks_multiline` |
| Verified | Unhandled errors answer a generic `500 internal_error` without the exception text or a traceback, in production and development. | — | `test_unhandled_errors_never_leak_details` |

**Why:** P6-01 "input handling" and "secrets & config".
**Tests / dry run:** tests first (13 failing), then green. `ruff`, `ruff format --check`, `mypy`
(76 files) clean; `pytest -q` → 466 passed, 2 skipped (1 min 52 s). Dry run: `driftwise api` on
:8771 with `DRIFTWISE_MAX_REQUEST_MB=1` → 3 MB chunked and declared bodies both `413`; headers
present on a cross-origin GET with no `Access-Control-Allow-Origin` for `https://evil.example`;
six wrong logins → `401 ×5, 429` with `retry-after: 299`.
**Docs updated:** `backend/README.md` (`MAX_REQUEST_MB`, security notes incl. `/metrics`),
`docs/api.md` (413).
**Next / caveats (platform):** the compose default `DRIFTWISE_SECRET_KEY` is now *refused* when
`DRIFTWISE_ENVIRONMENT=production` — intended; the deployment docs should say to generate one.
nginx (`client_max_body_size`) should stay ≥ `MAX_UPLOAD_MB` + 1 MB so the API, not nginx,
produces the JSON 413.

### P6-01d — Untrusted input: uploads, predictions, filters  (2026-12-20)
**Findings:**

| Severity | Issue | Fix | Test |
|---|---|---|---|
| Medium | Predict built `pd.DataFrame(instances)` from the raw rows, so a 10 MB body with ~1M junk keys became a frame with up to 1M columns × 1,000 rows (memory/CPU exhaustion by any editor or API key). | Only schema features are copied before the frame is built (extra keys were dropped later anyway; stored `features` unchanged). | `test_predict_ignores_unknown_keys_without_building_huge_frames` (frame width ≤ 4 with 5,000 junk keys) |
| Low | `1e999` / `Infinity` feature values reached scikit-learn and produced `500 internal_error` ("Input X contains infinity"). | `422 schema_error` listing the non-finite fields. | `test_predict_rejects_non_finite_values` (3) |
| Low | Uploads accepted any extension and binary files (e.g. `model.pkl`, `.xlsx` → confusing parse errors) and unbounded row counts. | Extension allow-list `.csv`/`.txt`/none (`422 unsupported_file_type`), NUL bytes in the first 64 KB → `422 invalid_csv`, at most `MAX_ROWS` = 1,000,000 rows (`422 too_many_rows`, read with `nrows` so the parser stops early). | `test_upload_rejects_non_csv_extensions` (4), `test_upload_accepts_csv_like_names` (4), `test_upload_rejects_binary_content`, `test_upload_row_limit` |
| Low | A Windows client path (`..\..\windows\evil.csv`, `C:\Users\…\iris.csv`) kept its directory part in the dataset *name* on Linux (the stored file name was already generated and safe). | `upload_basename()` uses `PureWindowsPath(...).name` (splits on `\` and `/`) and strips control characters from file and display names. | `test_upload_names_cannot_traverse_paths` (3, also asserts the file lives under `DATA_DIR/uploads`), `test_windows_path_upload_keeps_the_file_name` |
| Low | `GET /events?type=%.` — the prefix filter passed `%`/`_` through to `LIKE`. | `startswith(..., autoescape=True)`. | `test_event_type_prefix_filter_escapes_like_wildcards` |
| Verified | Pagination bounds (`limit` 1–500, `offset` ≥ 0), no raw SQL other than constant `PRAGMA`s and a bound advisory-lock call, ORM everywhere, UTF-8 BOM in uploads handled (now explicit `utf-8-sig`). | — | `test_pagination_bounds` (4), `test_upload_strips_a_utf8_bom` |

**Why:** P6-01 "input handling".
**Tests / dry run:** 12 of 24 new tests failed before the fix (the two predict tests also fail
against the previous `serving.py`, verified by swapping the file back). `ruff`, `ruff format
--check`, `mypy` clean; `pytest -q` → 490 passed, 2 skipped (2 min 11 s).
**Docs updated:** `docs/api.md` (upload limits, error codes), `backend/README.md` (security notes).
**Next / caveats (e2e/frontend):** uploads named e.g. `*.tsv` or `*.xlsx` are now refused with a
clear message; the console's dataset dialog may want to set `accept=".csv,.txt"`.

### P6-01e — Model-loading trust boundary (MLflow artifacts)  (2026-12-20)
**Findings:**

| Severity | Issue | Fix | Test |
|---|---|---|---|
| High | `RegistryClient.load_model` used `mlflow.sklearn.load_model`, which (a) unpickles artifacts logged with `serialization_format="pickle"`, (b) prepends a model's bundled `code_paths` to `sys.path`, and (c) loads skops files with the allow-list stored *inside the artifact's own `MLmodel` file*. MLflow and MinIO have no Driftwise authentication, so anyone able to write to them (or to register a model version) gets code execution in the API and worker processes on the next champion load or promotion re-score. | `load_trusted_sklearn_model()`: download the artifact, refuse non-skops formats and bundled code, check the file stays inside the model dir, and call `skops.io.load(..., trusted=SKOPS_TRUSTED_TYPES)` with Driftwise's list. New `UntrustedModelError` → API `500 untrusted_model` (reason logged, not returned). New versions are logged with `serialization_format="skops"` explicitly. | `tests/integration/test_registry_trust.py`: pickle refused; a model whitelisting `builtins.abs` in its MLmodel loads with MLflow but is refused by Driftwise; bundled code refused; RF/GB/LR trained by Driftwise still load; new versions are skops. `test_untrusted_model_artifact_is_reported_not_loaded` (API envelope) |

**Why:** P6-01 "MLflow model loading — confirm no arbitrary pickle loading from untrusted
sources; document the trust boundary". It was not confirmed, so it is now enforced.
**Tests / dry run:** trust tests fail at import before the change; afterwards
`tests/integration/test_registry.py` (incl. the real `mlflow server` round trip) and the closed
loop still pass. `ruff`, `ruff format --check`, `mypy` clean; `pytest -q` → 496 passed,
2 skipped (1 min 43 s).
**Docs updated:** `docs/ml-core.md` §9.2 (trust boundary), `backend/README.md`, `docs/api.md`.
**Next / caveats:** model versions logged *before* this change by an MLflow that defaulted to
pickle would now be refused — Driftwise has always logged skops on MLflow 3.x, so only
hand-registered versions are affected (retrain them). The skops allow-list is still a
deserialization surface; MLflow/MinIO must stay on a private network (`SECURITY.md`).

### P6-01f — Static analysis triage (bandit + ruff `S`)  (2026-12-20)
**What:** `bandit -r backend/src` (bandit 1.9.4) reported 10 issues (7 low, 3 medium); ruff's
`S` rules were already enabled but `S101` (assert) was ignored everywhere. Triage:

| Finding | Location | Decision |
|---|---|---|
| B101 assert ×5 | `config.py` (`jwt_secret`, `bootstrap_password`), `api/errors.py` (3 handlers) | **Fixed**: explicit `ConfigurationError` / `typing.cast` (asserts vanish under `python -O`). `S101` is now enforced for `src/` (still allowed in tests). |
| B104 bind all interfaces | `cli.py` `driftwise api --host` default `0.0.0.0` | **Fixed**: default is now `127.0.0.1`; the Docker image and compose already pass `--host 0.0.0.0` explicitly. |
| B104 | `cli.py` `dev` URL banner (`host in (...)`) | **Justified** (`# noqa: S104  # nosec B104`): string comparison for a printed URL, nothing binds. |
| B105 hard-coded password | `config.DEV_ADMIN_PASSWORD` | **Justified** (`# nosec B105`): documented dev default, refused in production. |
| B107 hard-coded password default | `cli.py create-user --password ""` | **Justified** (`# nosec B107`): typer prompts (hidden, confirmed) whenever the option is omitted. |
| B310 urlopen | `core/registry.py` MLflow `/health` ping | **Justified** (`# nosec B310`): scheme checked to be http/https on the line above. |
| ruff `S311` (global ignore) | simulation | **Kept**: `random`/`numpy` RNG only drive synthetic traffic; secrets use `secrets`. |

After the change `bandit -r backend/src` → **0 issues** (3 annotated skips), `ruff check` clean.
**Tests / dry run:** `test_api_and_dev_launch_uvicorn` now asserts the `127.0.0.1` default.
`mypy` clean; `pytest -q` → 496 passed, 2 skipped (1 min 48 s).
**Docs updated:** `backend/README.md` (CLI table, bandit/pip-audit commands).
**Next / caveats (platform/CI):** consider adding `bandit -r backend/src -q` and `pip-audit` to
CI (both are clean now).

### P6-01g — Dependency audit  (2026-12-20)
**What:**
- `pip-audit -l` on the resolved environment (fastapi 0.168.3, starlette 1.11.2, mlflow 3.18.2,
  scikit-learn 1.10.0, python-multipart 0.0.37, PyJWT 2.15.1, …): **no known vulnerabilities**.
- `npm audit --omit=dev` and `npm audit` in `frontend/` (read-only): **0 vulnerabilities**.
- But the *declared floors* in `backend/pyproject.toml` allowed vulnerable versions. `pip-audit`
  of the lowest allowed versions found: starlette 0.38.6 (14 advisories, fixed by 1.3.1),
  mlflow 3.1.0 (52, fixed by 3.18.0), scikit-learn 1.4.0 (PYSEC-2024-110, fixed by 1.5.0),
  python-multipart 0.0.9 (14, fixed by 0.0.31), PyJWT 2.8.0 (19, fixed by 2.15.0), and the dev
  dependency pytest 8.2.0 (PYSEC-2026-1845, fixed by 9.0.3).
- Floors raised: `starlette>=1.3.1` (new explicit dependency), `mlflow>=3.18,<4`,
  `scikit-learn>=1.5`, `python-multipart>=0.0.31`, `pyjwt>=2.15`, dev `pytest>=9.0.3`.
  `uv pip compile --resolution lowest-direct` of the new floors → `pip-audit` clean.
- Compatibility of the floors: a separate venv pinned to fastapi 0.133.0, starlette 1.3.1,
  mlflow 3.18.0, scikit-learn 1.5.0, python-multipart 0.0.31, PyJWT 2.15.0 ran the whole suite:
  495 passed; the only failure was the OpenAPI snapshot (older FastAPI renders schemas
  differently — expected). It also exposed one real bug: `predict`'s `source` query parameter
  defaulted to `""`, which does not match its own pattern and made **every** predict call 422 on
  FastAPI versions that validate defaults. Fixed (`str | None = None`); OpenAPI regenerated.
**Why:** P6-01 dependency audit.
**Tests / dry run:** main venv `ruff`, `mypy` clean; `pytest -q` → 496 passed, 2 skipped.
Floors venv as above. `docs/api/openapi.json` regenerated.
**Docs updated:** this file; comment in `pyproject.toml`.
**Next / caveats:** numpy/pandas/scipy floors (1.26/2.1/1.11) have no Python 3.12 wheels at
their lowest versions; they were not changed (no advisories) but cannot be lowest-tested on
3.12. The `.venv`-independent `requirements.txt` at the repo root belongs to platform.

### P6-02 — Performance: indexes, SQL bucketing, predict fast path, bounded refresh  (2026-12-20)
**What:**
- `benchmarks/` (new, not collected by pytest): `generate.py` (demo seed + bulk synthetic
  predictions/events/reports), `bench_api.py` (15 read endpoints, median/p95), `bench_predict.py`
  (single-row p50/p95 in-process or `--url` over HTTP). `docs/performance.md` has the results.
- Data: 50,000 predictions, 5,000 events, 1,000 drift reports in SQLite and in Postgres 16
  (`hardening-pg`, throw-away container on 127.0.0.1:47823).
- `db.base.epoch_seconds()` — portable SQL epoch seconds (`strftime('%s')` / `EXTRACT(EPOCH)`);
  traffic buckets on it and aggregates with numpy, daily accuracy is a SQL `GROUP BY`.
- Migration `0003`: `ix_predictions_label_at`, `ix_events_model_created` (replaces
  `ix_events_model_name`). Postgres plans: label KPI seq scan 13 ms → index-only 0.24 ms; model
  activity feed index scan 0.1 ms.
- Drift timeline selects columns instead of ORM objects.
- Predict fast path (`PredictionService._fast_frame`): all-finite-number rows skip
  `validate_frame`; anything unusual falls back to full validation (same errors).
- Serving: champion re-checks run on a daemon thread; the triggering request waits at most
  `MODEL_REFRESH_WAIT_SECONDS` (new setting, 1 s), others never wait or pile up lookups.
  `AppContext.registry` sets `MLFLOW_HTTP_REQUEST_TIMEOUT=30` / `..._MAX_RETRIES=2` unless set.

**Numbers (median ms, best of three interleaved rounds; box at load ≈ 11 on 4 CPUs):**

| Endpoint | SQLite before → after | Postgres before → after |
|---|---|---|
| traffic 7 d | 104.1 → 65.7 | 130.7 → 74.0 |
| traffic 24 h | 19.4 → 13.4 | 23.6 → 18.1 |
| performance 14 d | 100.7 → 55.4 | 74.4 → 44.8 |
| overview | 108.5 → 105.3 | 130.7 → 128.8 |
| predict, logistic regression, in-process p50 / p95 | 24.9 / 31.9 → 6.8 / 10.0 | — |
| predict, random forest (200 trees), in-process p50 / p95 | 21.5 / 26.9 → 15.2 / 21.3 | — |
| predict over uvicorn + httpx, LR p50 | 23.9 → 6.4–10.8 | — |
| predict over uvicorn + httpx, RF p50 | 21.6 → 16.4–19.7 | — |

Full table (15 endpoints) in `docs/performance.md`; unchanged endpoints moved ±40 % between
rounds, so only large deltas are meaningful.
**Why:** P6-02 — indexed queries, no whole-table loads where SQL can aggregate, cheap predict
wins, MLflow outages must not block serving.
**Tests / dry run:** `tests/integration/test_aggregations.py` (4, written first against the old
code and green on SQLite **and** Postgres before and after the rewrite: boundary rows,
fractional seconds, multi-model, KPIs); `tests/unit/api/test_serving_frames.py` (fast path ==
validation path, unusual rows fall back, errors unchanged);
`test_hanging_registry_does_not_block_serving` (fails before: `model_refresh_wait_seconds`
missing; after: first request < 2 s with a hanging `get_alias`, second < 1 s, exactly one
lookup); `test_registry_sets_fail_fast_mlflow_http_defaults`. Postgres:
`DRIFTWISE_TEST_POSTGRES_URL=… pytest tests/unit/api tests/integration/test_aggregations.py
tests/integration/test_api_serving.py` → 105 passed (incl. migration parity + downgrade). SQLite
`pytest -q` → 513 passed, 2 skipped (1 min 38 s). `ruff`, `ruff format --check`, `mypy` clean.
**Docs updated:** `docs/performance.md` (new), `backend/benchmarks/README.md` (new),
`backend/README.md` (setting, performance section).
**Next / caveats:** `/models` and `/overview` are dominated by MLflow round trips (one
`get_run` per version); RF inference (~9–10 ms) is sklearn per-tree overhead; the drift timeline
decodes full report JSON. Suggestions in `docs/performance.md` (version-list cache, ONNX or
fewer trees, a `feature_psi` column, keyset pagination).

### P6-03 — Cross-platform verification  (2026-12-20)
**What:** grepped the backend for string path joins, `os.path`, SQLite URL building, text I/O
without an encoding and CSV writing.

| Finding | Fix | Test |
|---|---|---|
| pandas writes CSVs with `os.linesep`, so datasets stored on Windows had CRLF and differed byte-wise from Linux (also the seeded sample upload). | `to_csv(..., encoding="utf-8", lineterminator="\n")`; reads pass `encoding="utf-8"` explicitly. | `test_stored_csv_files_use_lf_line_endings` (monkeypatches `os.linesep = "\r\n"`; fails on the old code) |
| `driftwise export-openapi` used `write_text` without `newline`, so on Windows the committed `docs/api/openapi.json` would be rewritten with CRLF. | `newline="\n"`. | `test_export_openapi_writes_utf8_with_lf` |
| SQLite URLs were assembled ad hoc with f-strings. | `config.sqlite_url(path)` (forward slashes from any `PurePath` flavour); used by `export-openapi`. | `test_sqlite_url_from_any_path_flavour` (Windows drive paths via `PureWindowsPath`, POSIX absolute/relative, checked with SQLAlchemy's `make_url`), `test_sqlite_url_accepts_strings` |
| `sqlite_path` with Windows URLs (forward slashes, backslashes, query string). | Already correct; documented. | `test_sqlite_path_keeps_windows_drive_letters` (3) |
| Tests read/wrote text without an encoding (`test_openapi_snapshot`, `test_cli`, `test_drift`, MLflow server log in `conftest`) — fails on Windows with a non-UTF-8 locale for non-ASCII content. | Explicit `encoding="utf-8"`. | suite |
| Verified fine: no `os.path`, all paths via `pathlib`; dataset paths stored relative with `/` (`as_posix`); generated file names contain no `:` or reserved device names; MLflow artifact roots via `Path.resolve().as_uri()`; Windows client paths in uploads (P6-01d); UTF-8 BOM uploads (P6-01d); `signal.SIGTERM` handler is valid on Windows. | — | — |

**Tests / dry run:** new tests failed before (collection error / CRLF), pass after. `ruff`,
`ruff format --check`, `mypy` clean; `pytest -q` → 523 passed, 2 skipped (1 min 53 s).
**Docs updated:** `backend/README.md` (*Windows notes*).
**Proposed text for the setup guide (docs workstream):** "On Windows use forward slashes in
SQLite URLs (`sqlite:///C:/Users/you/driftwise/app.db`); all files Driftwise writes are UTF-8
with LF line endings; uploaded CSVs from Excel ('CSV UTF-8', with BOM, CRLF) are accepted.
Set environment variables in PowerShell with `$env:DRIFTWISE_X = "value"`."
**Next / caveats:** not executed on a real Windows host in this container; behaviour is covered
by `PureWindowsPath`-based tests and by forcing `os.linesep`.

### Final — SPEC role matrix guard, SECURITY.md proposal, verification  (2026-12-20)
**What:** `test_every_route_enforces_the_spec_role` transcribes SPEC §7's minimum role for all
45 non-public operations, fails if an operation is added without a classification, and checks
viewer/editor/admin get `403` exactly below the minimum (all routes already matched the SPEC).
Status summary, findings overview, *chosen not to fix* and the proposed `SECURITY.md` wording
added to this file. Corrected the `/metrics` note: nginx proxies it publicly today (platform
action item).
**Verification (final tree):**
- `ruff check src tests benchmarks` / `ruff format --check` (129 files): clean
- `mypy`: no issues in 77 source files; `bandit -r src -q`: 0 issues
- `pytest -q --cov=driftwise` (SQLite): **524 passed, 2 skipped**, total coverage **97 %**
  (branch); touched modules 92–98 %.
- Postgres 16 (`hardening-pg`, `DRIFTWISE_TEST_POSTGRES_URL=postgresql+psycopg://postgres:pw@
  127.0.0.1:47823/postgres pytest tests/unit/api tests/integration`): **325 passed**, 0 skipped
  (migration parity, upgrade/downgrade incl. `0002`/`0003`, aggregates, closed loop).
- `pip-audit` (resolved env and new floors) clean; `npm audit --omit=dev` 0 vulnerabilities.
- Container `hardening-pg`, the floors venv and `/tmp/hardening-*` scratch dirs removed at the end.

## Proposed `SECURITY.md` wording (for workstream `platform`)

Replace/extend the *Security model* sections with:

> **Authentication and authorisation**
> * Passwords are hashed with **bcrypt** (cost 12). Sign-in answers the same, in the same time,
>   for an unknown e-mail and a wrong password, and after 5 failures for the same e-mail from the
>   same address within 5 minutes it answers `429` with `Retry-After`
>   (`DRIFTWISE_LOGIN_MAX_ATTEMPTS`, `DRIFTWISE_LOGIN_WINDOW_SECONDS`).
> * Access tokens are **HS256 JWTs** (other algorithms, including `none`, are rejected), valid
>   for `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES`. The role is read from the database on every
>   request, so demotion and deactivation apply immediately; **changing a password revokes every
>   token issued before**.
> * **API keys** are stored as SHA-256 digests (compared in constant time) with an 8-character
>   prefix, act with their owner's *current* role and stop working when revoked or when the owner
>   is disabled.
> * Every endpoint except `/healthz`, `/readyz`, `/metrics`, `/api/v1/system/info`, sign-in and
>   the API docs requires credentials (`/metrics` is meant for an internal Prometheus — do not
>   expose it publicly); an automated test enumerates all routes and checks each
>   one's minimum role against the specification.
>
> **Data handling**
> * Request bodies are limited while they stream (`DRIFTWISE_MAX_REQUEST_MB`, uploads
>   `DRIFTWISE_MAX_UPLOAD_MB`) and refused with `413` before anything is buffered. Uploads must be
>   CSV text (`.csv`/`.txt`, no binary, ≤ 1,000,000 rows, ≤ 500 columns), are validated against
>   the model schema and stored under generated names in `DRIFTWISE_DATA_DIR`.
> * API responses carry `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
>   `Referrer-Policy: no-referrer`, a deny-all Content-Security-Policy and `Cache-Control:
>   no-store`. CORS allows only `DRIFTWISE_CORS_ORIGINS`, without credentials.
> * Errors never include stack traces or internal messages; logs escape control characters so
>   user input cannot forge log lines.
>
> **Model artifacts.** MLflow and its artifact store are part of the trusted infrastructure but
> have no Driftwise authentication. Driftwise therefore loads models **only** in the skops format,
> refuses pickle and bundled code, and applies its own allow-list of types instead of the one
> stored in the artifact. Keep MLflow and MinIO on a private network anyway.
>
> **Operator responsibilities** (additions)
> * With `DRIFTWISE_ENVIRONMENT=production` the backend refuses to start with a missing, short
>   (< 32 characters), repetitive or placeholder `DRIFTWISE_SECRET_KEY` (including the compose
>   default), a missing/default/short admin password, or `DRIFTWISE_CORS_ORIGINS=*`.
> * Behind a reverse proxy set `FORWARDED_ALLOW_IPS` to the proxy's address so rate limiting sees
>   real client IPs. The limiter is per API process.
> * Dependencies are audited with `pip-audit` and `npm audit`; the declared minimum versions are
>   the first releases without known advisories. `bandit` reports no issues.

## Spec deviations
- `users.password_changed_at` (nullable) added to SPEC §6 `users`; `401 token_revoked` added to
  the error codes.
- Settings `LOGIN_MAX_ATTEMPTS` (5) and `LOGIN_WINDOW_SECONDS` (300); `POST /auth/login` may
  answer `429 rate_limited` with `Retry-After`.
- Setting `MAX_REQUEST_MB` (10); any endpoint may answer `413 payload_too_large`.
- Setting `MODEL_REFRESH_WAIT_SECONDS` (1.0); SPEC §8.2's "re-resolves the champion alias every
  `MODEL_CACHE_TTL_SECONDS`" now happens in the background when the lookup is slow.
- Migration `0003`: index `ix_predictions_label_at`; `ix_events_model_name` replaced by
  `ix_events_model_created (model_name, created_at)`.
- Production start-up additionally refuses weak/placeholder `SECRET_KEY`, short
  `ADMIN_PASSWORD` and `CORS_ORIGINS=*` (SPEC §4 only required the two secrets to be set).
