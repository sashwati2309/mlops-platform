# Handoff log — workstream `hardening` (branch `wip/hardening`, wave 2)

Scope: roadmap Phase 6 — P6-01 security review (backend), P6-02 performance, P6-03
cross-platform notes. Commands run from `backend/` in the Python 3.12 venv
(`-e "backend[dev,postgres]"`) with `MLFLOW_DISABLE_AGENT_HINT=1`. Baseline before any change:
`pytest -q` → 411 passed, 2 skipped (1 min 58 s).

`SECURITY.md` is edited by workstream `platform` this wave; the wording this review proposes for
it is collected at the end of this file.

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

## Spec deviations
- `users.password_changed_at` (nullable) added to SPEC §6 `users`; `401 token_revoked` added to
  the error codes.
- Settings `LOGIN_MAX_ATTEMPTS` (5) and `LOGIN_WINDOW_SECONDS` (300); `POST /auth/login` may
  answer `429 rate_limited` with `Retry-After`.
- Setting `MAX_REQUEST_MB` (10); any endpoint may answer `413 payload_too_large`.
- Production start-up additionally refuses weak/placeholder `SECRET_KEY`, short
  `ADMIN_PASSWORD` and `CORS_ORIGINS=*` (SPEC §4 only required the two secrets to be set).
