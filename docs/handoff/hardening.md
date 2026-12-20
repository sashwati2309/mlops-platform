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

## Spec deviations
- `users.password_changed_at` (nullable) added to SPEC §6 `users`; `401 token_revoked` added to
  the error codes.
