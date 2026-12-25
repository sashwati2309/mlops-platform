# Handoff log — workstream `fix-docs` (wave 3: docs consolidation)

Branch `wip/fix-docs`, based on the fully integrated product (`duet/05-docs-demo` @ `e3bf2f3`:
all wave-1 and wave-2 work). Owns `README.md`, `SECURITY.md`, `CHANGELOG.md`,
`docs/HANDOFF.md`, `docs/ROADMAP.md` (consolidation is this workstream's job in wave 3),
`docs/README.md`, the user-facing guides (`setup-guide`, `user-guide`, `use-cases`,
`architecture`, `testing`, `glossary`, `api`, `ml-core`) and `docs/showcase/`.

**Verification tools (not committed, in `/tmp/fix-docs-tools/`):**
- `check_links.py <root>` — every relative link, image (`![]()`, `<img src>`, `<source srcset>`),
  reference definition and `#anchor` in every Markdown file outside `node_modules`/`.git`, using
  GitHub's heading-slug rules and explicit `<a id>` anchors. Unlike the wave-2 version it has **no
  allow-list of expected-missing files**: every target must exist. Self-test on a crafted file
  reported all 5 planted breakages (missing anchor, image, `<img>`, `srcset`, linked file).
- `check-mermaid.mjs` — the wave-2 docs tool (`mermaid@11` `mermaid.parse` under jsdom).

---

### FD-01 — Demo asset is `docs/assets/demo.webp`  (2026-12-25)
**What:** The README hero now renders `docs/assets/demo.webp` in an `<img>` (GitHub renders
animated WebP), with alt text that describes what the tour actually shows (it was written for a
drift → retrain → recovery GIF that was never recorded). `docs/README.md` and `docs/testing.md`
name the WebP tour and how it is produced (`npm run demo:record`, see `docs/assets/README.md`).
`docs/showcase/linkedin-post.md` points at `demo.webp` and explains how to export the raw
recording (`frontend/test-results/demo-tour.webm`) as an MP4 for LinkedIn, which plays video
reliably but not animated WebP.
**Why:** Every `demo.gif` reference was a broken image: the e2e workstream kept the 2.3 MB WebP
and dropped the 17 MB GIF.
**Tests / dry run:** `grep -rn 'demo\.gif'` over the owned files → none left (only history in
`docs/handoff/docs.md`); `python3 /tmp/fix-docs-tools/check_links.py .` → 387 links checked in
46 files, **0 broken** (no expected-missing allow-list any more, so the README hero, `hero-dark.png`
and all 12 gallery screenshots are verified to exist). The ffmpeg command uses the recording path
from `frontend/e2e/demo-tour.spec.ts` and `outputDir` in `frontend/playwright.config.ts`.
**Docs updated:** `README.md`, `docs/README.md`, `docs/testing.md`, `docs/showcase/linkedin-post.md`.
**Next / caveats:** none.

### FD-02 — SECURITY.md matches the hardened code  (2026-12-25)
**What:** Rewrote the *Security model* of `SECURITY.md` from the wording proposed in
[`hardening.md`](hardening.md#proposed-securitymd-wording-for-workstream-platform), checking
each claim in the code: bcrypt cost 12 + SHA-256 pre-hash + dummy check for unknown e-mails
(`services/security.py`); login limiter 5 / 300 s → `429` + `Retry-After`
(`config.py`, `services/ratelimit.py`); HS256-only JWTs with required `exp`/`iat`/`sub` and
`password_changed_at` revocation (`security.decode_access_token`, `api/deps.py`,
`services/users.py`, migration `0002`); API keys as SHA-256 digests re-checked with
`hmac.compare_digest`, owner's current role; RBAC incl. editors managing their own API keys
(`api/routers/*`); the exact public routes (`PUBLIC_ROUTES` in
`tests/integration/test_security_auth.py`); streaming body limits (`BodySizeLimitMiddleware`,
`MAX_REQUEST_MB` 10, `MAX_UPLOAD_MB` 50 + 1); upload rules (`services/datasets.py`: extensions,
1,000,000 rows, 500 columns); API security headers and docs CSP (`SecurityHeadersMiddleware`);
CORS without credentials (`api/app.py`); skops allow-list loading (`core/registry.py`
`load_trusted_sklearn_model`, `SKOPS_TRUSTED_TYPES`); production refusals (`config.py`
`secret_key_problem`, admin password ≥ 8, no `*` CORS); non-root `USER` in the backend and
MLflow Dockerfiles plus `nginx-unprivileged`. Corrected three old claims: uploads were said to be
limited by `DRIFTWISE_MAX_UPLOAD_SIZE` (that is only nginx's cap; the API enforces
`MAX_UPLOAD_MB`), "all containers" run as non-root (only the Driftwise images are guaranteed),
and "user changes" are audited (only user creation is). New sections: *Model artifacts*,
*Known limitations* (token in `localStorage`, Swagger from jsDelivr, 1 s revocation granularity),
*Supply chain*. `/metrics` and `/readyz` are described in the intended wave-3 state (not proxied
by the web container — `fix-platform` is making that change — internal network only).
Updated the matching security table in `docs/architecture.md` §9 and one "MinIO" mention in
`docs/ml-core.md` §9.2.
**Why:** Wave 2 hardened the backend, but `SECURITY.md` still described the pre-hardening state.
**Tests / dry run:** every claim traced to the code paths above (grep/read, listed);
`python3 /tmp/fix-docs-tools/check_links.py .` → 391 links in 47 files, 0 broken (incl. the new
anchors `architecture.md#9-security-model`, `ml-core.md#92-logging-a-training-run`,
`hardening.md#proposed-securitymd-wording-for-workstream-platform`). No Mermaid block changed.
**Docs updated:** `SECURITY.md`, `docs/architecture.md`, `docs/ml-core.md`.
**Next / caveats:** if `fix-platform` keeps `/readyz` on the web port, drop "and `/readyz`" from
SECURITY.md's operator section and `architecture.md` §9 *Network*.
