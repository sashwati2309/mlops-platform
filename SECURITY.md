# Security policy

## Reporting a vulnerability

**Please do not open a public issue for security problems.**

Report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/sashwati2309/mlops-platform/security/advisories/new)
(*Security* tab → *Report a vulnerability*). Include:

* the affected component (API, web console, worker, Docker setup, …) and version or commit,
* steps to reproduce or a proof of concept,
* the impact you expect (data exposure, privilege escalation, denial of service, …).

What to expect:

| Step | Target |
|---|---|
| Acknowledgement | within 3 working days |
| First assessment and severity | within 7 days |
| Fix or mitigation for high/critical issues | as fast as possible, usually within 30 days |
| Public advisory and credit (if you want it) | after a fix is released |

Please give us a reasonable chance to fix the issue before disclosing it, and do not access
data that is not yours, degrade the service for others, or run automated scanners against
deployments you do not own.

## Supported versions

| Version | Supported |
|---|---|
| 1.x (latest minor) | ✅ security fixes |
| < 1.0 (legacy scripts) | ❌ |

## Security model

Driftwise is a self-hosted control plane. This section describes what the application protects
and what the operator is responsible for. The [architecture guide](docs/architecture.md#9-security-model)
has the details, and the [hardening review](docs/handoff/hardening.md) lists every finding with
the test that covers it.

### Authentication and authorisation

* **Passwords** are hashed with **bcrypt** (cost 12; passwords longer than bcrypt's 72-byte
  limit are pre-hashed with SHA-256). The plaintext is never stored or logged. Sign-in answers the
  same, in the same time, for an unknown e-mail and a wrong password (a dummy bcrypt check runs
  for unknown e-mails).
* **Login rate limiting:** after 5 failed sign-ins for the same e-mail from the same client
  address within 5 minutes, `POST /api/v1/auth/login` answers `429 rate_limited` with a
  `Retry-After` header (`DRIFTWISE_LOGIN_MAX_ATTEMPTS`, `DRIFTWISE_LOGIN_WINDOW_SECONDS`; `0`
  attempts disables it). A successful sign-in resets the count.
* **Access tokens** are **HS256 JWTs** signed with `DRIFTWISE_SECRET_KEY` and valid for
  `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES` (default 12 h). Only HS256 is accepted (`none` and
  other algorithms are rejected), and `exp`, `iat` and `sub` are required. The role is read from
  the database on every request, so demotion and deactivation apply immediately. **Changing a
  password revokes every token issued before** (`users.password_changed_at`; older tokens get
  `401 token_revoked`).
* **API keys** (`X-API-Key: dw_…`) are shown once at creation. Only their **SHA-256 digest**
  (re-checked in constant time) and an 8-character display prefix are stored. A key acts with
  its owner's *current* role, records when it was last used, and stops working when it is revoked
  or its owner is disabled. A password change does not revoke API keys; revoke them explicitly.
* **Role-based access control** on every endpoint: `viewer` (read), `editor` (also train,
  promote, roll back, predict, label, upload, edit policies, manage own API keys) and `admin`
  (everything, including users). Nobody can delete or deactivate themselves, and the last active
  admin cannot be demoted, deactivated or deleted.
* **Public endpoints** are only `/healthz`, `/readyz`, `/metrics`, `GET /api/v1/system/info`,
  `POST /api/v1/auth/login` and the API docs (`/api/docs`, `/api/redoc`,
  `/api/v1/openapi.json`). An automated test enumerates every route of the OpenAPI document,
  fails if a new route answers without credentials, and checks each route's minimum role against
  the specification.
* Lifecycle and security-relevant actions (training, promotions, rollbacks, rejections, drift,
  policy changes, dataset uploads, user creation, API key creation and revocation) are written to
  the **activity log** with the acting user.

### Data handling

* **Request bodies are limited while they stream** (`DRIFTWISE_MAX_REQUEST_MB`, default 10;
  uploads `DRIFTWISE_MAX_UPLOAD_MB`, default 50, plus 1 MB) and refused with
  `413 payload_too_large` before anything is buffered.
* **Uploads** must be CSV text (`.csv`, `.txt` or no extension; no binary content; at most
  1,000,000 rows and 500 columns), are validated against the model schema, and are stored under
  generated names in `DRIFTWISE_DATA_DIR` — a client-supplied path never reaches the file system.
* **Predictions** copy only the model's schema features out of the request and refuse non-finite
  values (`NaN`, `Infinity`) with `422 schema_error`.
* Prediction requests and responses are stored in the application database for monitoring.
  Do not send personal data you are not allowed to retain, or put the database under your data
  retention policy.
* **API responses** carry `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy: same-origin`, a deny-all
  Content-Security-Policy (the API docs pages get one that lets them render) and, under
  `/api/v1`, `Cache-Control: no-store`. **CORS** allows only `DRIFTWISE_CORS_ORIGINS`, without
  credentials.
* The **web container** sends a strict Content-Security-Policy, `X-Frame-Options: DENY`,
  `nosniff`, `Referrer-Policy`, `Permissions-Policy` and `Cross-Origin-Opener-Policy` on every
  page.
* **Errors** never include stack traces or internal messages (`500 internal_error`). Client
  request ids are accepted only in a safe format, and text logs escape control characters, so
  user input cannot forge log lines.
* The Driftwise images (backend, MLflow, web) run as **non-root** users.

### Model artifacts

MLflow and its artifact store (RustFS by default) are trusted infrastructure, but they have **no
Driftwise authentication**: anyone who can write to them could plant a model. Driftwise therefore
loads models **only** in the [skops](https://skops.readthedocs.io/) format, refuses pickle and
bundled code, checks that the artifact stays inside the model directory, and applies **its own
allow-list** of types instead of the one stored in the artifact (`500 untrusted_model`
otherwise, with the reason logged). Keep MLflow and the object store on a private network anyway.

### Operator responsibilities

> [!WARNING]
> The repository ships **development defaults** for every secret so that
> `docker compose up` works out of the box. They are public. Change them before the stack is
> reachable by anyone else.

* Set `DRIFTWISE_ENVIRONMENT=production`. The backend then refuses to start with a missing,
  short (< 32 characters), repetitive or placeholder `DRIFTWISE_SECRET_KEY` (including the
  compose default), a missing, default or short (< 8 characters) `DRIFTWISE_ADMIN_PASSWORD`, or
  `DRIFTWISE_CORS_ORIGINS=*`.
* Generate a strong `DRIFTWISE_SECRET_KEY` (for example `python -c "import secrets;
  print(secrets.token_urlsafe(48))"`) and change `DRIFTWISE_ADMIN_PASSWORD`, `POSTGRES_PASSWORD`
  and `DRIFTWISE_OBJECT_STORE_SECRET_KEY` **before the first start**.
* Serve the console over **HTTPS** (see [the deployment guide](docs/deployment.md); a Caddy
  overlay is included — HSTS belongs on that TLS-terminating proxy) and keep
  `DRIFTWISE_BIND_ADDRESS=127.0.0.1` so internal services are not exposed.
* **MLflow and the object store (RustFS, or MinIO/S3) have no Driftwise authentication by
  design.** Keep them on private interfaces (an SSH tunnel for their UIs) or behind an
  authenticating proxy.
* **`/metrics` and `/readyz` are for the internal network only.** The web container on port 3000
  does not proxy them; Prometheus and orchestrators should reach the API directly on the compose
  network (`api:8000`), whose host port is bound to `127.0.0.1` by default. They expose model
  names and counters, no credentials.
* Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` (uvicorn) to the proxy's address so login
  rate limiting sees real client addresses. The limiter is per API process, so the effective
  limit is multiplied by the number of API workers.
* Restrict `DRIFTWISE_CORS_ORIGINS` to the front-ends you actually run.
* Back up the database and object store, and protect the backups like the live data.
* Apply updates: Dependabot keeps dependencies current in this repository; pull new releases
  regularly.

### Known limitations

* The console keeps its access token in `localStorage`. A cross-site scripting bug could read
  it; this is mitigated by the web container's strict CSP and the token's expiry and revocation
  on password change. Moving to an `HttpOnly` cookie would need CSRF protection.
* The API docs pages (Swagger UI, ReDoc) load their scripts from the jsDelivr CDN.
* Token revocation has one-second resolution: a token issued in the same second as a password
  change survives until it expires.

### Supply chain

At release, `pip-audit` (resolved environment and the declared minimum versions) and
`npm audit` reported no known vulnerabilities, and `bandit -r backend/src` reported no issues
(three annotated, justified exceptions). The declared minimum versions in
`backend/pyproject.toml` are the first releases without known advisories.

### Out of scope

* Vulnerabilities that require an attacker to already hold admin credentials or shell access to
  the host.
* Findings that only affect the development defaults listed above.
* Denial of service through unbounded load on a deployment without rate limiting at the proxy.
