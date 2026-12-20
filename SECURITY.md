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

Driftwise is a self-hosted control plane. The summary below describes what it protects and
what the operator is responsible for; the architecture guide has the details.

### Authentication and authorisation

* **Console users** sign in with e-mail and password. Passwords are hashed with **bcrypt**; the
  plaintext is never stored or logged.
* Successful sign-in returns a **JWT** (HS256) signed with `DRIFTWISE_SECRET_KEY` and valid for
  `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES` (default 12 h).
* **Machine clients** use **API keys** (`X-API-Key: dw_…`). A key is shown once at creation;
  only a hash and an 8-character prefix are stored. Keys can be revoked at any time and record
  when they were last used.
* **Role-based access control** on every endpoint: `viewer` (read), `editor` (read, train,
  promote, predict, label, upload, edit policies) and `admin` (everything, including users).
  Admins cannot delete themselves.
* Security-relevant actions (promotions, rollbacks, API key and user changes, policy updates)
  are written to the **activity log** with the acting user.

### Data handling

* Uploads are size-limited by the web container (`DRIFTWISE_MAX_UPLOAD_SIZE`) and validated
  against the model schema before they are stored under `DRIFTWISE_DATA_DIR`.
* Prediction requests and responses are stored in the application database for monitoring.
  Do not send personal data you are not allowed to retain, or put the database under your data
  retention policy.
* All containers run as **non-root** users; the web container sends a strict
  Content-Security-Policy, `X-Frame-Options: DENY`, `nosniff` and a restrictive
  `Referrer-Policy`.

### Operator responsibilities

> [!WARNING]
> The repository ships **development defaults** for every secret so that
> `docker compose up` works out of the box. They are public. Change them before the stack is
> reachable by anyone else.

* Set `DRIFTWISE_ENVIRONMENT=production` — the backend then refuses to start without an explicit
  `DRIFTWISE_SECRET_KEY` and `DRIFTWISE_ADMIN_PASSWORD`.
* Generate a strong `DRIFTWISE_SECRET_KEY` and change `DRIFTWISE_ADMIN_PASSWORD`,
  `POSTGRES_PASSWORD` and `DRIFTWISE_OBJECT_STORE_SECRET_KEY` **before the first start**.
* Serve the console over **HTTPS** (see `docs/deployment.md`, Caddy overlay included) and keep
  `DRIFTWISE_BIND_ADDRESS=127.0.0.1` so internal services are not exposed.
* **MLflow and the object storage console (RustFS) have no Driftwise authentication.** Keep them on private
  interfaces (SSH tunnel) or behind an authenticating proxy.
* Restrict `DRIFTWISE_CORS_ORIGINS` to the front-ends you actually run; never use `*`.
* Keep `/metrics` on the internal network or block it at the proxy.
* Back up the database and object store, and protect the backups like the live data.
* Apply updates: Dependabot keeps dependencies current in this repository; pull new releases
  regularly.

### Out of scope

* Vulnerabilities that require an attacker to already hold admin credentials or shell access to
  the host.
* Findings that only affect the development defaults listed above.
* Denial of service through unbounded load on a deployment without rate limiting at the proxy.
