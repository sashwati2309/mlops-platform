# Deployment guide

This guide takes Driftwise from `docker compose up` on a laptop to a single production
server with HTTPS, backups and upgrades. Every setting mentioned here is described in the
[configuration reference](configuration.md). For a cluster, see the [Kubernetes guide](kubernetes.md).

* [Architecture of the stack](#architecture-of-the-stack)
* [Sizing](#sizing)
* [Single VM with Docker Compose](#single-vm-with-docker-compose)
* [TLS with Caddy](#tls-with-caddy)
* [Client IP addresses behind proxies](#client-ip-addresses-behind-proxies)
* [Using published images](#using-published-images)
* [Backups and restore](#backups-and-restore)
* [Upgrading](#upgrading)
* [Monitoring and logs](#monitoring-and-logs)
* [Static demo](#static-demo)
* [Production checklist](#production-checklist)
* [Troubleshooting](#troubleshooting)
* [Legacy troubleshooting](#legacy-troubleshooting)

---

## Architecture of the stack

```mermaid
flowchart LR
  user([Browser / SDK]) -- HTTPS --> caddy[Caddy<br/>TLS, optional]
  caddy --> web[web<br/>nginx + console]
  web -- /api /healthz --> api[api<br/>FastAPI]
  prom([Prometheus / probes]) -. /metrics /readyz<br/>internal network .-> api
  api --> pg[(postgres<br/>driftwise + mlflow DBs)]
  worker[worker<br/>jobs + scheduler] --> pg
  api --> mlflow[mlflow<br/>tracking + registry]
  worker --> mlflow
  mlflow --> pg
  mlflow --> objectstore[(objectstore<br/>RustFS, S3 API)]
  init[objectstore-init<br/>one-shot] -. creates bucket .-> objectstore
```

| Service | Image | Published port | State |
|---|---|---|---|
| `web` | `driftwise/frontend` (nginx, UID 101) | `3000` | — |
| `api` | `driftwise/backend` (UID 10001) | `8000` | volume `driftwise-data` (datasets) |
| `worker` | `driftwise/backend` | — | volume `driftwise-data` |
| `mlflow` | `driftwise/mlflow` (UID 10002) | `5000` | in Postgres + the object store |
| `postgres` | `postgres:16-alpine` | — (internal) | volume `pgdata` |
| `objectstore` | `rustfs/rustfs:1.1.0` (UID 10001; any S3 server, see [object storage](configuration.md#object-storage)) | `9000` (S3), `9001` (console) | volume `objectstore-data` |
| `objectstore-init` | `driftwise/mlflow` | — | exits after creating the bucket |
| `seed`, `simulator` | `driftwise/backend` | — | only with `--profile demo` |

All published ports bind to `127.0.0.1` by default (`DRIFTWISE_BIND_ADDRESS`), so a fresh
install is never reachable from the network by accident. Startup order is enforced with
health checks: `postgres` and `objectstore` healthy → `objectstore-init` completed → `mlflow`
healthy → `api`/`worker`
→ `web`.

## Sizing

| Profile | vCPU | RAM | Disk | Notes |
|---|---|---|---|---|
| Laptop / demo | 2 | 4 GB free for Docker | 10 GB | Docker Desktop on Windows/macOS: give the VM at least 4 GB. |
| Small team (≤ 10 models, ≤ 50 req/s) | 2–4 | 8 GB | 40 GB SSD | One VM, everything in compose. |
| Larger | 4–8 | 16 GB | 100 GB+ SSD | Move Postgres and object storage to managed services (RDS/Cloud SQL, S3/GCS) and run several `api` replicas behind the proxy. |

Rough memory use at idle (measured with the demo running): api 280 MB, worker 290 MB (more
while training), simulator 230 MB, MLflow ≈ 700 MB (main process plus `MLFLOW_WORKERS`, default
2, at ≈ 230 MB each), Postgres 100 MB, RustFS 40–100 MB,
web 10 MB. Disk grows with prediction logs (Postgres) and model artifacts (object store).

### Reference numbers

Measured on a 4-vCPU / 15 GB Linux host (Docker Engine 29.10, Compose 5.8) with `make demo`:

| Measurement | Result |
|---|---|
| Image build, all images, warm layer cache | ≈ 65–80 s |
| Cold start to all services healthy, including the demo seed (`make demo` after `make clean`) | 63 s |
| Demo seed (2 models, 16 days of history, ≈ 10,000 predictions, 6 trainings) | 24–29 s |
| Restart with existing data (`make down`, `make up`) | 28 s |
| Single-row prediction through nginx, 100 sequential requests (p50 / p95) | 31 ms / 42 ms |
| — of which model serving inside the API (`latency_ms`, p50 / p95) | 13 ms / 18 ms |
| Images (uncompressed): backend / mlflow / frontend / RustFS / Postgres | 1.45 GB / 1.39 GB / 108 MB / 1.1 GB / 435 MB |

## Single VM with Docker Compose

Any Linux server with Docker Engine 24+ and the Compose plugin v2.24+ works (Ubuntu 24.04 LTS
is a good default).

1. **Install Docker** (official convenience script or your distribution's packages):

   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker "$USER"   # log out and in again
   docker compose version            # v2.24 or newer
   ```

2. **Get the code** and create your configuration:

   ```bash
   git clone https://github.com/sashwati2309/mlops-platform.git driftwise
   cd driftwise
   cp .env.example .env
   chmod 600 .env
   ```

3. **Edit `.env`** — at minimum:

   ```dotenv
   DRIFTWISE_ENVIRONMENT=production
   DRIFTWISE_SECRET_KEY=<python -c "import secrets; print(secrets.token_urlsafe(48))">
   DRIFTWISE_ADMIN_EMAIL=you@example.com
   DRIFTWISE_ADMIN_PASSWORD=<strong password>
   POSTGRES_PASSWORD=<strong, URL-safe>
   DRIFTWISE_OBJECT_STORE_SECRET_KEY=<strong, ≥ 8 chars>
   ```

   Postgres reads its password **only when its volume is created**, so set it before the
   first `up`. (RustFS reads its credentials on every start; changing them later only needs
   `docker compose up -d`.)

4. **Start** and wait until everything is healthy:

   ```bash
   docker compose up -d --build --wait
   docker compose ps
   ./scripts/smoke.sh            # health, login, models, prediction
   ```

5. **Expose it** through a TLS reverse proxy (next section). Do not change
   `DRIFTWISE_BIND_ADDRESS` to `0.0.0.0` on a public server.

The stack restarts automatically after a reboot (`restart: unless-stopped`) as long as the
Docker service is enabled (`sudo systemctl enable docker`).

## TLS with Caddy

[Caddy](https://caddyserver.com/) obtains and renews certificates automatically. The repository
ships a ready overlay: [`docker/caddy/compose.caddy.yml`](../docker/caddy/compose.caddy.yml) and
[`docker/caddy/Caddyfile`](../docker/caddy/Caddyfile).

1. Point a DNS record (e.g. `driftwise.example.com`) at the server and open ports 80 and 443.
2. Add to `.env`:

   ```dotenv
   DRIFTWISE_DOMAIN=driftwise.example.com
   DRIFTWISE_ACME_EMAIL=ops@example.com
   ```

3. Start the stack with the overlay:

   ```bash
   docker compose -f docker-compose.yml -f docker/caddy/compose.caddy.yml up -d --wait
   ./scripts/smoke.sh --base-url https://driftwise.example.com
   ```

To avoid typing both files every time, put them in `.env`:
`COMPOSE_FILE=docker-compose.yml:docker/caddy/compose.caddy.yml` (use `;` as the separator on
Windows).

The Caddyfile adds HSTS, compression and removes the `Server` header; the web container adds
the CSP and the other security headers and keeps `/readyz` and `/metrics` off the public port.
The Caddyfile also contains a commented-out block to publish the MLflow UI behind basic auth.

> [!IMPORTANT]
> MLflow and the object storage console have **no Driftwise authentication**. Keep their ports bound to
> `127.0.0.1` and reach them through an SSH tunnel:
> `ssh -L 5000:localhost:5000 -L 9001:localhost:9001 you@server`, or publish them only
> behind Caddy's `basic_auth`.

**Other proxies.** Anything that forwards to `127.0.0.1:3000` works (nginx, Traefik, a cloud
load balancer). Forward `X-Forwarded-For` and `X-Forwarded-Proto`, allow request bodies of at
least `DRIFTWISE_MAX_UPLOAD_MB` + 1 MB (51 MB by default), and set read timeouts of 300 s. Make
it *replace* `X-Forwarded-For` with the client address (most do by default) and list its address
in `DRIFTWISE_TRUSTED_PROXIES` (next section).

**Streamed answers.** The [assistant](user-guide.md#assistant) answers with Server-Sent Events
(`text/event-stream`). The API sends `X-Accel-Buffering: no` and `Cache-Control: no-store,
no-transform`, so the bundled nginx passes each event on at once (it does not compress that type
either). A proxy of your own must not buffer or compress these responses: in nginx that header is
enough; elsewhere turn off response buffering for `/api/v1/assistant/` and keep read timeouts at
least as long as `DRIFTWISE_AI_TIMEOUT_SECONDS` times the steps of an answer (300 s is plenty).
Without that, answers still arrive, but all at once at the end.

## Client IP addresses behind proxies

The login rate limiter (`LOGIN_MAX_ATTEMPTS` failures per e-mail **and client IP** within
`LOGIN_WINDOW_SECONDS`) needs the real client address, not the address of the proxy in front of
the API. The chain is configured so that each hop trusts only the hop in front of it:

| Hop | Trusts `X-Forwarded-For` from | Setting (default) |
|---|---|---|
| Caddy (overlay) | nobody: it *replaces* the header with the TCP peer | Caddy's default `trusted_proxies` (none) |
| `web` (nginx) | proxies in front of it only | `DRIFTWISE_TRUSTED_PROXIES` (empty; the Caddy overlay sets `172.16.0.0/12,192.168.0.0/16,10.0.0.0/8`) |
| `api` (uvicorn `--proxy-headers`) | the `web` container | `DRIFTWISE_FORWARDED_ALLOW_IPS` → uvicorn `FORWARDED_ALLOW_IPS` (`172.16.0.0/12,192.168.0.0/16,10.0.0.0/8`) |

nginx determines the client (the TCP peer, or with trusted proxies the right-most untrusted
`X-Forwarded-For` entry via `real_ip`) and sends the API **exactly that one address** in
`X-Forwarded-For` and `X-Real-IP` — it overwrites whatever the client sent, so a client cannot
pick its own rate-limit key. uvicorn then uses that address for `request.client`.

**Why private ranges and not `*`.** Docker assigns compose networks from `172.17–31.x`,
`192.168.x` (and `10.x` on some setups), and the `web` container's address changes between runs,
so the API cannot name it exactly. Trusting the private ranges covers it while a **public**
client that reaches the API port directly is never trusted. `*` would let anyone who can reach
`:8000` choose their address. Two caveats, both only relevant when you widen exposure:

* With the default `DRIFTWISE_BIND_ADDRESS=127.0.0.1`, only processes on the host reach `:8000`
  (they arrive from the Docker gateway, a private address, and could set the header). Fine for a
  single server.
* If you publish the API port to a LAN (`0.0.0.0`), narrow `DRIFTWISE_FORWARDED_ALLOW_IPS` to the
  compose network's subnet: `docker network inspect <project>_default -f '{{(index .IPAM.Config 0).Subnet}}'`
  (pin it with a fixed `ipam` subnet in `docker-compose.override.yml` if it must stay stable).
  The same applies to `DRIFTWISE_TRUSTED_PROXIES` when `:3000` is reachable from a LAN.

Running the API without nginx (`driftwise api`) trusts only `127.0.0.1`
(`--forwarded-allow-ips`, env `FORWARDED_ALLOW_IPS`).

## Optional JupyterLab workspace

The compose profile `notebooks` ([user guide](user-guide.md#notebooks)) runs JupyterLab, which
executes any code its users type. It is built to stay private:

* It binds to `DRIFTWISE_NOTEBOOK_BIND_ADDRESS` (`127.0.0.1`), not to `DRIFTWISE_BIND_ADDRESS`.
  Publishing the console does not publish it.
* It never starts without a token or password (`docker/notebooks/start.py`); with neither set, every
  start gets a new random token. JupyterLab's own host check stays on, and
  `DRIFTWISE_NOTEBOOK_HOSTNAMES` lists extra names it may be reached under.
* The container holds no database password, storage key or signing secret. It reaches Driftwise
  through the API with an API key, so roles, access levels and the audit log apply, and MLflow through
  its server. It runs as an unprivileged user with all capabilities dropped.
* The console only links to it, in a new tab, and never shares its sign-in.
  `DRIFTWISE_NOTEBOOK_URL` may not contain a token, password or query.

What it can still do: anyone with its token can run code inside the compose network, call the API
with the keys they paste, and write runs (and, with the MLflow client, registry entries) to MLflow,
which has no authentication. Give access only to people you would also give an editor role and the
MLflow UI.

To reach it from other computers, keep it on `127.0.0.1` and put a TLS proxy with its own
authentication in front (for example a second Caddy site with `basic_auth` or an SSO proxy), set
`DRIFTWISE_NOTEBOOK_PASSWORD` or a long `DRIFTWISE_NOTEBOOK_TOKEN`, and add the public host name to
`DRIFTWISE_NOTEBOOK_HOSTNAMES`. The proxy must pass WebSocket connections (`/api/kernels/...`). Then
set `DRIFTWISE_NOTEBOOK_URL` to the public address.

## Using published images

Tagged releases publish images to GitHub Container Registry
(see [`.github/workflows/release.yml`](../.github/workflows/release.yml)):

```text
ghcr.io/sashwati2309/mlops-platform/backend:<version>
ghcr.io/sashwati2309/mlops-platform/frontend:<version>
ghcr.io/sashwati2309/mlops-platform/mlflow:<version>
```

To run them instead of building on the server:

```dotenv
DRIFTWISE_IMAGE_PREFIX=ghcr.io/sashwati2309/mlops-platform
DRIFTWISE_IMAGE_TAG=1.0.0
```

```bash
docker compose pull
docker compose up -d --no-build --wait
```

## Backups and restore

State lives in three named volumes (prefixed with the compose project name, `driftwise_` by
default):

| Volume | Contents | How to back up |
|---|---|---|
| `driftwise_pgdata` | Users, models, predictions, jobs, drift reports, events **and** MLflow metadata | `pg_dumpall` (consistent while running) |
| `driftwise_objectstore-data` | MLflow artifacts: model files, confusion matrices, schemas | archive the volume (or mirror the bucket with any S3 client) |
| `driftwise_driftwise-data` | Uploaded datasets and reference CSVs | archive the volume |

Back up the database and both volumes together so MLflow metadata and artifacts match.

```bash
#!/usr/bin/env bash
# backup.sh — run from the repository directory, e.g. nightly from cron.
set -euo pipefail
stamp=$(date +%Y%m%d-%H%M%S); dest=backups/$stamp; mkdir -p "$dest"

docker compose exec -T postgres pg_dumpall -U "${POSTGRES_USER:-driftwise}" | gzip > "$dest/postgres.sql.gz"
for vol in objectstore-data driftwise-data; do
  docker run --rm -v "driftwise_${vol}:/v:ro" -v "$PWD/$dest:/out" alpine \
    tar -czf "/out/${vol}.tar.gz" -C /v .
done
echo "backup written to $dest"
```

Copy `backups/` off the server (object storage, another host). Keep `.env` in your password
manager — without `DRIFTWISE_SECRET_KEY` existing logins are invalidated (harmless), without
the database passwords you cannot open the data.

**Restore** onto an empty stack (this replaces all current data):

```bash
docker compose down -v                           # remove containers and volumes
docker compose create                            # recreate containers and empty volumes
docker compose up -d postgres --wait
gunzip -c backups/<stamp>/postgres.sql.gz | docker compose exec -T postgres psql -U driftwise -d postgres
for vol in objectstore-data driftwise-data; do
  docker run --rm -v "driftwise_${vol}:/v" -v "$PWD/backups/<stamp>:/in:ro" alpine \
    tar -xzf "/in/${vol}.tar.gz" -C /v
done
docker compose up -d --wait
./scripts/smoke.sh
```

`pg_dumpall` output recreates both the `driftwise` and `mlflow` databases; errors such as
"role already exists" on a non-empty server are expected and harmless.

## Upgrading

1. Read [`CHANGELOG.md`](../CHANGELOG.md) for breaking changes.
2. Take a backup (above).
3. Update and restart:

   ```bash
   git fetch --tags && git checkout v1.1.0        # or: set DRIFTWISE_IMAGE_TAG=1.1.0
   docker compose build --pull                     # or: docker compose pull
   docker compose up -d --wait
   ./scripts/smoke.sh
   ```

   The backend applies its database migrations when it starts; MLflow upgrades its own
   schema in the `mlflow` database the same way.
4. **Rollback:** check out the previous tag (or image tag), restore the backup taken in step 2,
   and `docker compose up -d`. Restoring is required if the new version migrated the database.
   Without a backup, step the database back *before* you check out the older version. The older
   version's number is in the table in [`STATUS.md`](STATUS.md#branches):

   ```bash
   docker compose stop api worker
   docker compose run --rm api migrate --to 0006 --yes
   ```

   Data that only the newer version knows, such as saved feature switches, is deleted.

Base images (`postgres:16-alpine`, `rustfs/rustfs:1.1.0`) are pinned by tag; `docker compose pull` picks up their
patch releases. Major Postgres upgrades (16 → 17) need a dump and restore.

## Monitoring and logs

* **What is public.** The web port (`3000`, or Caddy in front of it) serves the console,
  `/api/…` and the liveness probe `/healthz`. `/readyz` and `/metrics` answer **`404`** there on
  purpose: readiness tells an outsider which dependency is down, and the metrics expose model
  names and traffic volumes without authentication.
* **Health:** `GET /healthz` (liveness, public), `GET /readyz` (database and MLflow; internal
  only), `GET /api/v1/system/health` (adds the worker heartbeat; needs a login, works through the
  public URL — `scripts/smoke.sh` uses it), and the console's *Settings → System* page. Docker's
  own health check probes `http://127.0.0.1:8000/healthz` inside the `api` container;
  `docker compose ps` shows the result.
* **Metrics:** `GET /metrics` on the API container exposes Prometheus metrics (requests, latency,
  predictions, drift share, jobs). Scrape it one of these ways:
  * **On the compose network (recommended):** run Prometheus as another service of the stack (or
    attach it to the stack's network, `<project>_default`) and scrape `api:8000`:

    ```yaml
    # prometheus.yml
    scrape_configs:
      - job_name: driftwise
        metrics_path: /metrics
        static_configs:
          - targets: ["api:8000"]
    ```

  * **From the host:** the API port is published on `127.0.0.1:${DRIFTWISE_API_PORT:-8000}`, so a
    Prometheus or agent on the same machine scrapes `http://127.0.0.1:8000/metrics`, and
    `curl -fsS http://127.0.0.1:8000/readyz` is a host-side readiness check.
  * **From another machine:** do not bind the API port to `0.0.0.0` for this; keep
    `DRIFTWISE_BIND_ADDRESS=127.0.0.1` and use an SSH tunnel, a VPN, or an agent on the host that
    pushes the metrics (e.g. Grafana Agent / Alloy `remote_write`).
* **Logs:** JSON lines by default (`DRIFTWISE_LOG_JSON=true`), rotated by Docker at 3 × 10 MB per
  container. `docker compose logs -f api worker` or ship them with any Docker log driver.

## Static demo

The console can run with no backend at all: `npm run build:demo` bakes in the mock API and its
demo data, and every visitor gets their own copy in the browser. Nothing is stored on a server and
no secrets are involved, so any static file host will do.

```bash
cd frontend
npm ci
VITE_BASE=/driftwise/ npm run build:demo     # leave VITE_BASE out when the site has its own domain
```

Upload the contents of `dist/`. Set `VITE_BASE` to the path the site is served from, with a slash
at both ends (for a GitHub Pages project site that is `/<repository>/`).

* **HTTPS is required**, because browsers run the mock API's service worker only on HTTPS (and on
  `localhost`).
* **Deep links** work without rewrite rules: the build adds a `404.html` that opens the console on
  the requested page. Hosts with an SPA fallback can use `index.html` instead.
* On GitHub Pages, publish from a workflow or a branch as usual; the build includes `.nojekyll`.
* As a container: `docker build -f docker/frontend.Dockerfile --build-arg BUILD_MODE=demo .`

`npm run test:static` builds the demo for a sub-path, serves it the way GitHub Pages does and
checks sign-in, navigation, deep links, reloads and icons. CI runs it too. Nothing in this
repository publishes the demo.

## Production checklist

- [ ] `DRIFTWISE_ENVIRONMENT=production`
- [ ] New `DRIFTWISE_SECRET_KEY`, admin, Postgres and object store passwords (before the first start)
- [ ] `.env` is `chmod 600` and not committed (it is in `.gitignore`)
- [ ] `DRIFTWISE_BIND_ADDRESS=127.0.0.1`, HTTPS proxy in front, only ports 80/443 open (`ufw allow 80,443/tcp`)
- [ ] MLflow and the object storage console not publicly reachable without authentication
- [ ] `notebooks` profile not used, or JupyterLab on `127.0.0.1` behind an authenticating TLS proxy ([details](#optional-jupyterlab-workspace))
- [ ] `DRIFTWISE_DEMO_MODE=false`, `demo` profile not used
- [ ] Images pinned (`DRIFTWISE_IMAGE_TAG`; `DRIFTWISE_OBJECT_STORE_IMAGE` on a release tag, never `latest`)
- [ ] Nightly backups copied off the server, and a restore tested once
- [ ] `/metrics` scraped from the compose network or `127.0.0.1:8000` (the public port answers `404`)
- [ ] `scripts/smoke.sh --base-url https://<domain>` passes

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Bind for 127.0.0.1:3000 failed: port is already allocated` | Another program uses the port. Set `DRIFTWISE_WEB_PORT` (or the other `*_PORT` variables) in `.env`. |
| `objectstore` stays `unhealthy` | `docker compose logs objectstore`. With a non-RustFS image the default probe (`curl … /health/ready`) may not exist in that image: set `DRIFTWISE_OBJECT_STORE_HEALTHCHECK` to a command that image supports (MinIO: `mc ready local`). |
| `objectstore-init` exits with `giving up after … attempts` | The S3 endpoint was not reachable within 120 s, or the credentials are wrong. Check `DRIFTWISE_OBJECT_STORE_ENDPOINT` and `docker compose logs objectstore objectstore-init`. |
| Object storage console shows `403` | Open `/rustfs/console/` (the RustFS console is not served at `/`), e.g. `http://localhost:9001/rustfs/console/`, and sign in with the object store access and secret keys. |
| `mlflow` keeps restarting with `database "mlflow" does not exist` | The `pgdata` volume was created before `docker/postgres/init.sql` existed. Run `docker compose exec postgres psql -U driftwise -c 'CREATE DATABASE mlflow'`, then `docker compose restart mlflow`. |
| API logs `403 … Invalid Host header` from MLflow | `MLFLOW_ALLOWED_HOSTS` no longer contains `mlflow` / `mlflow:*`. Restore the default list and add your hostnames to it. |
| `password authentication failed for user "driftwise"` after editing `.env` | Postgres keeps the password from the first start. Change it inside Postgres (`ALTER USER driftwise PASSWORD '…'`) or, for throwaway data, `docker compose down -v`. |
| Console shows "API unreachable" / `502` on `/api` | The API is still starting or crashed: `docker compose ps`, `docker compose logs api`. nginx recovers by itself once the API is back. |
| Uploads fail with `file_too_large` or `413` | Raise `DRIFTWISE_MAX_UPLOAD_MB` (default 50); the API enforces it and nginx follows it (+ 1 MB). An HTML `413 Request Entity Too Large` comes from a proxy: remove an explicit `DRIFTWISE_MAX_UPLOAD_SIZE` that is too small, and raise the limit in any proxy in front. |
| Builds fail with `certificate verify failed` behind a corporate proxy | Pass the proxy CA as a build secret: `docker build --secret id=extra_ca,src=corp-ca.pem …` (see [configuration](configuration.md#8-image-build-options)). |
| Windows: `exec /usr/local/bin/…: no such file or directory` or `\r` errors | A shell script was checked out with CRLF line endings. The repository's `.gitattributes` forces LF for everything except `*.ps1`; run `git add --renormalize .` or re-clone. |
| Docker Desktop is slow or containers are killed | Give Docker Desktop at least 4 GB RAM (Settings → Resources) and keep the repository inside the WSL 2 filesystem on Windows for faster bind mounts. |

## Legacy troubleshooting

The pre-1.0 version of this project (a set of scripts plus a hand-written compose file) needed
two manual steps on Windows that are now automated. They are kept here for anyone running an
old checkout.

**1. Loading `.env` into PowerShell before running scripts.** The old training scripts read
MinIO and MLflow settings from process environment variables, so `.env` had to be imported
into the PowerShell session by hand:

```powershell
Get-Content .env | ForEach-Object {
  if ($_ -match "(.+?)=(.+)") {
    [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
  }
}
```

*Now:* `docker compose` reads `.env` itself, every service gets its settings from
`docker-compose.yml`, and nothing has to be exported. `.\scripts\dev.ps1` handles the no-Docker
dev mode.

**2. Creating the `mlflow-artifacts` bucket manually.** MLflow could not store artifacts until
someone opened the MinIO console (port 9001) and created a bucket named `mlflow-artifacts`
after every fresh start.

*Now:* the one-shot `objectstore-init` service creates the bucket idempotently before MLflow
starts (`docker compose logs objectstore-init` shows `created bucket` or `already exists`).

**3. Host-specific paths.** The old compose file mounted `D:/project/mlops-platform/minio-data`
and `./mlflow`, which only worked on one machine. *Now:* all state lives in named Docker volumes
(`pgdata`, `objectstore-data`, `driftwise-data`) that work on every OS. (MinIO itself was
replaced by RustFS as the default object store in 1.0; see
[ADR 0005](adr/0005-postgres-and-minio.md#update-2026-12-20-rustfs-replaces-minio).)
