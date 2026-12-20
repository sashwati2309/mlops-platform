# Deployment guide

This guide takes Driftwise from `docker compose up` on a laptop to a single production
server with HTTPS, backups and upgrades. Every setting mentioned here is described in the
[configuration reference](configuration.md).

* [Architecture of the stack](#architecture-of-the-stack)
* [Sizing](#sizing)
* [Single VM with Docker Compose](#single-vm-with-docker-compose)
* [TLS with Caddy](#tls-with-caddy)
* [Using published images](#using-published-images)
* [Backups and restore](#backups-and-restore)
* [Upgrading](#upgrading)
* [Monitoring and logs](#monitoring-and-logs)
* [Production checklist](#production-checklist)
* [Troubleshooting](#troubleshooting)
* [Legacy troubleshooting](#legacy-troubleshooting)

---

## Architecture of the stack

```mermaid
flowchart LR
  user([Browser / SDK]) -- HTTPS --> caddy[Caddy<br/>TLS, optional]
  caddy --> web[web<br/>nginx + console]
  web -- /api /healthz /readyz /metrics --> api[api<br/>FastAPI]
  api --> pg[(postgres<br/>driftwise + mlflow DBs)]
  worker[worker<br/>jobs + scheduler] --> pg
  api --> mlflow[mlflow<br/>tracking + registry]
  worker --> mlflow
  mlflow --> pg
  mlflow --> minio[(minio<br/>artifacts)]
  init[minio-init<br/>one-shot] -. creates bucket .-> minio
```

| Service | Image | Published port | State |
|---|---|---|---|
| `web` | `driftwise/frontend` (nginx, UID 101) | `3000` | — |
| `api` | `driftwise/backend` (UID 10001) | `8000` | volume `driftwise-data` (datasets) |
| `worker` | `driftwise/backend` | — | volume `driftwise-data` |
| `mlflow` | `driftwise/mlflow` (UID 10002) | `5000` | in Postgres + MinIO |
| `postgres` | `postgres:16-alpine` | — (internal) | volume `pgdata` |
| `minio` | `quay.io/minio/minio` | `9000`, `9001` | volume `minio-data` |
| `minio-init` | `driftwise/mlflow` | — | exits after creating the bucket |
| `seed`, `simulator` | `driftwise/backend` | — | only with `--profile demo` |

All published ports bind to `127.0.0.1` by default (`DRIFTWISE_BIND_ADDRESS`), so a fresh
install is never reachable from the network by accident. Startup order is enforced with
health checks: `postgres` healthy → `minio-init` completed → `mlflow` healthy → `api`/`worker`
→ `web`.

## Sizing

| Profile | vCPU | RAM | Disk | Notes |
|---|---|---|---|---|
| Laptop / demo | 2 | 4 GB free for Docker | 10 GB | Docker Desktop on Windows/macOS: give the VM at least 4 GB. |
| Small team (≤ 10 models, ≤ 50 req/s) | 2–4 | 8 GB | 40 GB SSD | One VM, everything in compose. |
| Larger | 4–8 | 16 GB | 100 GB+ SSD | Move Postgres and object storage to managed services (RDS/Cloud SQL, S3/GCS) and run several `api` replicas behind the proxy. |

Rough memory use at idle: api 250–400 MB, worker 250–400 MB (more while training), MLflow
≈ 200 MB per worker process (`MLFLOW_WORKERS`, default 2), Postgres 100 MB, MinIO 150 MB,
web 10 MB. Disk grows with prediction logs (Postgres) and model artifacts (MinIO).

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
   MINIO_ROOT_PASSWORD=<strong, ≥ 8 chars>
   DRIFTWISE_MINIO_IMAGE=quay.io/minio/minio:<RELEASE tag>
   ```

   Postgres and MinIO read their passwords **only when their volumes are created**, so set
   them before the first `up`.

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
the CSP and the other security headers. It also contains commented-out blocks to hide
`/metrics` from the internet and to publish the MLflow UI behind basic auth.

> [!IMPORTANT]
> MLflow and the MinIO console have **no Driftwise authentication**. Keep their ports bound to
> `127.0.0.1` and reach them through an SSH tunnel:
> `ssh -L 5000:localhost:5000 -L 9001:localhost:9001 you@server`, or publish them only
> behind Caddy's `basic_auth`.

**Other proxies.** Anything that forwards to `127.0.0.1:3000` works (nginx, Traefik, a cloud
load balancer). Forward `X-Forwarded-For` and `X-Forwarded-Proto`, allow request bodies of at
least `DRIFTWISE_MAX_UPLOAD_SIZE`, and set read timeouts of 300 s.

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
| `driftwise_minio-data` | MLflow artifacts: model files, confusion matrices, schemas | archive the volume (or `mc mirror`) |
| `driftwise_driftwise-data` | Uploaded datasets and reference CSVs | archive the volume |

Back up the database and both volumes together so MLflow metadata and artifacts match.

```bash
#!/usr/bin/env bash
# backup.sh — run from the repository directory, e.g. nightly from cron.
set -euo pipefail
stamp=$(date +%Y%m%d-%H%M%S); dest=backups/$stamp; mkdir -p "$dest"

docker compose exec -T postgres pg_dumpall -U "${POSTGRES_USER:-driftwise}" | gzip > "$dest/postgres.sql.gz"
for vol in minio-data driftwise-data; do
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
for vol in minio-data driftwise-data; do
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

Base images (`postgres:16-alpine`, MinIO) are pinned by tag; `docker compose pull` picks up their
patch releases. Major Postgres upgrades (16 → 17) need a dump and restore.

## Monitoring and logs

* **Health:** `GET /healthz` (liveness), `GET /readyz` (database and MLflow),
  `GET /api/v1/system/health` (adds the worker heartbeat; needs a login), and the console's
  *Settings → System* page. Docker health status: `docker compose ps`.
* **Metrics:** `GET /metrics` exposes Prometheus metrics (requests, latency, predictions, drift
  share, jobs). Scrape it from the internal network (`api:8000/metrics`) rather than the public
  URL.
* **Logs:** JSON lines by default (`DRIFTWISE_LOG_JSON=true`), rotated by Docker at 3 × 10 MB per
  container. `docker compose logs -f api worker` or ship them with any Docker log driver.

## Production checklist

- [ ] `DRIFTWISE_ENVIRONMENT=production`
- [ ] New `DRIFTWISE_SECRET_KEY`, admin, Postgres and MinIO passwords (before the first start)
- [ ] `.env` is `chmod 600` and not committed (it is in `.gitignore`)
- [ ] `DRIFTWISE_BIND_ADDRESS=127.0.0.1`, HTTPS proxy in front, only ports 80/443 open (`ufw allow 80,443/tcp`)
- [ ] MLflow and MinIO console not publicly reachable without authentication
- [ ] `DRIFTWISE_DEMO_MODE=false`, `demo` profile not used
- [ ] Images pinned (`DRIFTWISE_IMAGE_TAG`, `DRIFTWISE_MINIO_IMAGE` with a `RELEASE.*` tag)
- [ ] Nightly backups copied off the server, and a restore tested once
- [ ] `/metrics` scraped internally or hidden at the proxy
- [ ] `scripts/smoke.sh --base-url https://<domain>` passes

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Bind for 127.0.0.1:3000 failed: port is already allocated` | Another program uses the port. Set `DRIFTWISE_WEB_PORT` (or the other `*_PORT` variables) in `.env`. |
| `minio` image cannot be pulled | MinIO no longer publishes to Docker Hub; the default is `quay.io/minio/minio`. If your network blocks quay.io, set `DRIFTWISE_MINIO_IMAGE` to an S3-compatible image you can pull. |
| `minio-init` exits with `giving up after … attempts` | The object store did not start within 120 s. `docker compose logs minio` — usually a password shorter than 8 characters. |
| `mlflow` keeps restarting with `database "mlflow" does not exist` | The `pgdata` volume was created before `docker/postgres/init.sql` existed. Run `docker compose exec postgres psql -U driftwise -c 'CREATE DATABASE mlflow'`, then `docker compose restart mlflow`. |
| API logs `403 … Invalid Host header` from MLflow | `MLFLOW_ALLOWED_HOSTS` no longer contains `mlflow` / `mlflow:*`. Restore the default list and add your hostnames to it. |
| `password authentication failed for user "driftwise"` after editing `.env` | Postgres keeps the password from the first start. Change it inside Postgres (`ALTER USER driftwise PASSWORD '…'`) or, for throwaway data, `docker compose down -v`. |
| Console shows "API unreachable" / `502` on `/api` | The API is still starting or crashed: `docker compose ps`, `docker compose logs api`. nginx recovers by itself once the API is back. |
| Uploads fail with `413 Request Entity Too Large` | Raise `DRIFTWISE_MAX_UPLOAD_SIZE` (and the limit in any proxy in front). |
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

*Now:* the one-shot `minio-init` service creates the bucket idempotently before MLflow starts
(`docker compose logs minio-init` shows `created bucket` or `already exists`).

**3. Host-specific paths.** The old compose file mounted `D:/project/mlops-platform/minio-data`
and `./mlflow`, which only worked on one machine. *Now:* all state lives in named Docker volumes
(`pgdata`, `minio-data`, `driftwise-data`) that work on every OS.
