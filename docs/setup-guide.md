# Setup guide

This guide gets Driftwise running on **Windows, macOS or Linux**, either as the full Docker
stack (recommended) or in a lightweight no-Docker development mode. It ends with how to
verify the install, stop and reset it, upgrade, and fix the problems people actually hit.

> **In a hurry?** `make demo` (macOS/Linux) or `.\scripts\dev.ps1 demo` (Windows), then open
> <http://localhost:3000> and sign in as `admin@driftwise.dev` / `driftwise`.

**Contents**

1. [Choose how to run it](#1-choose-how-to-run-it)
2. [Prerequisites](#2-prerequisites)
3. [Docker setup — Windows](#3-docker-setup--windows)
4. [Docker setup — macOS](#4-docker-setup--macos)
5. [Docker setup — Linux](#5-docker-setup--linux)
6. [First run with demo data](#6-first-run-with-demo-data)
7. [No-Docker development mode](#7-no-docker-development-mode)
8. [Verify the install](#8-verify-the-install)
9. [Service URLs and default credentials](#9-service-urls-and-default-credentials)
10. [Stop, reset and upgrade](#10-stop-reset-and-upgrade)
11. [Troubleshooting](#11-troubleshooting)
12. [Command cheat sheet](#12-command-cheat-sheet)

---

## 1. Choose how to run it

| Mode | Command | What runs | Best for |
|---|---|---|---|
| **Docker stack** | `make up` · `.\scripts\dev.ps1 up` | Postgres, RustFS (S3), MLflow server, API, worker, web console | Evaluating the product, demos, a realistic setup |
| **Docker stack + demo** | `make demo` · `.\scripts\dev.ps1 demo` | The above plus a one-shot demo seed and a traffic simulator | First look, screenshots, the [tutorial](user-guide.md#your-first-closed-loop-in-10-minutes) |
| **No-Docker dev mode** | `make dev` · `.\scripts\dev.ps1 dev` | API + in-process worker on SQLite and a local MLflow store, Vite dev server | Hacking on the code with hot reload |
| **No-Docker dev mode + demo** | `make dev-demo` · `.\scripts\dev.ps1 dev-demo` | The above, with the demo models, history and drift seeded on start | Trying the product without Docker, the tutorial without Docker |
| **Console only (mock API)** | `make dev-mock` · `.\scripts\dev.ps1 dev-mock` | The React console with an in-browser mock API (MSW) | Front-end work, a zero-dependency look at the UI |

All four use the same scripts: `make <target>` is a thin wrapper over `scripts/dev.sh <target>`,
and `scripts/dev.ps1 <target>` is its PowerShell twin with identical commands.

## 2. Prerequisites

| Tool | Version | Needed for | Check |
|---|---|---|---|
| Git | any recent | cloning | `git --version` |
| Docker Desktop (Windows/macOS) or Docker Engine (Linux) | Engine 24+, **Compose v2.24+** | Docker modes | `docker compose version` |
| Python | **3.11 or 3.12** | no-Docker mode, running tests | `python --version` |
| Node.js + npm | **20.19+** (22 recommended) | no-Docker mode, console development | `node --version` |
| make | any | optional on macOS/Linux (`scripts/dev.sh` works without it) | `make --version` |
| PowerShell | 5.1 (built into Windows) or 7+ | Windows scripts | `$PSVersionTable.PSVersion` |

Hardware: 2 CPU cores and **4 GB of RAM available to Docker** for the demo, about 10 GB of disk
for images and volumes.

The repository has a built-in prerequisite check:

```bash
make doctor                     # or: scripts/dev.sh doctor
```

```powershell
.\scripts\dev.ps1 doctor
```

It reports Docker (installed, running, Compose v2), Python ≥ 3.11, Node.js ≥ 20.19, and whether
`backend/.venv`, `frontend/node_modules` and `.env` exist yet. Missing items are warnings, not
errors: you only need Python and Node for the no-Docker mode.

## 3. Docker setup — Windows

1. **Install Docker Desktop** from <https://docs.docker.com/desktop/setup/install/windows-install/>
   and keep the default **WSL 2 backend**. If the installer asks, let it enable WSL 2 (or run
   `wsl --install` in an elevated PowerShell and reboot).
2. **Give Docker enough memory.** With the WSL 2 backend, Docker uses the WSL VM's memory
   (by default up to half of your RAM). If you have 8 GB of RAM or less, check that WSL may use
   at least 4 GB — create or edit `%UserProfile%\.wslconfig`:

   ```ini
   [wsl2]
   memory=6GB
   ```

   then run `wsl --shutdown` and restart Docker Desktop.
3. **Clone the repository** in PowerShell:

   ```powershell
   git clone https://github.com/sashwati2309/mlops-platform.git driftwise
   cd driftwise
   ```

   Line endings are handled for you: `.gitattributes` keeps shell scripts and Dockerfiles as LF
   (containers need that) and PowerShell scripts as CRLF, whatever your `core.autocrlf` setting.
   Do not convert files with an editor that rewrites line endings.
4. **Allow the scripts to run** (once per user), if PowerShell says *running scripts is disabled*:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```

   Prefer not to change the policy? Run a single command with
   `powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1 demo`.
5. **Start it:**

   ```powershell
   .\scripts\dev.ps1 doctor
   .\scripts\dev.ps1 demo
   ```

   Tab completion works for the command name (`.\scripts\dev.ps1 d<Tab>`), and
   `Get-Help .\scripts\dev.ps1 -Full` shows every command. Both Windows PowerShell 5.1 and
   PowerShell 7 are supported.

> [!TIP]
> Docker on Windows is fastest when the repository lives inside the WSL 2 filesystem
> (for example `\\wsl$\Ubuntu\home\<you>\driftwise`), but the default stack does not bind-mount
> source code, so a normal `C:\` checkout works fine too. Only the optional hot-reload override
> (`docker-compose.override.example.yml`) benefits noticeably from WSL.

`make` is usually not installed on Windows; every `make <target>` in the docs has a
`.\scripts\dev.ps1 <target>` equivalent. If you use Git Bash or WSL, `scripts/dev.sh` works there too.

## 4. Docker setup — macOS

1. **Install Docker Desktop** for your chip from
   <https://docs.docker.com/desktop/setup/install/mac-install/> (Apple Silicon or Intel), or use
   another Docker-compatible runtime with Compose v2 (OrbStack, Colima).
2. In Docker Desktop → **Settings → Resources**, give Docker at least **4 GB** of memory.
3. Clone and start:

   ```bash
   git clone https://github.com/sashwati2309/mlops-platform.git driftwise
   cd driftwise
   make doctor
   make demo
   ```

**Apple Silicon (M1–M4).** The images are built locally for your architecture
(`linux/arm64`), so there is no emulation and nothing to configure. Published release images
are multi-architecture (`linux/amd64` and `linux/arm64`). The first build downloads Python
wheels and npm packages and takes a few minutes; later builds are cached.

**Port 5000 on macOS.** macOS Monterey and later run the *AirPlay Receiver* on port 5000,
which is MLflow's default host port. If the stack fails with *port is already allocated* or
MLflow's UI shows an Apple error page, either turn off **System Settings → General → AirDrop &
Handoff → AirPlay Receiver**, or move MLflow to another port in `.env`:

```dotenv
DRIFTWISE_MLFLOW_PORT=5001
DRIFTWISE_MLFLOW_UI_URL=http://localhost:5001
```

The Docker path needs no Homebrew packages: the scripts use bash and curl, and the smoke test
also uses Python 3 (installed with the Xcode Command Line Tools, `xcode-select --install`).

## 5. Docker setup — Linux

1. **Install Docker Engine and the Compose plugin** — your distribution's packages or Docker's
   script:

   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker "$USER"     # then log out and back in
   docker compose version              # needs v2.24 or newer
   ```

   `docker-compose` (v1, with a hyphen) is not supported.
2. Clone and start:

   ```bash
   git clone https://github.com/sashwati2309/mlops-platform.git driftwise
   cd driftwise
   make doctor
   make demo
   ```

On SELinux-enforcing hosts (Fedora, RHEL) nothing extra is needed: the stack uses named volumes,
not bind mounts. For a server deployment with HTTPS, follow the
[deployment guide](deployment.md) instead.

## 6. First run with demo data

```bash
make demo                    # macOS / Linux
```

```powershell
.\scripts\dev.ps1 demo       # Windows
```

What happens:

1. The three images (`backend`, `frontend`, `mlflow`) are built — 3–6 minutes the first time,
   seconds afterwards.
2. Services start in a health-gated order: `postgres` → `objectstore` (RustFS) →
   `objectstore-init` creates the `mlflow-artifacts` bucket → `mlflow` → `api` and `worker` →
   `web`. The `api` applies database migrations and creates the admin user on start-up.
3. The `demo` profile adds two services: `seed` replays two weeks of history (two models with
   versions, ~10,000 predictions, labels, a drift episode and the retrain it triggered, events)
   and exits; `simulator` then keeps sending live traffic to the iris model.
4. The command returns when everything is healthy and prints the URLs and the sign-in.

Open <http://localhost:3000> and sign in as `admin@driftwise.dev` / `driftwise`. You should see
the **Iris classifier** flagged as *drifting* and **Breast cancer screening** as *warning*.
Continue with the [10-minute closed-loop tutorial](user-guide.md#your-first-closed-loop-in-10-minutes).

Without demo data, `make up` / `.\scripts\dev.ps1 up` starts the same stack empty except for
the admin; create your first model from **Models → Create model**.

Plain Docker Compose works too (the scripts add health waiting and friendly output):

```bash
docker compose --profile demo up -d --build --wait    # demo
docker compose up -d --build --wait                   # without demo data
```

(The `make demo` target also sets `DRIFTWISE_DEMO_MODE=true`, which shows the demo banner and
the demo-account picker on the sign-in page. Set it yourself when calling compose directly.)

## 7. No-Docker development mode

`driftwise dev` runs the API with the worker in the same process, an SQLite database and a local
MLflow store — all under a `.driftwise/` folder in the directory you start it from. No Postgres,
MLflow server or object store is needed.

### 7.1 With the helper scripts

```bash
make setup        # creates backend/.venv (uv if available, else venv) + npm ci in frontend/
make dev-demo     # API on :8000 with demo data + console with hot reload on :5173; Ctrl+C stops both
```

```powershell
.\scripts\dev.ps1 setup
.\scripts\dev.ps1 dev-demo
```

`dev-demo` runs the backend as `driftwise dev --demo`: on the first start it seeds the demo users,
both models with 14 days of history, drift and events into `.driftwise/` (about 20 seconds), and
later starts skip the seed ("already exists — skipped"). Open <http://localhost:5173> once both
servers answer.

`make dev` (`.\scripts\dev.ps1 dev`) starts the same two servers with an empty workspace (only the
admin user). To add the demo history to it later, run the seed **from the repository root** in a
second terminal while it runs — it must use the same `.driftwise/` folder:
`backend/.venv/bin/driftwise seed --demo` (Windows: `.\backend\.venv\Scripts\driftwise.exe seed --demo`).

### 7.2 By hand

Backend (any OS; activate the virtual environment the way your shell expects):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -c requirements-dev.lock -e ".[dev]"   # add ",postgres" to talk to Postgres
driftwise dev --demo                 # seeds demo data, then serves on http://localhost:8000
```

`driftwise dev` prints where everything is:

```text
  Driftwise dev server
  API          http://localhost:8000/api/v1
  Swagger UI   http://localhost:8000/api/docs
  ReDoc        http://localhost:8000/api/redoc
  Health       http://localhost:8000/healthz
  Database     sqlite:///./.driftwise/app.db
  MLflow store sqlite:///./.driftwise/mlflow.db
  Admin login  admin@driftwise.dev / driftwise
```

Useful options: `--port 8001`, `--host 0.0.0.0` (default `127.0.0.1`, reachable only from this
machine), `--demo` / `--no-demo`. `driftwise --help` lists every command; see the
[CLI reference](../backend/README.md#cli-reference).

Console (second terminal):

```bash
cd frontend
npm ci
npm run dev          # http://localhost:5173, proxies /api, /healthz, /readyz, /metrics to :8000
```

If the API runs elsewhere, point the proxy at it: `DRIFTWISE_API_URL=http://localhost:8001 npm run dev`
(PowerShell: `$env:DRIFTWISE_API_URL = "http://localhost:8001"; npm run dev`).

### 7.3 Console only, with the mock API

```bash
cd frontend && npm ci && npm run dev:mock     # or: make dev-mock
```

The console runs against a deterministic in-browser mock (MSW) with three models and a scripted
14-day story. Sign in with any demo account (password `driftwise`); the sign-in page offers them.
Nothing you do leaves the browser, and a reload restores the story.

### 7.4 Where dev-mode state lives

| Path (relative to where you started `driftwise dev`) | Contents |
|---|---|
| `.driftwise/app.db` | Application database (SQLite, WAL mode) |
| `.driftwise/mlflow.db` | MLflow tracking and registry store |
| `.driftwise/mlartifacts/` | Model artifacts |
| `.driftwise/data/` | Uploaded datasets and reference CSVs |

Delete the folder (with the server stopped) to start from scratch. To use Postgres or an MLflow
server instead, set `DRIFTWISE_DATABASE_URL` / `DRIFTWISE_MLFLOW_TRACKING_URI` and run
`driftwise api` plus `driftwise worker` — see the [configuration reference](configuration.md).

### 7.5 Windows notes (paths, encodings, line endings)

* Set environment variables in PowerShell with `$env:DRIFTWISE_X = "value"` (they last for the
  current window); `.env` files are read by Docker Compose and by the backend's settings.
* Use **forward slashes** in SQLite URLs, including the drive letter:
  `$env:DRIFTWISE_DATABASE_URL = "sqlite:///C:/Users/you/driftwise/app.db"`.
* Every file Driftwise writes — stored datasets, reference CSVs, the exported
  `docs/api/openapi.json` — is UTF-8 with LF line endings on every OS, so files are identical to
  those written on Linux or macOS.
* CSVs saved from Excel as *CSV UTF-8* (with a byte-order mark and CRLF line endings) upload
  fine; a full client path such as `C:\Users\you\iris.csv` only contributes its file name.

These behaviours are covered by tests that simulate Windows paths (`PureWindowsPath`) and CRLF
line separators; the PowerShell scripts are parse-checked and the smoke test runs under `pwsh`
in CI.

## 8. Verify the install

**Smoke test.** With the Docker stack running:

```bash
make smoke                    # or: scripts/smoke.sh
```

```powershell
.\scripts\smoke.ps1
```

It waits for `/healthz`, reads `/api/v1/system/info`, signs in as the admin, waits until
`/api/v1/system/health` reports the database and MLflow `up` (the same check as `/readyz`, which
the web port does not expose), lists the models and — when a model has a champion — makes a real prediction built from the model's
schema. Exit code 0 means every step passed. Options: `--base-url URL` (`-BaseUrl`), `--model NAME`,
`--timeout SECONDS` (`-TimeoutSeconds`), `--insecure` (`-SkipCertificateCheck`) for self-signed TLS.
It also works against the no-Docker API: `scripts/smoke.sh --base-url http://localhost:8000`.

**By hand:**

```bash
docker compose --profile demo ps -a     # seed: Exited (0); everything else Up / healthy
curl -s http://localhost:3000/healthz   # {"status":"ok"}
curl -s http://localhost:8000/readyz    # {"status":"ready","components":{"database":…,"mlflow":…}}
```

`/readyz` and `/metrics` are operator endpoints: the API port (`:8000`, bound to `127.0.0.1`)
answers them, the public web port (`:3000`) returns `404` for both. Probe and scrape the API on
the compose network (`api:8000`) or from the host — see
[Monitoring and logs](deployment.md#monitoring-and-logs) in the deployment guide.

In the console, **Settings → System** shows the health of the database, MLflow and the worker
with their latencies. The health dot in the top bar turns amber or red when a component is down.

## 9. Service URLs and default credentials

| Service | URL (default) | Sign-in |
|---|---|---|
| **Web console** | <http://localhost:3000> | `admin@driftwise.dev` / `driftwise` |
| API (Swagger UI) | <http://localhost:8000/api/docs> | Bearer token from `POST /api/v1/auth/login`, or an API key |
| API (ReDoc) | <http://localhost:8000/api/redoc> | — |
| Prometheus metrics | <http://localhost:8000/metrics> (API port only; `404` on :3000) | none (keep private) |
| MLflow UI | <http://localhost:5000> | none (keep private) |
| RustFS console (object store) | <http://localhost:9001/rustfs/console/> | access key `driftwise` / secret `driftwise-dev-password` |
| JupyterLab (optional, `make notebooks`) | <http://127.0.0.1:8888/lab> | the token `make notebooks` prints, or `DRIFTWISE_NOTEBOOK_PASSWORD` |
| Console in no-Docker mode | <http://localhost:5173> | same as the web console |
| API in no-Docker mode | <http://localhost:8000> | same |

With demo data, `editor@driftwise.dev` and `viewer@driftwise.dev` exist too (password
`driftwise`). Postgres is not published to the host; the optional
`docker-compose.override.example.yml` exposes it on `127.0.0.1:5432`.

All published ports bind to `127.0.0.1`, so nothing is reachable from other machines by default.
The JupyterLab workspace has its own `DRIFTWISE_NOTEBOOK_BIND_ADDRESS`, so publishing the console
with `DRIFTWISE_BIND_ADDRESS` never publishes it.

**Changing ports and credentials.** Copy the example environment file and edit it **before the
first start** (Postgres and the object store read their credentials only when their volumes are
created):

```bash
cp .env.example .env                  # Windows: Copy-Item .env.example .env
```

| To change | Set in `.env` |
|---|---|
| Admin email / password | `DRIFTWISE_ADMIN_EMAIL`, `DRIFTWISE_ADMIN_PASSWORD` (used to create the first admin only; afterwards change it in **Settings → Profile → Change password**, have another admin reset it in **Settings → Users**, or run `driftwise reset-password EMAIL`) |
| JWT signing key | `DRIFTWISE_SECRET_KEY` (`python -c "import secrets; print(secrets.token_urlsafe(48))"`) |
| Database / object-store passwords | `POSTGRES_PASSWORD`, `DRIFTWISE_OBJECT_STORE_SECRET_KEY` |
| Host ports | `DRIFTWISE_WEB_PORT`, `DRIFTWISE_API_PORT`, `DRIFTWISE_MLFLOW_PORT`, and the object-store port variables |

Every variable, its default and production guidance is in the
[configuration reference](configuration.md). Using MinIO or AWS S3 instead of the bundled RustFS
is described there as well.

## 10. Stop, reset and upgrade

| Goal | macOS / Linux | Windows |
|---|---|---|
| Stop, keep data | `make down` | `.\scripts\dev.ps1 down` |
| Start again | `make up` (or `make demo`) | `.\scripts\dev.ps1 up` |
| Follow logs | `make logs` / `make logs SERVICE=api` | `.\scripts\dev.ps1 logs api` |
| Service status | `make ps` | `.\scripts\dev.ps1 ps` |
| **Delete everything** (database, artifacts, datasets) | `make clean` (asks; `make clean YES=1` skips the prompt) | `.\scripts\dev.ps1 clean` (`-Yes` skips the prompt) |
| Reset no-Docker mode | stop `driftwise dev`, delete `.driftwise/` | same, `Remove-Item -Recurse .driftwise` |

`make demo` is safe to re-run: the seed is idempotent and skips models that already exist.

**Upgrading** a local checkout:

```bash
git pull
make up                       # rebuilds changed images; the API migrates the database on start
make smoke
```

Read the [changelog](../CHANGELOG.md) first. For servers (backups, pinned versions, rollback), see
[Upgrading in the deployment guide](deployment.md#upgrading). In no-Docker mode, re-run
`make setup` (or `pip install -c backend/requirements-dev.lock -e "backend[dev]"` and `npm ci`) after pulling; migrations run when
`driftwise dev` starts.

## 11. Troubleshooting

Start with `make doctor` and `make ps` (Windows: `.\scripts\dev.ps1 doctor` / `ps`), then the
logs of the failing service: `make logs SERVICE=api`.

### Ports and networking

| Symptom | Fix |
|---|---|
| `Bind for 127.0.0.1:3000 failed: port is already allocated` | Another program uses the port. Find it (`lsof -i :3000` on macOS/Linux, `Get-NetTCPConnection -LocalPort 3000` on Windows) or move Driftwise: set `DRIFTWISE_WEB_PORT=3001` (or the other `*_PORT` variables) in `.env`. |
| Port 5000 busy on macOS | AirPlay Receiver — see [macOS](#4-docker-setup--macos). |
| No-Docker: `address already in use` on 8000 | `driftwise dev --port 8001`, and start the console with `DRIFTWISE_API_URL=http://localhost:8001 npm run dev`. |
| The console works on this machine but not from another one | By design: ports bind to `127.0.0.1`. For a shared server use a TLS reverse proxy ([deployment guide](deployment.md#tls-with-caddy)); do not just set `DRIFTWISE_BIND_ADDRESS=0.0.0.0` on a public host. |

### Docker, memory and WSL 2

| Symptom | Fix |
|---|---|
| `Cannot connect to the Docker daemon` / doctor says Docker is not running | Start Docker Desktop (or `sudo systemctl start docker`) and wait for it to be ready. |
| `docker: 'compose' is not a docker command` | You have Compose v1 only. Update Docker Desktop, or install the `docker-compose-plugin` package on Linux. |
| Containers exit with code 137, builds or training are killed, everything is slow | Not enough memory. Give Docker ≥ 4 GB (Docker Desktop → Settings → Resources, or `.wslconfig` on Windows — see [Windows](#3-docker-setup--windows)). |
| Windows: `WSL 2 installation is incomplete` or Docker Desktop will not start | Run `wsl --install` (or `wsl --update`) in an elevated PowerShell, reboot, then start Docker Desktop. Virtualisation must be enabled in the BIOS/UEFI. |
| Windows: `exec /usr/local/bin/…: no such file or directory`, or `$'\r': command not found` | A shell script or Dockerfile was checked out with CRLF line endings (an editor or an old Git setting converted it). Run `git add --renormalize .` and `git checkout -- .`, or re-clone. `.gitattributes` prevents this on fresh clones. |
| Windows: `running scripts is disabled on this system` | See the execution-policy step in [Windows](#3-docker-setup--windows). |
| Windows: `python` opens the Microsoft Store | Install Python from python.org (tick *Add python.exe to PATH*) or disable the alias in *Settings → Apps → Advanced app settings → App execution aliases*. `dev.ps1` ignores the alias and also finds the `py` launcher. |
| Image build fails with `certificate verify failed` (corporate proxy) | Pass your proxy's CA bundle as a build secret — see [image build options](configuration.md#8-image-build-options). |

### Start-up, MLflow and storage

| Symptom | Fix |
|---|---|
| `make demo` / `up --wait` times out | The first build or the seed took longer than expected on a slow machine. Run `docker compose --profile demo up -d --wait --wait-timeout 420`, or check `make ps` — services keep starting in the background. |
| The demo seed takes long | It trains six model versions and replays two weeks of traffic; ~20 s on a fast laptop, 1–2 minutes on a small VM or under emulation. `make logs SERVICE=seed` shows progress. Re-running is cheap: existing models are skipped. |
| Console shows "API unreachable" or `/api` returns `502` | The API is still starting or crashed: `make logs SERVICE=api`. nginx reconnects by itself once the API is back. |
| `/readyz` says `mlflow: down`, or the API logs `registry_unavailable` (HTTP 503) | MLflow is not healthy yet or crashed: `make logs SERVICE=mlflow`. Serving keeps answering with the cached champion during short MLflow outages; training and registry pages need MLflow. |
| API logs `403 … Invalid Host header` from MLflow | `MLFLOW_ALLOWED_HOSTS` lost `mlflow` / `mlflow:*`. Restore the default from `.env.example` and add your own hostnames to it. |
| `mlflow` restarts with `database "mlflow" does not exist` | The Postgres volume predates `docker/postgres/init.sql`. Run `docker compose exec postgres psql -U driftwise -c 'CREATE DATABASE mlflow'`, then `docker compose restart mlflow`. |
| `objectstore-init` fails, or training fails with `NoSuchBucket` / S3 errors | The object store was not ready or its credentials changed. `make logs SERVICE=objectstore-init` and `make logs SERVICE=objectstore`; the secret must have at least 8 characters. Re-run the bucket step with `docker compose run --rm objectstore-init` — it is idempotent. |
| `password authentication failed for user "driftwise"` after editing `.env` | Postgres keeps the password it was created with. Change it inside Postgres (`ALTER USER driftwise PASSWORD '…'`) or, for throwaway data, `make clean`. The same applies to object-store credentials. |
| Database migration errors on start-up | The API and worker migrate automatically (a Postgres advisory lock makes that safe). If a migration fails, the log names the revision; run `docker compose run --rm api migrate` to retry and see the full error. In no-Docker mode, `driftwise migrate`. Never edit the database schema by hand. |
| No-Docker mode: SQLite `database is locked` | Two servers share one `.driftwise/` folder. Stop the extra `driftwise dev`/`api` process; one dev server per folder. |

### Console and browser

| Symptom | Fix |
|---|---|
| Blank page or old UI after an upgrade | Hard-refresh (Ctrl+Shift+R / ⌘⇧R). `index.html` is never cached, but a browser extension or proxy may cache it anyway. |
| Mock data appears while running against a real backend | The mock service worker from `npm run dev:mock` is still registered for `localhost:5173`. Open DevTools → Application → Service Workers → *Unregister*, then reload. |
| Signed out unexpectedly, "session expired" | Tokens last 12 hours (`DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES`), and restarting a no-Docker server without `DRIFTWISE_SECRET_KEY` set generates a new signing key, which signs everyone out. Sign in again or set a fixed key. |
| Uploads fail with `413 Request Entity Too Large` or `file_too_large` | Raise `DRIFTWISE_MAX_UPLOAD_MB` (default 50) in `.env` and restart (`make up`); the API enforces it and nginx accepts that + 1 MB automatically. `DRIFTWISE_MAX_UPLOAD_SIZE` only overrides nginx's limit. |
| "No champion" when predicting | The model has no promoted version yet. Train one (**Models → model → Train**) and promote it, or let auto-promote do it. |

### Legacy checkouts (`.env` exports, manual bucket, MinIO)

The pre-1.0 version of this project needed manual steps on Windows: exporting `.env` into the
PowerShell session before running scripts, creating the `mlflow-artifacts` bucket by hand in the
MinIO console after each fresh start, and a compose file with a host-specific `D:/…` path. All of
that is automated now — compose reads `.env` itself, `objectstore-init` creates the bucket, and
all state lives in named volumes. If you are migrating from an old checkout, see
[Legacy troubleshooting](deployment.md#legacy-troubleshooting) and start from a fresh clone. The
bundled object store is now RustFS; MinIO still works as a drop-in S3 server (see the
[configuration reference](configuration.md)).

Still stuck? Open an issue with the output of `make doctor`, `make ps` and the relevant logs
(remove secrets first) — the bug-report template asks for exactly that.

## 12. Command cheat sheet

| Task | macOS / Linux | Windows PowerShell |
|---|---|---|
| List commands | `make help` | `.\scripts\dev.ps1 help` |
| Check prerequisites | `make doctor` | `.\scripts\dev.ps1 doctor` |
| Start (empty) / with demo | `make up` / `make demo` | `.\scripts\dev.ps1 up` / `demo` |
| Add the [MCP server](user-guide.md#asking-an-ai-tool) for AI tools | `make mcp` | `.\scripts\dev.ps1 mcp` |
| Add the optional [JupyterLab workspace](user-guide.md#notebooks) | `make notebooks` | `.\scripts\dev.ps1 notebooks` |
| Show the loop to an audience ([simulated drift](user-guide.md#simulate-drift)) | `scripts/demo-story.sh` | `.\scripts\demo-story.ps1` |
| Smoke test | `make smoke` | `.\scripts\smoke.ps1` |
| Stop / delete all data | `make down` / `make clean` | `.\scripts\dev.ps1 down` / `clean` |
| Logs of one service | `make logs SERVICE=worker` | `.\scripts\dev.ps1 logs worker` |
| No-Docker setup / run (empty / with demo) | `make setup` / `make dev` / `make dev-demo` | `.\scripts\dev.ps1 setup` / `dev` / `dev-demo` |
| Console with mock API | `make dev-mock` | `.\scripts\dev.ps1 dev-mock` |
| Tests / lint | `make test` / `make lint` | `.\scripts\dev.ps1 test` / `lint` |

Next steps: the [user guide](user-guide.md) walks through every screen, and the
[deployment guide](deployment.md) covers running Driftwise on a server with HTTPS and backups.
