# Configuration reference

Driftwise is configured entirely through environment variables. This page lists every
variable, where it is read, its default and what to set in production.

* **Quick start:** nothing to configure. `docker compose up -d` works with built-in
  development defaults.
* **Anything shared with other people:** copy `.env.example` to `.env` and change every value
  in its *Secrets* block (see [Production checklist](#production-checklist)).

> [!WARNING]
> The default passwords and the default JWT secret are published in this repository. They are
> fine on your laptop (every port binds to `127.0.0.1` by default) and nowhere else.

## How values are resolved

```text
shell environment  >  .env file  >  default in docker-compose.yml
```

`docker compose` reads `.env` from the project directory automatically and substitutes values
into `docker-compose.yml`, where each variable is written as `${NAME:-default}`. The defaults
in `docker-compose.yml` and the values in `.env.example` are identical, so copying the example
changes nothing until you edit it.

Inside the containers, the backend reads its settings with
[pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) using the
prefix `DRIFTWISE_` (`driftwise.config.Settings`, see [SPEC §4](design/SPEC.md#4-configuration-driftwiseconfigsettings)).
Without Docker (`driftwise dev`), set the same `DRIFTWISE_*` variables in your shell.

Setting a variable for a single command:

```bash
DRIFTWISE_WEB_PORT=8080 docker compose up -d          # macOS / Linux
```

```powershell
$env:DRIFTWISE_WEB_PORT = "8080"; docker compose up -d   # Windows PowerShell
```

---

## 1. Secrets and accounts

| Variable | Default | Used by | Production guidance |
|---|---|---|---|
| `DRIFTWISE_SECRET_KEY` | `dev-only-insecure-secret-key-change-me-…` | api, worker | **Required.** Signs login tokens (JWT, HS256). Use ≥ 48 random characters: `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Changing it signs everyone out. |
| `DRIFTWISE_ENCRYPTION_KEY` | empty | api, worker | Encrypts stored secrets: the AI provider's key and the Vertex AI `service.json` ([AI connection](user-guide.md#ai-connection)). Any long random string (≥ 32 characters in production). Empty: a key derived from `DRIFTWISE_SECRET_KEY`, so changing that one makes the stored AI key unreadable (the console then asks for it again). Set a dedicated key to change the secret key without that. [Rotation](#rotating-the-encryption-key). |
| `DRIFTWISE_ENCRYPTION_OLD_KEYS` | empty | api, worker | Comma-separated earlier encryption keys, still accepted for reading. Only needed while rotating. |
| `DRIFTWISE_ADMIN_EMAIL` | `admin@driftwise.dev` | api | Bootstrap admin, created only when the user table is empty. Use a real mailbox. |
| `DRIFTWISE_ADMIN_PASSWORD` | `driftwise` | api | **Required.** Only used for the bootstrap; change it in the console afterwards too. |
| `POSTGRES_USER` | `driftwise` | postgres, api, worker, mlflow | Read once, when the `pgdata` volume is first created. |
| `POSTGRES_PASSWORD` | `driftwise-dev-password` | postgres, api, worker, mlflow | **Change.** Read once at volume creation — to rotate later, run `ALTER USER` in Postgres *and* update `.env`. Use URL-safe characters (letters, digits, `-_.`) because it is embedded in connection URLs. |
| `POSTGRES_DB` | `driftwise` | postgres, api, worker | Application database. MLflow always uses a separate database named `mlflow` (created by `docker/postgres/init.sql`). |
| `DRIFTWISE_OBJECT_STORE_ACCESS_KEY` | `driftwise` | objectstore, objectstore-init, mlflow, api, worker | Root access key of the bundled object store; passed to MLflow and the backend as `AWS_ACCESS_KEY_ID`. With an external S3 service, the access key of a user limited to the artifact bucket. |
| `DRIFTWISE_OBJECT_STORE_SECRET_KEY` | `driftwise-dev-password` | objectstore, objectstore-init, mlflow, api, worker | **Change.** At least 8 characters. Passed on as `AWS_SECRET_ACCESS_KEY`. RustFS reads its root credentials on every start, so rotating means editing `.env` and running `docker compose up -d` (all services that use the key are recreated). |

## 2. Application settings (`DRIFTWISE_*`)

These map one-to-one to `driftwise.config.Settings`. "Compose value" is what the containers
receive; "bare default" is what the backend uses when the variable is not set at all
(`driftwise dev`, tests).

| Variable | Compose value | Bare default | Purpose |
|---|---|---|---|
| `DRIFTWISE_APP_NAME` | `Driftwise` | `Driftwise` | Product name in the API and the console (one-line rebrand). |
| `DRIFTWISE_ENVIRONMENT` | `development` | `development` | `development`, `production` or `test`. `production` makes `SECRET_KEY` and `ADMIN_PASSWORD` mandatory. |
| `DRIFTWISE_DATABASE_URL` | `postgresql+psycopg://…@postgres:5432/driftwise` (built from `POSTGRES_*`) | `sqlite:///./.driftwise/app.db` | SQLAlchemy URL of the application database. |
| `DRIFTWISE_MLFLOW_TRACKING_URI` | `http://mlflow:5000` | `sqlite:///./.driftwise/mlflow.db` | Where runs, metrics and models are tracked. |
| `DRIFTWISE_MLFLOW_REGISTRY_URI` | `http://mlflow:5000` | = tracking URI | Model registry location. |
| `DRIFTWISE_MLFLOW_ARTIFACT_ROOT` | not set (the MLflow server stores artifacts in S3) | `./.driftwise/mlartifacts` | Used only with a local sqlite/file tracking store. |
| `DRIFTWISE_PUBLIC_URL` | `http://localhost:3000` (follows `DRIFTWISE_WEB_PORT`) | empty | Address people open the console at. Alerts link to the job or model there; empty = alerts without links. |
| `DRIFTWISE_FEATURES` | empty | empty | Fixes optional parts on or off, for example `playground=off,experiments=on`. A part named here can't be changed in the console; the others are chosen under **Settings → Features**. An unknown name stops the start. Names: [Features](user-guide.md#features). `accuracy_alerts=off` stops the scheduler from queueing accuracy checks; drift checks go on. |
| `DRIFTWISE_MLFLOW_UI_URL` | `http://localhost:5000` | `http://localhost:5000` | Link to the MLflow UI shown in the console. Set your public URL (or leave it pointing at an SSH tunnel). Empty = no link. |
| `DRIFTWISE_OBJECT_STORE_CONSOLE_URL` | `http://localhost:9001/rustfs/console/` | same | Link to the object storage web console shown on the console's System page. The pre-1.0 name `DRIFTWISE_MINIO_CONSOLE_URL` is still read as a deprecated alias (the new name wins when both are set). Empty = no link. |
| `DRIFTWISE_NOTEBOOK_URL` | empty | empty | Address of the optional [JupyterLab workspace](user-guide.md#notebooks), for example `http://127.0.0.1:8888`. While it is set and the feature *Notebooks* is on, the console shows a link and "Open in notebook" snippets; empty = nothing. Only signed-in users get it (`GET /system/notebooks`). Leave the token out: an address with a token, password, query or fragment stops the start, because everyone who can sign in would see it. |
| `DRIFTWISE_DATA_DIR` | `/data/datasets` (volume `driftwise-data`, shared by api and worker) | `./.driftwise/data` | Uploaded datasets, reference CSVs and the files of batch predictions. |
| `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES` | `720` | `720` | Lifetime of a console login. Shorter is safer (e.g. `120`). |
| `DRIFTWISE_CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | same | Comma-separated origins allowed to call the API from a browser. The console on port 3000 is same-origin through nginx and does not need CORS; list only other front-ends. Never `*`. |
| `DRIFTWISE_RUN_WORKER_IN_PROCESS` | `false` (fixed: the `worker` service does the work) | `false` | `driftwise dev` sets it to `true`. |
| `DRIFTWISE_WORKER_POLL_SECONDS` | `2.0` | `2.0` | How often the worker looks for queued jobs. |
| `DRIFTWISE_SCHEDULER_TICK_SECONDS` | `30` | `30` | How often the scheduler evaluates the policies and queues due drift and [live accuracy](user-guide.md#when-live-accuracy-falls) checks. The checks themselves follow each model's `drift_check_interval_minutes`. |
| `DRIFTWISE_MODEL_CACHE_TTL_SECONDS` | `15` | `15` | How quickly serving notices a newly promoted champion. |
| `DRIFTWISE_MODEL_REFRESH_WAIT_SECONDS` | `1.0` | `1.0` | Longest a prediction waits for that re-check before serving the cached model (the check finishes in the background), so a slow MLflow never stalls serving for long. |
| `DRIFTWISE_MAX_UPLOAD_MB` | `50` | `50` | Largest CSV upload. Enforced while the body streams (limit + 1 MB of multipart framing → `413 payload_too_large`) and on the file (`422 file_too_large`). The web container's nginx follows it ([§4](#4-web-console-container-nginx)). |
| `DRIFTWISE_MAX_REQUEST_MB` | `10` | `10` | Largest body of any other request (`413 payload_too_large`). |
| `DRIFTWISE_BATCH_RETENTION_DAYS` | `7` | `7` | Days until the files of [batch predictions](user-guide.md#batch-predictions) are deleted from `DRIFTWISE_DATA_DIR/batch`. The worker that runs the scheduler does it. |
| `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS` | `300` | `300` | Seconds between two [demo stories](user-guide.md#simulate-drift) for the same model; earlier tries answer `429 demo_story_cooldown` with `Retry-After`. `0` disables the wait. Only one story runs per model at a time, whatever the value. |
| `DRIFTWISE_SHADOW_WORKERS` | `2` | `2` | Background threads per API process that score [shadow tests](user-guide.md#shadow-tests). They never hold up the champion's answer. |
| `DRIFTWISE_SHADOW_QUEUE_SIZE` | `200` | `200` | Sampled requests that may wait for those threads. When the queue is full a sampled request is dropped and counted (`dropped` on the test, `driftwise_shadow_requests_total{outcome="dropped"}`), so a slow candidate cannot slow serving down. |
| `DRIFTWISE_SHADOW_REFRESH_SECONDS` | `5.0` | `5.0` | How often each process re-reads which shadow test runs, so a test started or stopped through another API process is noticed within this time. |
| `DRIFTWISE_LOGIN_MAX_ATTEMPTS` | `5` | `5` | Failed logins per e-mail **and client IP** within the window before `POST /auth/login` answers `429 rate_limited` with `Retry-After`. A success resets the count; `0` disables the limit. The limiter is in memory, per API process. Behind proxies see [client IP addresses](deployment.md#client-ip-addresses-behind-proxies). |
| `DRIFTWISE_LOGIN_WINDOW_SECONDS` | `300` | `300` | Sliding window, and lock-out length, for failed logins. |
| `DRIFTWISE_AI_TIMEOUT_SECONDS` | `60` | `60` | Longest wait for one answer of the connected AI service (insights, assistant, connection test), 1 to 600. |
| `DRIFTWISE_AUTO_MIGRATE` | not set (`true`) | `true` | Apply database migrations when the API and worker start. Set `false` to run `driftwise migrate` yourself (e.g. as a release step). |
| `DRIFTWISE_DEMO_MODE` | `false` (`make demo` sets `true`) | `false` | Shows the demo banner and demo credentials hint. Keep `false` in production. |
| `DRIFTWISE_LOG_LEVEL` | `INFO` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `DRIFTWISE_LOG_JSON` | `true` | `false` (image default `true`) | One JSON object per log line — what log shippers (Loki, CloudWatch, Datadog) expect. |
| `DRIFTWISE_FORWARDED_ALLOW_IPS` | `172.16.0.0/12,192.168.0.0/16,10.0.0.0/8` (passed to the `api` container as uvicorn's `FORWARDED_ALLOW_IPS`) | `127.0.0.1` (`driftwise api --forwarded-allow-ips`) | Peers whose `X-Forwarded-For` / `X-Forwarded-Proto` the API trusts, i.e. the web container's nginx. The client address then comes from the header (login rate limiting keys on it). Never `*` when the API port is reachable by anyone but the proxy ([why](deployment.md#client-ip-addresses-behind-proxies)). |
| `DRIFTWISE_PORT` | — | — | Image only: port probed by the backend image's built-in `HEALTHCHECK` (default `8000`). |

The backend image also sets container-friendly fallbacks so a bare
`docker run -v dw:/data driftwise/backend dev` keeps all state in `/data`:
`DRIFTWISE_DATABASE_URL=sqlite:////data/app.db`,
`DRIFTWISE_MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db`,
`DRIFTWISE_MLFLOW_ARTIFACT_ROOT=/data/mlartifacts`, `DRIFTWISE_DATA_DIR=/data/datasets`.
Compose overrides the database and tracking URIs.

## 3. MLflow and object storage

| Variable | Default | Used by | Notes |
|---|---|---|---|
| `MLFLOW_ARTIFACT_BUCKET` | `mlflow-artifacts` | objectstore-init, mlflow | Created automatically and idempotently by `objectstore-init`. |
| `MLFLOW_WORKERS` | `2` | mlflow | Server worker processes. Each uses ~150–250 MB of RAM. |
| `MLFLOW_ALLOWED_HOSTS` | `mlflow,mlflow:*,localhost,localhost:*,127.0.0.1,127.0.0.1:*` | mlflow | Host headers MLflow 3 accepts (fnmatch patterns, DNS-rebinding protection). Keep `mlflow` and `mlflow:*` — the api and worker use them. Add your public hostname if you expose the MLflow UI. |
| `MLFLOW_ENABLE_JOB_EXECUTION` | `false` | mlflow | MLflow 3's built-in GenAI job runner (LLM judges, trace jobs), passed as `MLFLOW_SERVER_ENABLE_JOB_EXECUTION`. Driftwise does not use it; `true` starts ~10 extra Python processes (≈ 1.7 GB RAM). |
| `MLFLOW_CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:5000,http://localhost:5173` | mlflow | Browser origins allowed to make state-changing calls to MLflow. |
| `DRIFTWISE_OBJECT_STORE_IMAGE` | `rustfs/rustfs:1.1.0` | objectstore | S3-compatible server image. Default: [RustFS](https://github.com/rustfs/rustfs) (Apache-2.0), pinned to a release tag. See [Object storage](#object-storage) to use MinIO or an external S3 service. |
| `DRIFTWISE_OBJECT_STORE_HEALTHCHECK` | `curl -fsS -o /dev/null http://127.0.0.1:9000/health/ready` | objectstore | Command the container health check runs (`CMD-SHELL`). The default is RustFS's readiness probe (storage, IAM and locks ready); MinIO images use `mc ready local`. |
| `DRIFTWISE_OBJECT_STORE_ENDPOINT` | `http://objectstore:9000` | objectstore-init, mlflow, api, worker | S3 endpoint, passed on as `MLFLOW_S3_ENDPOINT_URL`. Point it at an external service to use that instead of the bundled server. |
| `DRIFTWISE_OBJECT_STORE_REGION` | `us-east-1` | objectstore, objectstore-init, mlflow, api, worker | Region used for request signing (`AWS_DEFAULT_REGION`) and the bundled server's region. |

Passed through to the backend and MLflow untouched (standard MLflow / AWS variables):

| Variable | Compose value | Purpose |
|---|---|---|
| `MLFLOW_S3_ENDPOINT_URL` | `DRIFTWISE_OBJECT_STORE_ENDPOINT` | S3 endpoint for boto3. |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | `DRIFTWISE_OBJECT_STORE_ACCESS_KEY` / `DRIFTWISE_OBJECT_STORE_SECRET_KEY` | S3 credentials. In production prefer a dedicated user with access to the artifact bucket only. |
| `AWS_DEFAULT_REGION` | `DRIFTWISE_OBJECT_STORE_REGION` | Region for request signing. |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | `60` | Seconds the backend waits for the MLflow server. |
| `BUCKET_INIT_TIMEOUT` | `120` | Seconds `objectstore-init` waits for the object store before failing. |

### Object storage

The stack needs one S3 bucket for MLflow artifacts (models, plots, schemas). By default the
`objectstore` service runs **RustFS**, an Apache-2.0, S3-compatible server, and the one-shot
`objectstore-init` service creates the bucket through the plain S3 API (boto3), so any
S3-compatible backend works.

*Why not MinIO?* MinIO stopped publishing Community Edition images in October 2025 and archived
its open-source repository in 2026, so a 2026 default would depend on an unmaintained image (see
[ADR 0005](adr/0005-postgres-and-minio.md#update-2026-12-20-rustfs-replaces-minio)).

**Use MinIO (or another self-hosted S3 server).** The service passes the credentials under both
RustFS and MinIO names, and its command (`server /data --console-address :9001`) is understood
by both, so three variables in `.env` are enough:

```dotenv
DRIFTWISE_OBJECT_STORE_IMAGE=<a MinIO image you can pull, pinned to a RELEASE.* tag>
DRIFTWISE_OBJECT_STORE_HEALTHCHECK=mc ready local
DRIFTWISE_OBJECT_STORE_CONSOLE_URL=http://localhost:9001
```

**Use an external S3 service** (AWS S3, Cloudflare R2, Backblaze B2, a company MinIO/Ceph, ...).
Point the endpoint and credentials at it, then turn the bundled server off in
`docker-compose.override.yml`:

```dotenv
# .env
DRIFTWISE_OBJECT_STORE_ENDPOINT=https://s3.eu-west-1.amazonaws.com
DRIFTWISE_OBJECT_STORE_REGION=eu-west-1
DRIFTWISE_OBJECT_STORE_ACCESS_KEY=<access key of a user limited to the bucket>
DRIFTWISE_OBJECT_STORE_SECRET_KEY=<secret key>
MLFLOW_ARTIFACT_BUCKET=<globally unique bucket name>
DRIFTWISE_OBJECT_STORE_CONSOLE_URL=https://console.aws.amazon.com/s3/
```

```yaml
# docker-compose.override.yml
services:
  objectstore:
    profiles: ["bundled-objectstore"]   # not started unless that profile is enabled
  objectstore-init:
    depends_on: !reset {}
```

`objectstore-init` still runs and creates the bucket if the credentials allow it (otherwise
create it beforehand; an existing bucket is fine). Volume `objectstore-data` is then unused.

## 4. Web console container (nginx)

| Variable | Default | Purpose |
|---|---|---|
| `DRIFTWISE_API_UPSTREAM` | `api:8000` | `host:port` that `/api` and `/healthz` are proxied to. Resolved at request time, so the console starts before the API. `/readyz` and `/metrics` are **not** proxied (they answer `404` on the public port); probe and scrape the API container directly ([deployment](deployment.md#monitoring-and-logs)). |
| `DRIFTWISE_MAX_UPLOAD_MB` | `50` | Shared with the API (which enforces it). nginx accepts this + 1 MB of multipart framing (the API's own body limit), so a file just over the limit gets the API's JSON `422 file_too_large`; nginx answers its own `413` only above that. |
| `DRIFTWISE_TRUSTED_PROXIES` | *(empty)*; Caddy overlay: `172.16.0.0/12,192.168.0.0/16,10.0.0.0/8` | Comma-separated IPs/CIDRs of proxies **in front of** nginx whose `X-Forwarded-For` names the real client (nginx `real_ip`). Empty: nginx is the edge and the TCP peer is the client. nginx always sends the API a single, overwritten `X-Forwarded-For` ([details](deployment.md#client-ip-addresses-behind-proxies)). |
| `DRIFTWISE_MAX_UPLOAD_SIZE` | *(derived: `51m`)* | Optional explicit nginx `client_max_body_size` (nginx size syntax, e.g. `200m`). Leave unset so it follows `DRIFTWISE_MAX_UPLOAD_MB`; if you set it, keep it at least `DRIFTWISE_MAX_UPLOAD_MB` + 1 MB. |
| `DRIFTWISE_CSP` | `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; manifest-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'` | Content-Security-Policy header. Widen only if you add third-party resources (analytics, CDN fonts). Set in `docker-compose.override.yml`. |
| `NGINX_ENTRYPOINT_LOCAL_RESOLVERS` | `1` | Lets the entrypoint copy the container's DNS servers into the config (needed for lazy upstream resolution). |

## 5. Host ports and images

| Variable | Default | Purpose |
|---|---|---|
| `DRIFTWISE_BIND_ADDRESS` | `127.0.0.1` | Interface every published port binds to. `127.0.0.1` keeps the stack private to this machine. Use `0.0.0.0` only behind a firewall or TLS proxy. |
| `DRIFTWISE_WEB_PORT` | `3000` | Web console (and API through it). |
| `DRIFTWISE_API_PORT` | `8000` | API directly (Swagger UI at `/api/docs`). |
| `DRIFTWISE_MLFLOW_PORT` | `5000` | MLflow UI. **No authentication** — keep private. |
| `DRIFTWISE_OBJECT_STORE_API_PORT` | `9000` | S3 API of the bundled object store. |
| `DRIFTWISE_OBJECT_STORE_CONSOLE_PORT` | `9001` | Object storage web console (RustFS: `/rustfs/console/`). **No Driftwise authentication** — keep private. |
| `DRIFTWISE_MCP_PORT` | `8090` | [MCP server](user-guide.md#asking-an-ai-tool) for AI tools (profile `mcp`). |
| `DRIFTWISE_NOTEBOOK_BIND_ADDRESS` | `127.0.0.1` | Interface the optional [JupyterLab workspace](user-guide.md#notebooks) (profile `notebooks`) binds to. Separate from `DRIFTWISE_BIND_ADDRESS` on purpose: a notebook runs any code. See [Deployment](deployment.md#optional-jupyterlab-workspace) before you change it. |
| `DRIFTWISE_NOTEBOOK_PORT` | `8888` | Host port of JupyterLab. |
| `DRIFTWISE_NOTEBOOK_TOKEN` | empty | Token in JupyterLab's address. Empty (and no password): a new random token at each start, printed by `make notebooks` and in the container log. |
| `DRIFTWISE_NOTEBOOK_PASSWORD` | empty | Password for JupyterLab's sign-in page instead of a token. Stored only as a hash inside the running container. |
| `DRIFTWISE_NOTEBOOK_HOSTNAMES` | empty | Host names JupyterLab answers to besides `localhost`, comma-separated, for a proxy in front of it. |
| `DRIFTWISE_NOTEBOOK_API_KEY` | empty | Optional API key the example notebooks use (as `DRIFTWISE_API_KEY` in the container); without one they ask for it. |
| `DRIFTWISE_MCP_ALLOWED_HOSTS` | empty | Host names the MCP server answers to besides `localhost`, separated by commas, for example `mcp.example.com`. Other `Host` and `Origin` headers are refused. |
| `DRIFTWISE_IMAGE_PREFIX` | `driftwise` | Image repository prefix. Set to `ghcr.io/<owner>/<repo>` to run published release images. |
| `DRIFTWISE_IMAGE_TAG` | `local` | Image tag, e.g. `1.0.0` for a release. |
| `COMPOSE_PROJECT_NAME` | `driftwise` (from `name:` in the compose file) | Prefix for containers, networks and volumes. Change it to run two isolated stacks side by side. |

The [Python client](../clients/python/README.md) and `driftwise-mcp` read two variables on the computer
where they run: `DRIFTWISE_API_URL` (default `http://localhost:8000`) and `DRIFTWISE_API_KEY`.

## 6. Demo profile

| Variable | Default | Purpose |
|---|---|---|
| `DRIFTWISE_SIMULATOR_MODEL` | `iris-classifier` | Model the `simulator` service sends traffic to. |
| `DRIFTWISE_SIMULATOR_ARGS` | *(empty)* | Extra flags appended to `driftwise simulate <model> --forever --n 20 --interval 10` (20 predictions every 10 s, ≈ 7,000 an hour). Later flags win, e.g. `--n 50 --drift 0.3` (see `driftwise simulate --help`). |

## 7. Frontend build and dev server

| Variable / argument | Where | Purpose |
|---|---|---|
| `BUILD_MODE` | Docker build arg (`docker/frontend.Dockerfile`) | `production` (default, real API) or `demo` (mock API baked in, no backend needed). |
| `DRIFTWISE_API_URL` | `npm run dev` | Target of the Vite dev proxy for `/api`, `/healthz`, `/readyz`, `/metrics` (default `http://localhost:8000`; the dev override sets `http://api:8000`). |
| `VITE_API_MOCK` | `npm run dev:mock` / `build:demo` | Starts the in-browser mock API (MSW). Set automatically by the `mock` and `demo` modes. |
| `VITE_BASE` | Vite build | Public base path when the console is served from a sub-path, for example a [static demo](deployment.md#static-demo) on GitHub Pages. |

## 8. Image build options

| Option | Images | Purpose |
|---|---|---|
| `--secret id=extra_ca,src=<ca.pem>` | all three | Extra CA bundle for builds behind a TLS-intercepting corporate proxy. Mounted only during the build; never stored in a layer. With compose, add `build.secrets` in an override file. |
| `--build-arg VERSION=… --build-arg VCS_REF=…` | all three | Fill the OCI `version`/`revision` labels (the release workflow does this). |
| `--build-arg PYTHON_VERSION=3.12` | backend, mlflow | Python base image version. |
| `--build-arg NODE_VERSION=22`, `NGINX_VERSION=1.31` | frontend | Node build image and nginx runtime versions. |

---

## Rotating the encryption key

Stored secrets (the AI provider's key, the Vertex AI `service.json`) are Fernet tokens
(AES-128-CBC with HMAC-SHA256). Their key is derived with HKDF-SHA256 from
`DRIFTWISE_ENCRYPTION_KEY`, or from `DRIFTWISE_SECRET_KEY` while that is empty. Reading tries
every configured key; writing always uses the current one.

1. Put the new key in `DRIFTWISE_ENCRYPTION_KEY` and the old one in
   `DRIFTWISE_ENCRYPTION_OLD_KEYS`. When you set a dedicated key for the first time, the old one
   is `DRIFTWISE_SECRET_KEY`, which is always tried, so `DRIFTWISE_ENCRYPTION_OLD_KEYS` can stay
   empty.
2. Restart the API and the worker, then re-encrypt:
   `docker compose exec api driftwise rotate-secrets`. On Kubernetes the two keys are chart values;
   see [the Kubernetes guide](kubernetes.md#encryption-key).
3. Remove the old key from `DRIFTWISE_ENCRYPTION_OLD_KEYS` and restart again.

A key that is lost cannot be recovered: an admin enters the AI key again under
**Settings → AI**, which shows a warning while a stored key cannot be read.

---

## Production checklist

1. `cp .env.example .env`, then set `DRIFTWISE_ENVIRONMENT=production`.
2. Generate a new `DRIFTWISE_SECRET_KEY` (48+ random characters), and a separate
   `DRIFTWISE_ENCRYPTION_KEY` if you will connect an AI service.
3. Change `DRIFTWISE_ADMIN_PASSWORD`, `POSTGRES_PASSWORD` and `DRIFTWISE_OBJECT_STORE_SECRET_KEY`
   **before the first start** (Postgres reads its credentials only when its volume is created).
4. Keep `DRIFTWISE_BIND_ADDRESS=127.0.0.1` and put a TLS reverse proxy in front of the web
   console ([deployment guide](deployment.md#tls-with-caddy)).
5. Set `DRIFTWISE_DEMO_MODE=false` and do not enable the `demo` profile.
6. Set `DRIFTWISE_PUBLIC_URL` to the console's public address (links in alerts), and
   `DRIFTWISE_MLFLOW_UI_URL` / `DRIFTWISE_OBJECT_STORE_CONSOLE_URL` to how operators reach
   those UIs (often an SSH tunnel), and never expose MLflow or the object storage console
   unauthenticated.
7. Pin images: `DRIFTWISE_IMAGE_TAG=<release>`; keep `DRIFTWISE_OBJECT_STORE_IMAGE` on a release
   tag (never `latest`).
8. Shorten `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES` if your policy requires it.
9. Schedule backups ([deployment guide](deployment.md#backups-and-restore)).
