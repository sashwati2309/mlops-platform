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
| `DRIFTWISE_ADMIN_EMAIL` | `admin@driftwise.dev` | api | Bootstrap admin, created only when the user table is empty. Use a real mailbox. |
| `DRIFTWISE_ADMIN_PASSWORD` | `driftwise` | api | **Required.** Only used for the bootstrap; change it in the console afterwards too. |
| `POSTGRES_USER` | `driftwise` | postgres, api, worker, mlflow | Read once, when the `pgdata` volume is first created. |
| `POSTGRES_PASSWORD` | `driftwise-dev-password` | postgres, api, worker, mlflow | **Change.** Read once at volume creation — to rotate later, run `ALTER USER` in Postgres *and* update `.env`. Use URL-safe characters (letters, digits, `-_.`) because it is embedded in connection URLs. |
| `POSTGRES_DB` | `driftwise` | postgres, api, worker | Application database. MLflow always uses a separate database named `mlflow` (created by `docker/postgres/init.sql`). |
| `MINIO_ROOT_USER` | `driftwise` | minio, minio-init, mlflow, api, worker | Also used as the S3 access key (`AWS_ACCESS_KEY_ID`). |
| `MINIO_ROOT_PASSWORD` | `driftwise-dev-password` | minio, minio-init, mlflow, api, worker | **Change.** At least 8 characters (MinIO rule). Used as `AWS_SECRET_ACCESS_KEY`. |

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
| `DRIFTWISE_MLFLOW_UI_URL` | `http://localhost:5000` | `http://localhost:5000` | Link to the MLflow UI shown in the console. Set your public URL (or leave it pointing at an SSH tunnel). |
| `DRIFTWISE_MINIO_CONSOLE_URL` | `http://localhost:9001` | `http://localhost:9001` | Link to the MinIO console shown in the console. |
| `DRIFTWISE_DATA_DIR` | `/data/datasets` (volume `driftwise-data`, shared by api and worker) | `./.driftwise/data` | Uploaded datasets and reference CSVs. |
| `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES` | `720` | `720` | Lifetime of a console login. Shorter is safer (e.g. `120`). |
| `DRIFTWISE_CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | same | Comma-separated origins allowed to call the API from a browser. The console on port 3000 is same-origin through nginx and does not need CORS; list only other front-ends. Never `*`. |
| `DRIFTWISE_RUN_WORKER_IN_PROCESS` | `false` (fixed: the `worker` service does the work) | `false` | `driftwise dev` sets it to `true`. |
| `DRIFTWISE_WORKER_POLL_SECONDS` | `2.0` | `2.0` | How often the worker looks for queued jobs. |
| `DRIFTWISE_SCHEDULER_TICK_SECONDS` | `30` | `30` | How often the scheduler evaluates drift-check policies. |
| `DRIFTWISE_MODEL_CACHE_TTL_SECONDS` | `15` | `15` | How quickly serving notices a newly promoted champion. |
| `DRIFTWISE_DEMO_MODE` | `false` (`make demo` sets `true`) | `false` | Shows the demo banner and demo credentials hint. Keep `false` in production. |
| `DRIFTWISE_LOG_LEVEL` | `INFO` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `DRIFTWISE_LOG_JSON` | `true` | `false` (image default `true`) | One JSON object per log line — what log shippers (Loki, CloudWatch, Datadog) expect. |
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
| `MLFLOW_ARTIFACT_BUCKET` | `mlflow-artifacts` | minio-init, mlflow | Created automatically and idempotently by `minio-init`. |
| `MLFLOW_WORKERS` | `2` | mlflow | Server worker processes. Each uses ~150–250 MB of RAM. |
| `MLFLOW_ALLOWED_HOSTS` | `mlflow,mlflow:*,localhost,localhost:*,127.0.0.1,127.0.0.1:*` | mlflow | Host headers MLflow 3 accepts (fnmatch patterns, DNS-rebinding protection). Keep `mlflow` and `mlflow:*` — the api and worker use them. Add your public hostname if you expose the MLflow UI. |
| `MLFLOW_CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:5000,http://localhost:5173` | mlflow | Browser origins allowed to make state-changing calls to MLflow. |
| `DRIFTWISE_MINIO_IMAGE` | `quay.io/minio/minio:latest` | minio | Object-store image. MinIO stopped publishing community images to Docker Hub in 2025; `quay.io` is its upstream registry. Pin a `RELEASE.*` tag for reproducible deployments. Any S3-compatible server that accepts `server /data --console-address :9001` and the same root-credential variables is a drop-in; for others, override the `minio` service in `docker-compose.override.yml`. |

Passed through to the backend and MLflow untouched (standard MLflow / AWS variables):

| Variable | Compose value | Purpose |
|---|---|---|
| `MLFLOW_S3_ENDPOINT_URL` | `http://minio:9000` | S3 endpoint for boto3. Leave empty to use AWS S3 itself. |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` | S3 credentials. In production prefer a dedicated MinIO user with access to the bucket only. |
| `AWS_DEFAULT_REGION` | `us-east-1` | Region for request signing. |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | `60` | Seconds the backend waits for the MLflow server. |
| `BUCKET_INIT_TIMEOUT` | `120` | Seconds `minio-init` waits for the object store before failing. |

## 4. Web console container (nginx)

| Variable | Default | Purpose |
|---|---|---|
| `DRIFTWISE_API_UPSTREAM` | `api:8000` | `host:port` that `/api`, `/healthz`, `/readyz` and `/metrics` are proxied to. Resolved at request time, so the console starts before the API. |
| `DRIFTWISE_MAX_UPLOAD_SIZE` | `100m` | Largest request body (dataset uploads). nginx size syntax. |
| `DRIFTWISE_CSP` | `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; manifest-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'` | Content-Security-Policy header. Widen only if you add third-party resources (analytics, CDN fonts). Set in `docker-compose.override.yml`. |
| `NGINX_ENTRYPOINT_LOCAL_RESOLVERS` | `1` | Lets the entrypoint copy the container's DNS servers into the config (needed for lazy upstream resolution). |

## 5. Host ports and images

| Variable | Default | Purpose |
|---|---|---|
| `DRIFTWISE_BIND_ADDRESS` | `127.0.0.1` | Interface every published port binds to. `127.0.0.1` keeps the stack private to this machine. Use `0.0.0.0` only behind a firewall or TLS proxy. |
| `DRIFTWISE_WEB_PORT` | `3000` | Web console (and API through it). |
| `DRIFTWISE_API_PORT` | `8000` | API directly (Swagger UI at `/api/docs`). |
| `DRIFTWISE_MLFLOW_PORT` | `5000` | MLflow UI. **No authentication** — keep private. |
| `DRIFTWISE_MINIO_API_PORT` | `9000` | S3 API. |
| `DRIFTWISE_MINIO_CONSOLE_PORT` | `9001` | MinIO web console. |
| `DRIFTWISE_IMAGE_PREFIX` | `driftwise` | Image repository prefix. Set to `ghcr.io/<owner>/<repo>` to run published release images. |
| `DRIFTWISE_IMAGE_TAG` | `local` | Image tag, e.g. `1.0.0` for a release. |
| `COMPOSE_PROJECT_NAME` | `driftwise` (from `name:` in the compose file) | Prefix for containers, networks and volumes. Change it to run two isolated stacks side by side. |

## 6. Demo profile

| Variable | Default | Purpose |
|---|---|---|
| `DRIFTWISE_SIMULATOR_MODEL` | `iris-classifier` | Model the `simulator` service sends traffic to. |
| `DRIFTWISE_SIMULATOR_ARGS` | *(empty)* | Extra flags appended to `driftwise simulate <model> --forever` (see `driftwise simulate --help`). |

## 7. Frontend build and dev server

| Variable / argument | Where | Purpose |
|---|---|---|
| `BUILD_MODE` | Docker build arg (`docker/frontend.Dockerfile`) | `production` (default, real API) or `demo` (mock API baked in, no backend needed). |
| `DRIFTWISE_API_URL` | `npm run dev` | Target of the Vite dev proxy for `/api`, `/healthz`, `/readyz`, `/metrics` (default `http://localhost:8000`; the dev override sets `http://api:8000`). |
| `VITE_API_MOCK` | `npm run dev:mock` / `build:demo` | Starts the in-browser mock API (MSW). Set automatically by the `mock` and `demo` modes. |
| `VITE_BASE` | Vite build | Public base path when the console is served from a sub-path. |

## 8. Image build options

| Option | Images | Purpose |
|---|---|---|
| `--secret id=extra_ca,src=<ca.pem>` | all three | Extra CA bundle for builds behind a TLS-intercepting corporate proxy. Mounted only during the build; never stored in a layer. With compose, add `build.secrets` in an override file. |
| `--build-arg VERSION=… --build-arg VCS_REF=…` | all three | Fill the OCI `version`/`revision` labels (the release workflow does this). |
| `--build-arg PYTHON_VERSION=3.12` | backend, mlflow | Python base image version. |
| `--build-arg NODE_VERSION=22`, `NGINX_VERSION=1.31` | frontend | Node build image and nginx runtime versions. |

---

## Production checklist

1. `cp .env.example .env`, then set `DRIFTWISE_ENVIRONMENT=production`.
2. Generate a new `DRIFTWISE_SECRET_KEY` (48+ random characters).
3. Change `DRIFTWISE_ADMIN_PASSWORD`, `POSTGRES_PASSWORD` and `MINIO_ROOT_PASSWORD` **before
   the first start** (Postgres and MinIO read their credentials when their volume is created).
4. Keep `DRIFTWISE_BIND_ADDRESS=127.0.0.1` and put a TLS reverse proxy in front of the web
   console ([deployment guide](deployment.md#tls-with-caddy)).
5. Set `DRIFTWISE_DEMO_MODE=false` and do not enable the `demo` profile.
6. Set `DRIFTWISE_MLFLOW_UI_URL` / `DRIFTWISE_MINIO_CONSOLE_URL` to how operators reach those
   UIs (often an SSH tunnel), and never expose MLflow or the MinIO console unauthenticated.
7. Pin images: `DRIFTWISE_IMAGE_TAG=<release>` and a `RELEASE.*` tag in `DRIFTWISE_MINIO_IMAGE`.
8. Shorten `DRIFTWISE_ACCESS_TOKEN_EXPIRE_MINUTES` if your policy requires it.
9. Schedule backups ([deployment guide](deployment.md#backups-and-restore)).
