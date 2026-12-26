# ADR 0005: Postgres for state, S3-compatible object storage, SQLite for dev

* Status: Accepted (amended 2026-12-20: the bundled object store is RustFS instead of MinIO)
* Date: 2026-12-20

<!-- The file name keeps its original slug so existing links stay valid. -->

## Context
The legacy stack stored MLflow metadata in SQLite inside a bind mount with a Windows-only path and
kept artifacts on the local filesystem. That does not survive concurrent writers (API, worker,
MLflow server), does not move between machines, and looks nothing like a production deployment,
where state lives in a managed database and artifacts in object storage.

## Decision
* **State:** the compose stack runs **Postgres 16** with two databases — `driftwise` (the
  application) and `mlflow` (tracking and registry metadata).
* **Artifacts:** MLflow stores model artifacts in an **S3-compatible object store**, reached only
  through the plain S3 API (`MLFLOW_S3_ENDPOINT_URL`, boto3). Compose bundles one as the
  `objectstore` service and a one-shot `objectstore-init` that creates the bucket. The bundled
  server was MinIO when this ADR was written and is **RustFS** since the update below; any S3
  service (AWS S3, Cloudflare R2, MinIO, …) is a configuration change.
* **Dev mode:** without Docker everything falls back to **SQLite** files and a local artifact
  directory under `.driftwise/` (`driftwise dev`), so the product runs with zero services.

## Consequences
* Portable named volumes, safe concurrent access, and the same database and storage model as a
  production deployment.
* A zero-dependency dev mode; the test suite runs on both SQLite and Postgres (CI covers both).
* Coupling to a storage vendor is limited to the compose service definition: Driftwise and MLflow
  speak S3, which is what made the switch below a small, contained change.

## Update (2026-12-20): RustFS replaces MinIO

**Context.** MinIO stopped publishing Community Edition container images in October 2025, and
its open-source repository was archived in 2026. Depending on it would leave a 2026 project on an
unmaintained, unpatched image, with no supported way for a new user to pull it.

**Decision.** The compose service is now a generic `objectstore` (plus the one-shot
`objectstore-init`), and its default image is [RustFS](https://github.com/rustfs/rustfs)
(`rustfs/rustfs`, Apache-2.0, S3-compatible), pinned to a release tag (`1.1.0`). Configuration
uses provider-neutral names (`DRIFTWISE_OBJECT_STORE_*`), and the console's System page links to
the "Object storage console" (`object_store_console_url`).

* The bucket is still created through the plain S3 API by `docker/mlflow/create_bucket.py`
  (boto3), so nothing in Driftwise depends on a vendor CLI.
* The image is swappable with `DRIFTWISE_OBJECT_STORE_IMAGE` and
  `DRIFTWISE_OBJECT_STORE_HEALTHCHECK`; credentials are passed under both RustFS and MinIO
  variable names, so MinIO remains a configuration change. Any external S3 service works via
  `DRIFTWISE_OBJECT_STORE_ENDPOINT` (see [Object storage](../configuration.md#object-storage)).
* The backend still reads the old `DRIFTWISE_MINIO_CONSOLE_URL` as a deprecated alias.

**Alternatives considered.** SeaweedFS and Garage (both capable, but heavier to configure for a
single-node demo), a plain filesystem artifact store (would drop the realistic S3 path that
production deployments use), and keeping MinIO from `quay.io` (no longer published).

**Consequences.** A maintained, permissively licensed default with an S3 API that MLflow and
boto3 use unchanged; RustFS's web console lives under `/rustfs/console/` on port 9001. The
RustFS image is larger than MinIO's was (~1.1 GB uncompressed), which only affects the first
pull.
