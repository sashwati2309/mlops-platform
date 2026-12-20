"""Create the MLflow artifact bucket in an S3-compatible store, idempotently.

Run once by the ``objectstore-init`` service in docker-compose.yml before the
MLflow server starts. Works with RustFS (the default), MinIO and any other
S3-compatible store (AWS S3, SeaweedFS, Garage, ...) because it only speaks the
S3 API via boto3.

Environment:
    MLFLOW_S3_ENDPOINT_URL   S3 endpoint, e.g. http://objectstore:9000 (empty = AWS)
    AWS_ACCESS_KEY_ID        access key
    AWS_SECRET_ACCESS_KEY    secret key
    AWS_DEFAULT_REGION       region (default us-east-1)
    MLFLOW_ARTIFACT_BUCKET   bucket name (default mlflow-artifacts)
    BUCKET_INIT_TIMEOUT      seconds to wait for the endpoint (default 120)

Exit code 0 when the bucket exists (created now or earlier), 1 otherwise.
"""

from __future__ import annotations

import os
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


def log(message: str) -> None:
    print(f"[bucket-init] {message}", flush=True)


def main() -> int:
    endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL") or None
    bucket = os.environ.get("MLFLOW_ARTIFACT_BUCKET", "mlflow-artifacts")
    region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    timeout = float(os.environ.get("BUCKET_INIT_TIMEOUT", "120"))

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 2, "mode": "standard"},
            connect_timeout=3,
            read_timeout=10,
        ),
    )

    target = endpoint or "AWS S3"
    log(f"waiting for {target} (timeout {timeout:.0f}s)")
    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        attempt += 1
        try:
            s3.list_buckets()
            break
        except (BotoCoreError, ClientError) as exc:
            if time.monotonic() >= deadline:
                log(f"giving up after {attempt} attempts: {exc}")
                return 1
            time.sleep(min(2.0, max(0.5, deadline - time.monotonic())))

    try:
        s3.head_bucket(Bucket=bucket)
        log(f"bucket '{bucket}' already exists - nothing to do")
        return 0
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in {"404", "NoSuchBucket", "NotFound"}:
            log(f"cannot inspect bucket '{bucket}': {exc}")
            return 1

    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region}
            )
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            log(f"bucket '{bucket}' was created concurrently - ok")
            return 0
        log(f"failed to create bucket '{bucket}': {exc}")
        return 1

    log(f"created bucket '{bucket}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
