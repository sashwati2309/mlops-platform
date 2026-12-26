"""Unit tests for create_bucket.py (run: pytest docker/mlflow)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

SCRIPT = Path(__file__).with_name("create_bucket.py")


def load_module():
    spec = importlib.util.spec_from_file_location("create_bucket", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_S3_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("MLFLOW_ARTIFACT_BUCKET", "mlflow-artifacts")
    monkeypatch.setenv("BUCKET_INIT_TIMEOUT", "5")


@mock_aws
def test_creates_missing_bucket(aws_env: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert load_module().main() == 0
    names = [b["Name"] for b in boto3.client("s3").list_buckets()["Buckets"]]
    assert names == ["mlflow-artifacts"]
    assert "created bucket 'mlflow-artifacts'" in capsys.readouterr().out


@mock_aws
def test_is_idempotent(aws_env: None, capsys: pytest.CaptureFixture[str]) -> None:
    module = load_module()
    assert module.main() == 0
    assert module.main() == 0
    assert "already exists" in capsys.readouterr().out
    assert len(boto3.client("s3").list_buckets()["Buckets"]) == 1


@mock_aws
def test_honours_custom_bucket_and_region(aws_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_ARTIFACT_BUCKET", "team-artifacts")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    assert load_module().main() == 0
    s3 = boto3.client("s3", region_name="eu-west-1")
    location = s3.get_bucket_location(Bucket="team-artifacts")["LocationConstraint"]
    assert location == "eu-west-1"


def test_gives_up_when_endpoint_is_unreachable(
    aws_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Port 9 (discard) on localhost: connection refused immediately.
    monkeypatch.setenv("MLFLOW_S3_ENDPOINT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("BUCKET_INIT_TIMEOUT", "1")
    assert load_module().main() == 1
    assert "giving up" in capsys.readouterr().out
