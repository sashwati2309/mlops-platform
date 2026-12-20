"""Time the read-heavy API endpoints in-process (``TestClient``) against the configured DB.

    python -m benchmarks.bench_api --repeat 15 [--json results.json]

Prints the median and p95 wall time per endpoint (milliseconds, after two warm-up calls).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

from fastapi.testclient import TestClient

from driftwise.api.app import create_app
from driftwise.config import get_settings


def endpoints(model: str) -> list[tuple[str, str]]:
    m = f"/api/v1/models/{model}"
    return [
        ("overview", "/api/v1/overview"),
        ("models list", "/api/v1/models"),
        ("traffic 24h", f"{m}/traffic?hours=24&bucket_minutes=60"),
        ("traffic 7d", f"{m}/traffic?hours=168&bucket_minutes=60"),
        ("predictions page 1", f"{m}/predictions?limit=50"),
        ("predictions labelled", f"{m}/predictions?limit=50&labeled=true"),
        ("predictions offset 20k", f"{m}/predictions?limit=50&offset=20000"),
        ("performance 14d", f"{m}/performance?days=14"),
        ("events page 1", "/api/v1/events?limit=50"),
        ("events by model", f"/api/v1/events?model={model}&limit=50"),
        ("events drift.*", "/api/v1/events?type=drift.&limit=50"),
        ("monitoring summary", "/api/v1/monitoring/summary"),
        ("drift timeline 30d", f"{m}/drift/timeline?days=30"),
        ("drift reports", f"{m}/drift/reports?limit=50"),
        ("jobs page 1", "/api/v1/jobs?limit=50"),
    ]


def run(repeat: int, model: str) -> list[dict[str, Any]]:
    settings = get_settings()
    results = []
    with TestClient(create_app(settings)) as client:
        token = client.post(
            "/api/v1/auth/login",
            json={"email": settings.admin_email, "password": settings.bootstrap_password},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        for label, path in endpoints(model):
            timings = []
            for i in range(repeat + 2):
                started = time.perf_counter()
                response = client.get(path, headers=headers)
                elapsed = (time.perf_counter() - started) * 1000
                if response.status_code != 200:
                    raise SystemExit(f"{path} -> {response.status_code}: {response.text[:200]}")
                if i >= 2:
                    timings.append(elapsed)
            timings.sort()
            results.append(
                {
                    "endpoint": label,
                    "path": path,
                    "median_ms": round(statistics.median(timings), 1),
                    "p95_ms": round(timings[min(len(timings) - 1, int(len(timings) * 0.95))], 1),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--model", default="iris-classifier")
    parser.add_argument("--json", dest="json_path")
    args = parser.parse_args()
    results = run(args.repeat, args.model)
    width = max(len(r["endpoint"]) for r in results)
    print(f"{'endpoint'.ljust(width)}  median_ms  p95_ms")
    for r in results:
        print(f"{r['endpoint'].ljust(width)}  {r['median_ms']:>9}  {r['p95_ms']:>6}")
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
