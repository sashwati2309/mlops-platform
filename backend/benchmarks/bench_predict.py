"""Single-row prediction latency: in-process (``TestClient``) or over HTTP against a server.

    python -m benchmarks.bench_predict --requests 200                       # in-process
    python -m benchmarks.bench_predict --requests 200 --url http://127.0.0.1:8000

Reports client-observed p50/p95/mean per model plus the server-side inference time the API
returns (``latency_ms``). Uses the demo models (random forest and logistic regression).
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any

import httpx

MODELS = {
    "iris-classifier": {
        "sepal_length": 5.9,
        "sepal_width": 3.0,
        "petal_length": 4.2,
        "petal_width": 1.5,
    },
}


def _breast_cancer_row(client: Any, headers: dict[str, str]) -> dict[str, float]:
    detail = client.get("/api/v1/models/breast-cancer-screening", headers=headers).json()
    return {f["name"]: 1.0 for f in detail["schema"]["features"]}


def _measure(
    client: Any, headers: dict[str, str], model: str, row: dict[str, float], n: int
) -> dict[str, Any]:
    url = f"/api/v1/models/{model}/predict"
    for _ in range(10):  # warm-up: loads the champion, primes caches
        client.post(url, json={"instances": [row]}, headers=headers)
    wall, server = [], []
    for _ in range(n):
        started = time.perf_counter()
        response = client.post(url, json={"instances": [row]}, headers=headers)
        wall.append((time.perf_counter() - started) * 1000)
        response.raise_for_status()
        server.append(response.json()["latency_ms"])
    wall.sort()
    return {
        "model": model,
        "algorithm": client.get(f"/api/v1/models/{model}", headers=headers).json()["champion"][
            "algorithm"
        ],
        "p50_ms": round(statistics.median(wall), 2),
        "p95_ms": round(wall[int(len(wall) * 0.95) - 1], 2),
        "mean_ms": round(statistics.fmean(wall), 2),
        "inference_p50_ms": round(statistics.median(server), 2),
    }


def run(client: Any, password: str, email: str, n: int) -> list[dict[str, Any]]:
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()[
        "access_token"
    ]
    headers = {"Authorization": f"Bearer {token}"}
    rows = dict(MODELS)
    rows["breast-cancer-screening"] = _breast_cancer_row(client, headers)
    return [_measure(client, headers, model, row, n) for model, row in rows.items()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--url", help="Base URL of a running API (default: in-process)")
    parser.add_argument("--email", default="admin@driftwise.dev")
    parser.add_argument("--password", default=None)
    args = parser.parse_args()
    if args.url:
        with httpx.Client(base_url=args.url, timeout=30) as client:
            results = run(client, args.password or "driftwise", args.email, args.requests)
    else:
        from fastapi.testclient import TestClient

        from driftwise.api.app import create_app
        from driftwise.config import get_settings

        settings = get_settings()
        with TestClient(create_app(settings)) as client:
            results = run(
                client, args.password or settings.bootstrap_password, args.email, args.requests
            )
    print("model                     algorithm            p50_ms  p95_ms  mean_ms  inference_p50")
    for r in results:
        print(
            f"{r['model']:<25} {r['algorithm']:<20} {r['p50_ms']:>6}  {r['p95_ms']:>6}  "
            f"{r['mean_ms']:>7}  {r['inference_p50_ms']:>13}"
        )


if __name__ == "__main__":
    main()
