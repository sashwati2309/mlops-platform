"""The client: one method per call that programs use, and ``request`` for the rest."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Mapping
from types import TracebackType
from typing import Any, Self, cast
from urllib.parse import quote

import httpx

from driftwise_client.errors import ApiError, ConnectionFailedError, DriftwiseError
from driftwise_client.types import Job, ModelSummary, PredictResponse

API_PREFIX = "/api/v1"
RETRY_STATUS = frozenset({429, 502, 503, 504})
MAX_WAIT_S = 30.0


class Client:
    """Talks to one Driftwise server. Use it in a ``with`` block, or call :meth:`close`.

    ``url`` and ``api_key`` default to ``DRIFTWISE_API_URL`` and ``DRIFTWISE_API_KEY``. Calls that
    only read are repeated up to ``retries`` times when the server is busy or unreachable. Calls
    that write are never repeated, because the first one may have worked. One client can be shared
    by several threads.
    """

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float = 30.0,
        retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        url = (url or os.environ.get("DRIFTWISE_API_URL") or "http://localhost:8000").rstrip("/")
        api_key = api_key or os.environ.get("DRIFTWISE_API_KEY")
        if not api_key:
            raise DriftwiseError("No API key: pass api_key or set DRIFTWISE_API_KEY")
        if not url.startswith(("http://", "https://")):
            raise DriftwiseError(f"The address must start with http:// or https://, not {url!r}")
        self.url = url.removesuffix(API_PREFIX)
        self._retries = retries
        # Redirects are not followed: the key must not travel to another host.
        self._http = httpx.Client(
            base_url=self.url + API_PREFIX,
            headers={"X-API-Key": api_key.strip()},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:  # never the key
        return f"Client({self.url!r})"

    # ------------------------------------------------------------------- any call
    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
    ) -> Any:
        """Call any route, for example ``request("POST", "/models/iris/rollback")``.

        ``path`` starts after ``/api/v1``. Raises :class:`ApiError` when the API refuses and
        :class:`ConnectionFailedError` when there is no answer.
        """
        params = {k: v for k, v in (params or {}).items() if v is not None}
        attempts = 1 + (self._retries if method.upper() == "GET" else 0)
        for attempt in range(1, attempts + 1):
            wait = 0.5 * 2 ** (attempt - 1)
            try:
                response = self._http.request(method, path, params=params, json=json)
            except httpx.TransportError as exc:
                if attempt == attempts:
                    raise ConnectionFailedError(
                        f"No answer from {self.url}: {exc or type(exc).__name__}"
                    ) from exc
            else:
                if response.status_code not in RETRY_STATUS or attempt == attempts:
                    return self._read(response)
                wait = _retry_after(response) or wait
            time.sleep(min(wait, MAX_WAIT_S))
        raise AssertionError("unreachable")  # pragma: no cover

    def _read(self, response: httpx.Response) -> Any:
        if response.status_code == 204:
            return None
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.is_success and body is not None:
            return body
        error = body.get("error") if isinstance(body, dict) else None
        if not isinstance(error, dict):  # a proxy, or not Driftwise at all
            raise ApiError(
                response.status_code,
                "unexpected_response",
                f"{self.url} did not answer like Driftwise; check the address",
            )
        raise ApiError(
            response.status_code,
            str(error.get("code", "error")),
            str(error.get("message", "The request failed")),
            error.get("details"),
            response.headers.get("X-Request-ID"),
        )

    def _get(self, path: str, **params: Any) -> Any:
        return self.request("GET", path, params=params)

    # ------------------------------------------------------------- predict and label
    def predict(
        self,
        model: str,
        instances: Iterable[Mapping[str, float]],
        *,
        return_probabilities: bool = True,
    ) -> PredictResponse:
        """Score up to 1,000 rows with the champion. Keep each ``id`` to send feedback later."""
        body = {
            "instances": [dict(row) for row in instances],
            "return_probabilities": return_probabilities,
        }
        return cast(
            PredictResponse, self.request("POST", f"/models/{_q(model)}/predict", json=body)
        )

    def send_feedback(self, prediction_id: str, label: str | int) -> dict[str, Any]:
        """Tell what was right for one prediction: a class name, or its index."""
        return cast(
            dict[str, Any],
            self.request(
                "POST", f"/predictions/{_q(prediction_id)}/feedback", json={"label": label}
            ),
        )

    def send_feedback_many(self, model: str, labels: Mapping[str, str | int]) -> int:
        """Label up to 5,000 predictions at once, as ``{prediction_id: label}``."""
        items = [{"prediction_id": i, "label": label} for i, label in labels.items()]
        done = self.request("POST", f"/models/{_q(model)}/feedback", json={"items": items})
        return int(done["updated"])

    def predictions(
        self, model: str, *, labeled: bool | None = None, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        """The prediction log, newest first: ``{"items": [...], "total": n}``."""
        return cast(
            dict[str, Any],
            self._get(
                f"/models/{_q(model)}/predictions", labeled=labeled, limit=limit, offset=offset
            ),
        )

    # ------------------------------------------------------------------------ models
    def models(self, *, archived: bool = False) -> list[ModelSummary]:
        return cast(list[ModelSummary], self._get("/models", archived=archived))

    def model(self, name: str) -> dict[str, Any]:
        """Summary, input schema and automation policy of one model."""
        return cast(dict[str, Any], self._get(f"/models/{_q(name)}"))

    def versions(self, model: str) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._get(f"/models/{_q(model)}/versions"))

    def compare(self, model: str, versions: Iterable[int]) -> list[dict[str, Any]]:
        """Details of several versions side by side."""
        joined = ",".join(str(int(v)) for v in versions)
        found = self._get(f"/models/{_q(model)}/compare", versions=joined)
        return cast(list[dict[str, Any]], found["versions"])

    # ------------------------------------------------------------------ jobs and drift
    def train(self, model: str, **params: Any) -> Job:
        """Queue a training job (needs a key with ``full`` access)."""
        body = {"type": "train", "model_name": model, "params": params}
        return cast(Job, self.request("POST", "/jobs", json=body))

    def check_drift(self, model: str, **params: Any) -> Job:
        """Queue a drift check (needs a key with ``full`` access)."""
        return cast(Job, self.request("POST", f"/models/{_q(model)}/drift/check", json=params))

    def job(self, job_id: int) -> Job:
        return cast(Job, self._get(f"/jobs/{int(job_id)}"))

    def wait_for_job(self, job_id: int, *, timeout: float = 600.0, poll: float = 1.0) -> Job:
        """Wait until a job ends, whatever its result: look at ``status``."""
        deadline = time.monotonic() + timeout
        while True:
            job = self.job(job_id)
            if job["status"] not in ("queued", "running"):
                return job
            if time.monotonic() >= deadline:
                raise DriftwiseError(f"Job {job_id} is still {job['status']} after {timeout:g} s")
            time.sleep(poll)

    def drift_reports(self, model: str, *, limit: int = 50) -> list[dict[str, Any]]:
        return cast(
            list[dict[str, Any]], self._get(f"/models/{_q(model)}/drift/reports", limit=limit)
        )

    def drift_report(self, report_id: int) -> dict[str, Any]:
        return cast(dict[str, Any], self._get(f"/drift/reports/{int(report_id)}"))


def _q(segment: str) -> str:
    """A name as one path segment: ``a/b`` must not reach another route."""
    if segment in ("", ".", ".."):
        raise DriftwiseError(f"{segment!r} is not a valid name")
    return quote(segment, safe="")


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return max(0.0, float(response.headers["Retry-After"]))
    except (KeyError, ValueError):
        return None
