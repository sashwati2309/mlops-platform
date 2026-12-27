"""Alert channels: matching, the outbox, delivery with retries, and the admin API."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
from collections.abc import Iterator
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from sqlalchemy import func, select

from driftwise.db.base import utcnow
from driftwise.db.models import AlertChannel, AlertDelivery, Event
from driftwise.services import alert_channels, alerts, events

API = "/api/v1/alert-channels"


class Receiver:
    """A real HTTP server that records what it is sent and answers ``status``."""

    def __init__(self) -> None:
        self.requests: list[tuple[dict[str, str], bytes]] = []
        self.status = 200
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append((dict(self.headers), body))
                self.send_response(outer.status)
                if 300 <= outer.status < 400:
                    self.send_header("Location", "/elsewhere")
                self.end_headers()
                self.wfile.write(b"internal details")

            def log_message(self, *_: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hooks/very-secret-token-1234"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(body) for _, body in self.requests]


@pytest.fixture
def receiver(monkeypatch: pytest.MonkeyPatch) -> Iterator[Receiver]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    r = Receiver()
    yield r
    r.server.shutdown()
    r.server.server_close()


def _channel(ctx: Any, url: str, **values: Any) -> int:
    with ctx.db.session() as s:
        body = {"name": "ops", "url": url, "min_severity": "info", **values}
        channel = alert_channels.create_channel(s, body, actor="t")
        # Its own "channel created" event is not part of these tests.
        for delivery in s.scalars(select(AlertDelivery)):
            s.delete(delivery)
        s.commit()
        return channel.id


def _emit(ctx: Any, type: str = "drift.detected", severity: str = "warning", **kw: Any) -> int:
    with ctx.db.session() as s:
        return events.emit(s, type, kw.pop("title", "Drift"), severity=severity, **kw).id


def _deliveries(ctx: Any) -> list[AlertDelivery]:
    with ctx.db.session() as s:
        return list(s.scalars(select(AlertDelivery).order_by(AlertDelivery.id)))


def _make_due(ctx: Any) -> None:
    with ctx.db.session() as s:
        for d in s.scalars(select(AlertDelivery).where(AlertDelivery.status == "pending")):
            d.next_attempt_at = utcnow() - timedelta(seconds=1)
        s.commit()


# ----------------------------------------------------------------------------- matching
@pytest.mark.parametrize(
    ("min_severity", "types", "event", "severity", "expected"),
    [
        ("info", [], "model.promoted", "success", True),
        ("warning", [], "model.promoted", "success", False),
        ("warning", [], "drift.detected", "warning", True),
        ("error", [], "drift.detected", "warning", False),
        ("error", [], "job.failed", "error", True),
        ("info", ["drift."], "drift.cleared", "success", True),
        ("info", ["drift."], "job.failed", "error", False),
        ("info", ["job.failed"], "job.failed", "error", True),
        ("info", ["model.trained"], "model.promoted", "success", False),
    ],
)
def test_matching(
    min_severity: str, types: list[str], event: str, severity: str, expected: bool
) -> None:
    channel = AlertChannel(min_severity=min_severity, event_types=types)
    assert alerts.matches(channel, event, severity) is expected


# ----------------------------------------------------------------------------- outbox
def test_alert_belongs_to_the_transaction_of_its_event(ctx: Any, receiver: Receiver) -> None:
    _channel(ctx, receiver.url)
    with ctx.db.session() as s:
        events.emit(s, "drift.detected", "Drift", severity="warning", commit=False)
        s.rollback()
    assert _deliveries(ctx) == []
    _emit(ctx)
    assert len(_deliveries(ctx)) == 1


def test_replayed_history_and_disabled_channels_send_nothing(ctx: Any, receiver: Receiver) -> None:
    _channel(ctx, receiver.url, enabled=False)
    _emit(ctx)
    _channel(ctx, receiver.url)
    _emit(ctx, created_at=utcnow() - timedelta(days=3))
    assert _deliveries(ctx) == []


# ----------------------------------------------------------------------------- delivery
def test_generic_webhook_is_signed_and_carries_the_event(ctx: Any, receiver: Receiver) -> None:
    ctx.settings.public_url = "https://mlops.example.com/"
    _channel(ctx, receiver.url, secret="s3cret")
    event_id = _emit(ctx, model_name="iris", message="2 of 4 features", payload={"share": 0.5})
    assert alerts.Dispatcher(ctx).run_once() == 1

    ((headers, raw),) = receiver.requests
    body = json.loads(raw)
    assert body["event"]["id"] == event_id
    assert body["event"]["type"] == headers["X-Driftwise-Event"] == "drift.detected"
    assert body["event"]["payload"] == {"share": 0.5}
    assert body["url"] == "https://mlops.example.com/models/iris"
    assert body["delivery_id"] == headers["X-Driftwise-Delivery"]
    signed = headers["X-Driftwise-Timestamp"].encode() + b"." + raw
    expected = hmac.new(b"s3cret", signed, hashlib.sha256).hexdigest()
    assert headers["X-Driftwise-Signature"] == f"sha256={expected}"
    (delivery,) = _deliveries(ctx)
    assert (delivery.status, delivery.attempts) == ("delivered", 1)
    assert alerts.Dispatcher(ctx).run_once() == 0  # sent once


def test_slack_text_is_escaped_and_links_to_the_job(ctx: Any, receiver: Receiver) -> None:
    ctx.settings.public_url = "https://mlops.example.com"
    _channel(ctx, receiver.url, kind="slack")
    _emit(ctx, "job.failed", "error", title="Job <!channel> & co", payload={"job_id": 7})
    alerts.Dispatcher(ctx).run_once()
    (body,) = receiver.bodies()
    assert body == {
        "text": ":rotating_light: *Job &lt;!channel&gt; &amp; co*\n"
        "<https://mlops.example.com/jobs/7|Open in Driftwise>"
    }
    assert "X-Driftwise-Signature" not in receiver.requests[0][0]


def test_failures_are_retried_with_growing_delays_then_given_up(
    ctx: Any, receiver: Receiver
) -> None:
    channel_id = _channel(ctx, receiver.url)
    _emit(ctx)
    receiver.status = 503
    dispatcher = alerts.Dispatcher(ctx)
    delays = []
    for _ in alerts.RETRY_DELAYS:
        assert dispatcher.run_once() == 1
        assert dispatcher.run_once() == 0  # not due yet
        (delivery,) = _deliveries(ctx)
        assert delivery.status == "pending"
        delays.append((delivery.next_attempt_at - utcnow()).total_seconds())
        _make_due(ctx)
    expected = [d.total_seconds() for d in alerts.RETRY_DELAYS]
    assert delays == pytest.approx(expected, abs=10)
    dispatcher.run_once()
    (delivery,) = _deliveries(ctx)
    assert (delivery.status, delivery.attempts) == ("failed", len(alerts.RETRY_DELAYS) + 1)
    with ctx.db.session() as s:
        channel = s.get(AlertChannel, channel_id)
        assert channel.last_error == "HTTP 503"  # no URL, no response body


def test_an_unexpected_error_uses_up_the_attempts(
    ctx: Any, receiver: Receiver, monkeypatch: pytest.MonkeyPatch
) -> None:
    _channel(ctx, receiver.url)
    _emit(ctx)

    def broken(*_: Any, **__: Any) -> bytes:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(alerts, "build_body", broken)
    assert alerts.Dispatcher(ctx).run_once() == 1
    with ctx.db.session() as s:
        delivery = s.scalars(select(AlertDelivery)).one()
        assert (delivery.attempts, delivery.last_error) == (1, "Internal error: RuntimeError")
        assert delivery.next_attempt_at > utcnow() + timedelta(seconds=20)


def test_recovers_after_an_outage(ctx: Any, receiver: Receiver) -> None:
    channel_id = _channel(ctx, receiver.url)
    _emit(ctx)
    receiver.status = 500
    alerts.Dispatcher(ctx).run_once()
    receiver.status = 204
    _make_due(ctx)
    alerts.Dispatcher(ctx).run_once()
    assert _deliveries(ctx)[0].status == "delivered"
    with ctx.db.session() as s:
        channel = s.get(AlertChannel, channel_id)
        assert channel.last_error is None
        assert channel.last_success_at is not None


def test_running_dispatcher_retries_by_itself(
    ctx: Any, receiver: Receiver, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(alerts, "RETRY_DELAYS", (timedelta(seconds=0.5),) * 4)
    _channel(ctx, receiver.url)
    _emit(ctx)
    receiver.status = 503
    stop = threading.Event()
    thread = threading.Thread(target=alerts.Dispatcher(ctx).run_forever, args=(stop, 0.05))
    thread.start()
    try:
        for expected, status in ((2, 200), (3, 200)):
            for _ in range(200):
                if len(receiver.requests) >= expected:
                    break
                threading.Event().wait(0.05)
            receiver.status = status
    finally:
        stop.set()
        thread.join(timeout=30)
    (delivery,) = _deliveries(ctx)
    assert (delivery.status, delivery.attempts) == ("delivered", 3)


@pytest.mark.parametrize("status", [302, 404, 410])
def test_final_answers_are_not_retried_and_redirects_not_followed(
    ctx: Any, receiver: Receiver, status: int
) -> None:
    _channel(ctx, receiver.url)
    _emit(ctx)
    receiver.status = status
    alerts.Dispatcher(ctx).run_once()
    (delivery,) = _deliveries(ctx)
    assert (delivery.status, delivery.last_error) == ("failed", f"HTTP {status}")
    assert len(receiver.requests) == 1


def test_a_dead_endpoint_does_not_hold_up_the_others(ctx: Any, receiver: Receiver) -> None:
    dead = Receiver()
    dead.server.shutdown()
    dead.server.server_close()
    _channel(ctx, dead.url)
    _channel(ctx, receiver.url)
    for _ in range(3):
        _emit(ctx)
    # The dead one, whose alerts are all older, is tried once per round.
    assert alerts.Dispatcher(ctx).run_once(limit=4) == 4
    assert len(receiver.requests) == 3
    assert _deliveries(ctx)[0].last_error == "Connection failed: Connection refused"


def test_two_workers_send_each_alert_once(ctx: Any, receiver: Receiver) -> None:
    _channel(ctx, receiver.url)
    for _ in range(10):
        _emit(ctx)
    barrier = threading.Barrier(3)

    def work() -> None:
        dispatcher = alerts.Dispatcher(ctx)
        barrier.wait(timeout=10)
        dispatcher.run_once()

    threads = [threading.Thread(target=work) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    ids = [b["event"]["id"] for b in receiver.bodies()]
    assert len(ids) == len(set(ids)) == 10


def test_worker_sends_alerts_while_a_job_blocks_its_loop(
    ctx: Any, receiver: Receiver, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.worker.runner import Worker

    _channel(ctx, receiver.url)
    worker = Worker(ctx, worker_id="w", run_scheduler=False, poll_seconds=0.05)
    blocked, release = threading.Event(), threading.Event()

    def long_job() -> bool:
        blocked.set()
        release.wait(timeout=30)
        return False

    monkeypatch.setattr(worker, "run_once", long_job)
    thread = threading.Thread(target=worker.run_forever)
    thread.start()
    try:
        assert blocked.wait(timeout=10)
        _emit(ctx)
        for _ in range(200):
            if receiver.requests:
                break
            threading.Event().wait(0.05)
        assert len(receiver.requests) == 1
    finally:
        release.set()
        worker.stop()
        thread.join(timeout=30)
    assert not thread.is_alive()


def test_purge_forgets_only_old_finished_deliveries(ctx: Any, receiver: Receiver) -> None:
    _channel(ctx, receiver.url)
    _emit(ctx)
    alerts.Dispatcher(ctx).run_once()
    _emit(ctx)
    assert alerts.Dispatcher(ctx).purge() == 0
    with ctx.db.session() as s:
        done = s.scalars(select(AlertDelivery).where(AlertDelivery.status == "delivered")).one()
        done.finished_at = utcnow() - alerts.KEEP_FINISHED - timedelta(hours=1)
        s.commit()
    assert alerts.Dispatcher(ctx).purge() == 1
    assert [d.status for d in _deliveries(ctx)] == ["pending"]


# ----------------------------------------------------------------------------- URL checks
@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/x",
        "file:///etc/passwd",
        "https://",
        "http://user:pw@example.com/",
        "http://example.com:99999/",
        "http://127.0.0.1/a b",
        "http://169.254.169.254/latest/meta-data",
        "http://[::ffff:169.254.169.254]/",
        "http://[fd00:ec2::254]/",
        "http://[fe80::1]/",
        "http://0.0.0.0/",
    ],
)
def test_unsafe_urls_are_refused(url: str) -> None:
    assert alerts.url_problem(url)
    with pytest.raises(alerts.DeliveryError) as refused:
        alerts.post(url, b"{}", {})
    assert not refused.value.retry


def test_private_addresses_are_allowed() -> None:
    for url in ("http://10.0.0.5:8065/hooks/x", "http://127.0.0.1:9/x"):
        assert alerts.url_problem(url) is None


# ----------------------------------------------------------------------------- API
def test_crud_never_returns_the_url_or_the_secret(
    client: Any, auth: Any, ctx: Any, receiver: Receiver
) -> None:
    body = {
        "name": " #ml ",
        "kind": "slack",
        "url": receiver.url,
        "secret": "topsecret",
        "event_types": ["job.failed", "drift.", "drift."],
    }
    created = client.post(API, json=body, headers=auth.admin)
    assert created.status_code == 201, created.text
    channel = created.json()
    assert channel["name"] == "#ml"
    assert channel["min_severity"] == "warning"
    assert channel["event_types"] == ["drift.", "job.failed"]
    assert channel["has_secret"] is True
    assert channel["url_hint"].endswith("/…1234")

    url = f"{API}/{channel['id']}"
    updated = client.patch(url, json={"secret": "", "min_severity": "error"}, headers=auth.admin)
    assert updated.status_code == 200, updated.text
    assert updated.json()["has_secret"] is False
    assert updated.json()["kind"] == "slack"
    listed = client.get(API, headers=auth.admin)
    log = client.get("/api/v1/events?type=alert_channel.", headers=auth.viewer)
    assert log.json()["total"] == 2
    for response in (created, updated, listed, log):
        assert "very-secret-token" not in response.text
        assert "topsecret" not in response.text

    assert client.delete(url, headers=auth.admin).status_code == 204
    assert client.get(API, headers=auth.admin).json() == []
    assert client.delete(url, headers=auth.admin).status_code == 404


def test_every_emitted_event_type_can_be_chosen_for_a_channel(client: Any, auth: Any) -> None:
    """Each ``events.emit`` call names a type that a channel's filter accepts."""
    import re
    from pathlib import Path

    import driftwise
    from driftwise.services import events

    root = Path(driftwise.__file__).parent
    emitted = {
        m.group(1)
        for path in root.rglob("*.py")
        for m in re.finditer(r'\bemit\(\s*\w+,\s*"([a-z_]+\.[a-z_]+)"', path.read_text("utf-8"))
    }
    assert {"ai.settings_changed", "shadow.started", "demo.started"} <= emitted
    assert emitted <= set(events.EVENT_TYPES)
    body = {"name": "ai", "url": "http://127.0.0.1/hook", "event_types": ["ai."]}
    response = client.post(API, json=body, headers=auth.admin)
    assert response.status_code == 201, response.text


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"url": "http://169.254.169.254/"}, "url"),
        ({"event_types": ["nope"]}, "event_types"),
        ({"event_types": ["."]}, "event_types"),
        ({"name": "   "}, "name"),
    ],
)
def test_invalid_channels_are_refused(
    client: Any, auth: Any, change: dict[str, Any], field: str
) -> None:
    body = {"name": "x", "url": "http://127.0.0.1/hook", **change}
    response = client.post(API, json=body, headers=auth.admin)
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "invalid_alert_channel"
    assert list(error["details"]["fields"]) == [field]


def test_disabling_drops_waiting_alerts(
    client: Any, auth: Any, ctx: Any, receiver: Receiver
) -> None:
    channel_id = _channel(ctx, receiver.url)
    _emit(ctx)
    off = client.patch(f"{API}/{channel_id}", json={"enabled": False}, headers=auth.admin)
    assert off.json()["enabled"] is False
    client.patch(f"{API}/{channel_id}", json={"enabled": True}, headers=auth.admin)
    alerts.Dispatcher(ctx).run_once()
    # Only "channel updated" from switching it on again, not the drift from before.
    assert [b["event"]["type"] for b in receiver.bodies()] == ["alert_channel.updated"]


def test_deleting_a_channel_with_history(client: Any, auth: Any, ctx: Any, receiver: Any) -> None:
    channel_id = _channel(ctx, receiver.url)
    _emit(ctx)
    alerts.Dispatcher(ctx).run_once()
    _emit(ctx)
    assert client.delete(f"{API}/{channel_id}", headers=auth.admin).status_code == 204
    assert _deliveries(ctx) == []
    with ctx.db.session() as s:
        assert s.scalar(select(func.count()).select_from(Event)) >= 2  # the log stays


def test_send_test_reports_the_outcome(
    client: Any, auth: Any, ctx: Any, receiver: Receiver
) -> None:
    channel_id = _channel(ctx, receiver.url, enabled=False)  # try it before switching it on
    url = f"{API}/{channel_id}/test"
    assert client.post(url, headers=auth.admin).json() == {"ok": True, "error": None}
    assert receiver.bodies()[0]["event"]["type"] == "alert.test"
    receiver.status = 404
    assert client.post(url, headers=auth.admin).json() == {"ok": False, "error": "HTTP 404"}
    (channel,) = client.get(API, headers=auth.admin).json()
    assert channel["last_error"] == "HTTP 404"
    assert channel["last_success_at"] is not None


def test_drift_and_failures_reach_a_channel_end_to_end(
    client: Any, auth: Any, ctx: Any, run_jobs: Any, model_name: str, receiver: Receiver
) -> None:
    from tests.conftest import create_trained_model

    created = client.post(
        API, json={"name": "ops", "url": receiver.url, "min_severity": "info",
                   "event_types": ["model."]}, headers=auth.admin
    )  # fmt: skip
    assert created.status_code == 201, created.text
    create_trained_model(client, auth.editor, run_jobs, model_name)
    alerts.Dispatcher(ctx).run_once()
    types = [b["event"]["type"] for b in receiver.bodies()]
    assert types == ["model.created", "model.trained", "model.promoted"]


def test_a_live_drift_check_alerts_but_replayed_history_does_not(
    client: Any, auth: Any, ctx: Any, run_jobs: Any, model_name: str, receiver: Receiver
) -> None:
    """Drift events used to carry the report's time, which marked them as replayed history."""
    from driftwise.services import models as model_service
    from driftwise.services import monitoring, policies, simulation
    from tests.conftest import create_trained_model

    create_trained_model(client, auth.editor, run_jobs, model_name)
    _channel(ctx, receiver.url, event_types=["drift.", "retrain."])
    t0 = utcnow() - timedelta(hours=5)
    with ctx.db.session() as s:
        model = model_service.get_model(s, model_name)
        simulation.simulate(ctx, s, model, n=200, drift=0.9, seed=1, created_at=t0,
                            drift_features=["petal_length", "petal_width"])  # fmt: skip
        replayed = monitoring.run_drift_check(
            ctx, s, model, window_start=t0, now=t0 + timedelta(hours=1), min_samples=50,
            allow_auto_retrain=False,
        )  # fmt: skip
        assert replayed.report is not None
        assert replayed.report.dataset_drift
        assert _deliveries(ctx) == []
        # The same drift, checked live: back to "no drift" first, so the state changes again.
        simulation.simulate(ctx, s, model, n=200, drift=0.0, seed=2,
                            created_at=t0 + timedelta(hours=2))  # fmt: skip
        monitoring.run_drift_check(
            ctx, s, model, window_start=t0 + timedelta(hours=1), now=t0 + timedelta(hours=3),
            min_samples=50,
        )  # fmt: skip
        simulation.simulate(ctx, s, model, n=200, drift=0.9, seed=3,
                            drift_features=["petal_length", "petal_width"])  # fmt: skip
        policies.update_policy(s, model_name, {"window_hours": 1}, actor="t")
        live = monitoring.run_drift_check(ctx, s, model, min_samples=50)
    assert live.report is not None
    assert live.report.dataset_drift
    assert live.retrain_job_id is not None
    alerts.Dispatcher(ctx).run_once()
    assert [b["event"]["type"] for b in receiver.bodies()] == [
        "drift.detected",
        "retrain.triggered",
    ]
