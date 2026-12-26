"""Outgoing alerts: turn events into webhook calls (Slack-compatible or generic JSON).

:func:`enqueue` runs inside :func:`driftwise.services.events.emit` and writes one
:class:`~driftwise.db.models.AlertDelivery` per matching channel **in the event's transaction**, so
an event that is rolled back sends nothing and a committed one is never forgotten.
:class:`Dispatcher` (a thread in every worker) sends the rows and retries failures. Delivery is *at
least once*: a worker that dies between the call and the bookkeeping sends again, so receivers
should ignore a ``delivery_id`` they have seen before.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from driftwise import __version__
from driftwise.db.base import utcnow
from driftwise.db.models import AlertChannel, AlertDelivery, Event

if TYPE_CHECKING:
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

TIMEOUT_S = 10.0
#: Wait before each retry; a delivery is given up after ``len(RETRY_DELAYS) + 1`` attempts.
RETRY_DELAYS = (
    timedelta(seconds=30),
    timedelta(minutes=2),
    timedelta(minutes=10),
    timedelta(hours=1),
)
#: A claimed delivery becomes due again after this long if its worker died while sending.
LEASE = timedelta(seconds=60)
KEEP_FINISHED = timedelta(days=30)
PURGE_SECONDS = 3600.0
#: Client errors that may go away by themselves; the others (a revoked URL, say) are final.
RETRYABLE_4XX = frozenset({408, 425, 429})

SEVERITY_RANK = {"info": 0, "success": 0, "warning": 1, "error": 2}
_SLACK_ICONS = {
    "info": ":information_source:",
    "success": ":white_check_mark:",
    "warning": ":warning:",
    "error": ":rotating_light:",
}
#: AWS serves instance credentials here as well; the IPv4 address is link-local.
_METADATA_V6 = ipaddress.ip_address("fd00:ec2::254")


class DeliveryError(Exception):
    """A webhook call failed. ``retry`` tells whether trying again can help."""

    def __init__(self, message: str, *, retry: bool = True) -> None:
        super().__init__(message)
        self.retry = retry


# ------------------------------------------------------------------------------ matching
def matches(channel: AlertChannel, event_type: str, severity: str) -> bool:
    """Whether ``channel`` wants an event. ``event_types`` holds types or prefixes (``drift.``)."""
    if SEVERITY_RANK.get(severity, 0) < SEVERITY_RANK.get(channel.min_severity, 0):
        return False
    wanted: Iterable[str] = channel.event_types or ()
    return not channel.event_types or any(
        event_type.startswith(w) if w.endswith(".") else event_type == w for w in wanted
    )


def enqueue(session: Session, event: Event) -> int:
    """Queue ``event`` for every matching channel in the caller's transaction."""
    channels = [
        c
        for c in session.scalars(select(AlertChannel).where(AlertChannel.enabled.is_(True)))
        if matches(c, event.type, event.severity)
    ]
    if channels:
        session.flush()  # assigns event.id
        session.add_all(AlertDelivery(channel_id=c.id, event_id=event.id) for c in channels)
    return len(channels)


# ------------------------------------------------------------------------------ messages
def _link(public_url: str, event: dict[str, Any]) -> str | None:
    if not public_url:
        return None
    base = public_url.rstrip("/")
    if event["type"].startswith("job.") and (job_id := event["payload"].get("job_id")):
        return f"{base}/jobs/{int(job_id)}"
    if event["model_name"]:
        return f"{base}/models/{quote(event['model_name'], safe='')}"
    return f"{base}/activity"


def event_dict(event: Event) -> dict[str, Any]:
    return {
        "id": event.id,
        "type": event.type,
        "severity": event.severity,
        "title": event.title,
        "message": event.message,
        "model_name": event.model_name,
        "payload": event.payload or {},
        "actor": event.actor,
        "created_at": event.created_at.isoformat(),
    }


def _slack_escape(text: str) -> str:
    """Neutralise Slack's control characters, so a title cannot mention ``<!channel>``."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_body(
    kind: str, event: dict[str, Any], *, app_name: str, public_url: str, delivery_id: str
) -> bytes:
    """The request body: Slack's ``{"text": ...}`` or Driftwise's own JSON."""
    link = _link(public_url, event)
    if kind == "slack":
        icon = _SLACK_ICONS.get(event["severity"], "")
        lines = [f"{icon} *{_slack_escape(event['title'])}*"]
        if event["message"]:
            lines.append(_slack_escape(event["message"]))
        if link:
            lines.append(f"<{link}|Open in {_slack_escape(app_name)}>")
        return json.dumps({"text": "\n".join(lines)}).encode()
    body = {"delivery_id": delivery_id, "source": app_name, "event": event, "url": link}
    return json.dumps(body, default=str).encode()


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """``sha256=<hex>`` HMAC over ``<timestamp>.<body>``; receivers recompute it."""
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return f"sha256={mac.hexdigest()}"


# ------------------------------------------------------------------------------ transport
def url_problem(url: str) -> str | None:
    """Why ``url`` may not be called, or ``None``.

    Private addresses are allowed (a self-hosted chat server is a normal target), but link-local
    ones are not: cloud metadata services hand out credentials there.
    """
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return "is not a valid URL"
    if parts.scheme not in ("http", "https") or not host:
        return "must start with http:// or https://"
    if parts.username is not None or parts.password is not None:
        return "must not contain a user name or password"
    if any(c.isspace() or ord(c) < 32 for c in url) or not url.isascii():
        return "must not contain spaces or non-ASCII characters"
    try:
        resolved = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return None  # unknown here (offline, or a proxy resolves it): the call itself will tell
    for *_, address in resolved:
        ip = ipaddress.ip_address(str(address[0]).split("%", 1)[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip == _METADATA_V6:
            return "points to an address that is not allowed"
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Following a redirect would skip :func:`url_problem` and leak the body to another host."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def post(url: str, body: bytes, headers: dict[str, str]) -> None:
    """POST ``body``; raises :class:`DeliveryError` for anything but a 2xx answer.

    Error texts never contain the URL (it is a secret for Slack) or the response body.
    """
    problem = url_problem(url)
    if problem:
        raise DeliveryError(f"The URL {problem}", retry=False)
    # url_problem() accepted only http(s).
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with _opener.open(request, timeout=TIMEOUT_S):  # nosec B310
            return
    except urllib.error.HTTPError as exc:
        exc.close()
        final = 300 <= exc.code < 500 and exc.code not in RETRYABLE_4XX
        raise DeliveryError(f"HTTP {exc.code}", retry=not final) from None
    except TimeoutError:
        raise DeliveryError(f"No answer within {TIMEOUT_S:.0f} s") from None
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, TimeoutError):
            raise DeliveryError(f"No answer within {TIMEOUT_S:.0f} s") from None
        detail = getattr(reason, "strerror", None) or type(reason).__name__
        raise DeliveryError(f"Connection failed: {detail}"[:300]) from None
    except Exception as exc:  # malformed answers (http.client) and the like
        raise DeliveryError(f"Connection failed: {type(exc).__name__}") from None


def send(
    ctx: AppContext, channel: AlertChannel, event: dict[str, Any], *, delivery_id: str
) -> None:
    """Deliver one event to one channel (no database access)."""
    settings = ctx.settings
    body = build_body(
        channel.kind,
        event,
        app_name=settings.app_name,
        public_url=settings.public_url,
        delivery_id=delivery_id,
    )
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"Driftwise/{__version__}",
        "X-Driftwise-Event": event["type"],
        "X-Driftwise-Delivery": delivery_id,
    }
    if channel.secret:
        timestamp = str(int(time.time()))
        headers["X-Driftwise-Timestamp"] = timestamp
        headers["X-Driftwise-Signature"] = sign(channel.secret, timestamp, body)
    post(channel.url, body, headers)


def record_outcome(channel: AlertChannel, error: str | None, now: datetime) -> None:
    """Keep the channel's health for the console."""
    if error is None:
        channel.last_success_at = now
        channel.last_error = None
        channel.last_error_at = None
    else:
        channel.last_error = error
        channel.last_error_at = now


# ------------------------------------------------------------------------------ dispatcher
@dataclass(frozen=True)
class _Claimed:
    delivery_id: int
    attempts: int
    channel: AlertChannel
    event: dict[str, Any]


class Dispatcher:
    """Sends due deliveries. Several workers can run one each; claims are atomic."""

    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx
        self._last_purge: float | None = None

    def run_once(self, *, limit: int = 50) -> int:
        """Send what is due now; returns the number of attempts made."""
        attempts = 0
        down: set[int] = set()  # one try per round: a dead endpoint must not hold up the others
        while attempts < limit and (due := self._next_due(down)) is not None:
            claimed = self._claim(*due)
            if claimed is None:
                continue
            attempts += 1
            if not self._deliver(claimed):
                down.add(claimed.channel.id)
        return attempts

    def _next_due(self, skip: set[int]) -> tuple[int, datetime] | None:
        with self.ctx.db.session() as session:
            row = session.execute(
                select(AlertDelivery.id, AlertDelivery.next_attempt_at)
                .where(
                    AlertDelivery.status == "pending",
                    AlertDelivery.next_attempt_at <= utcnow(),
                    AlertDelivery.channel_id.not_in(skip),
                )
                .order_by(AlertDelivery.id)
                .limit(1)
            ).first()
            return None if row is None else (row.id, row.next_attempt_at)

    def _claim(self, delivery_id: int, seen: datetime) -> _Claimed | None:
        with self.ctx.db.session() as session:
            won = session.execute(
                update(AlertDelivery)
                .where(
                    AlertDelivery.id == delivery_id,
                    AlertDelivery.status == "pending",
                    AlertDelivery.next_attempt_at == seen,
                )
                .values(attempts=AlertDelivery.attempts + 1, next_attempt_at=utcnow() + LEASE)
                .execution_options(synchronize_session=False)
            )
            session.commit()
            if not won.rowcount:  # type: ignore[attr-defined]
                return None
            delivery = session.get(AlertDelivery, delivery_id)
            if delivery is None:  # the channel was deleted just now
                return None
            channel = session.get(AlertChannel, delivery.channel_id)
            event = session.get(Event, delivery.event_id)
            if channel is None or event is None:
                return None
            session.expunge(channel)
            return _Claimed(delivery_id, delivery.attempts, channel, event_dict(event))

    def _deliver(self, claimed: _Claimed) -> bool:
        error: DeliveryError | None = None
        try:
            send(self.ctx, claimed.channel, claimed.event, delivery_id=str(claimed.delivery_id))
        except DeliveryError as exc:
            error = exc
        except Exception as exc:  # a bug here must use up the attempts, not retry forever
            logger.exception("Alert delivery %d could not be sent", claimed.delivery_id)
            error = DeliveryError(f"Internal error: {type(exc).__name__}")
        now = utcnow()
        with self.ctx.db.session() as session:
            delivery = session.get(AlertDelivery, claimed.delivery_id)
            channel = session.get(AlertChannel, claimed.channel.id)
            if delivery is None or channel is None:
                return error is None
            record_outcome(channel, None if error is None else str(error), now)
            delivery.last_error = None if error is None else str(error)
            if error is None:
                delivery.status, delivery.finished_at = "delivered", now
            elif error.retry and claimed.attempts <= len(RETRY_DELAYS):
                delivery.next_attempt_at = now + RETRY_DELAYS[claimed.attempts - 1]
            else:
                delivery.status, delivery.finished_at = "failed", now
            session.commit()
        if error is not None:
            logger.warning(
                "Alert channel '%s': attempt %d for event %s failed: %s",
                claimed.channel.name,
                claimed.attempts,
                claimed.event["id"],
                error,
            )
        return error is None

    def purge(self) -> int:
        """Forget deliveries that finished long ago."""
        with self.ctx.db.session() as session:
            result = session.execute(
                delete(AlertDelivery).where(AlertDelivery.finished_at < utcnow() - KEEP_FINISHED)
            )
            session.commit()
            return int(result.rowcount)  # type: ignore[attr-defined]

    def run_forever(self, stop: threading.Event, poll_seconds: float) -> None:
        while not stop.is_set():
            try:
                now = time.monotonic()
                if self._last_purge is None or now - self._last_purge >= PURGE_SECONDS:
                    self._last_purge = now
                    self.purge()
                self.run_once()
            except Exception:  # a database hiccup must not end alerting
                logger.exception("Alert dispatcher error")
            stop.wait(poll_seconds)
