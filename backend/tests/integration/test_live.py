"""The live snapshot: exact numbers, bounded windows, permissions, switch and shared cache."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from driftwise.db.base import utcnow
from driftwise.db.models import Event, Job, MLModel, Prediction
from driftwise.services import live

URL = "/api/v1/live"
NOW = datetime(2026, 12, 20, 12, 0, 2, tzinfo=UTC)  # two seconds into a 5 s bucket


def add(
    session: Any, ago_s: float, latency: float = 1.0, *, now: datetime = NOW, **kw: Any
) -> None:
    session.add(
        Prediction(
            model_name=kw.get("model", "a"),
            model_version=3,
            features={"secret_input": 1.0},
            prediction=kw.get("prediction", "yes"),
            class_index=0,
            probabilities=kw.get("probabilities", {"yes": 0.9, "no": 0.1}),
            latency_ms=latency,
            created_at=now - timedelta(seconds=ago_s),
            label=kw.get("label"),
            label_at=kw.get("label_at"),
        )
    )


def test_traffic_numbers(session: Any) -> None:
    for ago, latency in [(1, 100.0), (3, 1.0), (4, 3.0), (90, 2.0), (299, 4.0), (302, 5.0)]:
        add(session, ago, latency)
    add(session, 10, 50.0, model="b")
    add(session, 4000, 999.0)
    session.commit()

    traffic = live.build(session, "a", now=NOW)["traffic"]
    assert traffic["count"] == 5  # 302 s ago is outside the five minutes
    assert traffic["per_second"] == round(3 / 60, 3)
    assert traffic["p50_latency_ms"] == 3.0
    series = traffic["series"]
    assert len(series) == 60
    # Complete buckets only: the last one ends at 12:00:00, so the row one second old is not in it.
    assert series[-1] == {
        "ts": NOW - timedelta(seconds=7),
        "per_second": 0.4,
        "p50_latency_ms": 2.0,
        "p95_latency_ms": pytest.approx(2.9),
    }
    assert series[0]["per_second"] == 0.4  # 11:55:00 to 11:55:05 holds the rows 299 s and 302 s old
    assert series[1]["p95_latency_ms"] is None
    assert live.build(session, now=NOW)["traffic"]["count"] == 6


def test_labels_are_the_newest_of_the_last_day(session: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(live, "LABEL_LIMIT", 3)
    hour = timedelta(hours=1)
    add(session, 1, label="no", label_at=NOW - 30 * hour)
    add(session, 1, label="no", label_at=NOW - 4 * hour)  # beyond the newest three
    add(session, 1, label="no", label_at=NOW - 3 * hour)
    add(session, 1, label="yes", label_at=NOW - 2 * hour)
    # Counted by the time of the answer, however old the prediction is.
    add(session, 9 * 86400, label="yes", label_at=NOW - hour)
    add(session, 1)
    session.commit()
    labels = live.build(session, now=NOW)["labels"]
    assert (labels["count"], labels["correct"], labels["share"]) == (3, 2, 0.6667)


def test_feed_events_and_jobs(session: Any) -> None:
    session.query(Event).delete()  # the bootstrap admin's
    add(session, 5, label="no", label_at=NOW)
    add(session, 1, probabilities=None)
    add(session, 2, model="b")
    session.add_all(
        [
            Event(type="model.trained", title="older", model_name="a", created_at=NOW),
            Event(type="feature.changed", title="newer", created_at=NOW + timedelta(seconds=1)),
            Job(type="train", model_name="a", status="queued"),
            Job(type="drift_check", model_name="b", status="running", progress=0.4),
            Job(type="train", model_name="a", status="succeeded"),
        ]
    )
    session.commit()

    fleet = live.build(session, now=NOW)
    assert [p["model_name"] for p in fleet["predictions"]] == ["a", "b", "a"]
    assert [(p["confidence"], p["correct"]) for p in fleet["predictions"]] == [
        (None, None),
        (0.9, None),
        (0.9, False),
    ]
    assert [e["title"] for e in fleet["events"]] == ["newer", "older"]
    assert [(j["type"], j["status"]) for j in fleet["jobs"]] == [
        ("drift_check", "running"),
        ("train", "queued"),
    ]
    one = live.build(session, "a", now=NOW)
    assert len(one["predictions"]) == 2
    assert [e["title"] for e in one["events"]] == ["older"]
    assert [j["type"] for j in one["jobs"]] == ["train"]


def test_empty_workspace(client: Any, auth: Any) -> None:
    body = client.get(URL, headers=auth.viewer).json()
    assert body["traffic"]["per_second"] == 0
    assert body["traffic"]["p95_latency_ms"] is None
    assert body["labels"]["share"] is None
    assert body["predictions"] == body["jobs"] == []


def test_route_hides_inputs_and_shares_snapshots(client: Any, auth: Any, session: Any) -> None:
    session.add(MLModel(name="a", display_name="A", dataset="iris", schema={}))
    add(session, 1, now=utcnow())
    session.commit()
    assert client.get(URL).status_code == 401
    first = client.get(URL, params={"model": "a"}, headers=auth.viewer)
    assert first.status_code == 200, first.text
    assert len(first.json()["predictions"]) == 1
    assert "secret_input" not in first.text

    client.app.state.ctx.live_cache.ttl_seconds = 60
    before = client.get(URL, headers=auth.viewer).json()
    add(session, 0, now=utcnow())
    session.commit()
    assert client.get(URL, headers=auth.admin).json()["ts"] == before["ts"]


def test_unknown_model_is_404(client: Any, auth: Any) -> None:
    res = client.get(URL, params={"model": "nope"}, headers=auth.viewer)
    assert (res.status_code, res.json()["error"]["code"]) == (404, "not_found")


def test_works_while_either_part_is_on(client: Any, auth: Any) -> None:
    def switch(key: str, enabled: bool) -> None:
        res = client.patch(
            f"/api/v1/system/features/{key}", json={"enabled": enabled}, headers=auth.admin
        )
        assert res.status_code == 200, res.text

    switch("live", False)
    assert client.get(URL, headers=auth.viewer).status_code == 200
    switch("system_map", False)
    res = client.get(URL, headers=auth.viewer)
    assert (res.status_code, res.json()["error"]["code"]) == (403, "feature_disabled")
    switch("live", True)
    assert client.get(URL, headers=auth.viewer).status_code == 200
