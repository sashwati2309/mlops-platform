"""Races between two requests or two processes that each see a state the other is changing.

The tests force the bad interleaving (a hook runs the competing change at the critical moment, or a
barrier lines the threads up) instead of hoping for it, so they fail reliably without the fix.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from driftwise.db.models import Event, MLModel, User
from driftwise.errors import ConflictError
from driftwise.services import models as model_service
from driftwise.services import policies, users
from tests.conftest import PASSWORD, create_trained_model

API = "/api/v1"


def _together(*calls: Callable[[], Any]) -> list[Any]:
    """Run the calls at the same time; exceptions are returned, not raised."""
    barrier = threading.Barrier(len(calls))

    def run(call: Callable[[], Any]) -> Any:
        barrier.wait(timeout=30)
        try:
            return call()
        except Exception as exc:
            return exc

    with ThreadPoolExecutor(len(calls)) as pool:
        return list(pool.map(run, calls))


# --------------------------------------------------------------------------- promotion gate
def test_candidate_is_judged_against_the_champion_it_replaces(
    client: Any,
    auth: Any,
    run_jobs: Any,
    ctx: Any,
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another worker promotes v2 after this job compared its candidate with v1."""
    from driftwise.core import promotion

    create_trained_model(client, auth.editor, run_jobs, model_name)
    policy = {"auto_promote": False}
    url = f"{API}/models/{model_name}/policy"
    assert client.put(url, json=policy, headers=auth.editor).status_code == 200
    train = {"type": "train", "model_name": model_name}
    client.post(f"{API}/jobs", json=train, headers=auth.editor)
    run_jobs()  # v2, left as a candidate

    decide = promotion.decide
    judged: list[int] = []

    def promoted_meanwhile(*args: Any, **kwargs: Any) -> Any:
        decision = decide(*args, **kwargs)
        judged.append(1)
        if len(judged) == 1:
            with ctx.db.session() as s:
                model = model_service.get_model(s, model_name)
                model_service.promote(ctx, s, model, 2, actor="other-worker", reason="race")
        return decision

    monkeypatch.setattr(promotion, "decide", promoted_meanwhile)
    job = client.post(f"{API}/jobs", json=train, headers=auth.editor).json()
    run_jobs()
    done = client.get(f"{API}/jobs/{job['id']}", headers=auth.viewer).json()
    assert done["status"] == "succeeded", done["logs"]
    assert done["result"]["champion_version"] == 2
    assert len(judged) == 2  # once against v1, once more against v2


def test_model_lock_excludes_other_processes(ctx: Any, settings: Any, model_name: str) -> None:
    """A second context on the same database stands in for the worker process."""
    from driftwise.db.locks import exclusive

    order: list[str] = []
    entered = threading.Event()

    def other() -> None:
        # The raw database lock: no in-process lock is shared with ``ctx``.
        entered.set()
        with exclusive(settings.database_url, ctx.db.engine, f"model:{model_name}"):
            order.append("other")

    with ctx.model_lock(model_name), ctx.model_lock(model_name):  # re-entrant
        thread = threading.Thread(target=other)
        thread.start()
        entered.wait(timeout=10)
        thread.join(timeout=0.5)
        assert thread.is_alive(), "the lock did not keep the other process out"
        order.append("first")
    thread.join(timeout=30)
    assert order == ["first", "other"]


def test_model_lock_is_released_after_an_error(ctx: Any, model_name: str) -> None:
    with pytest.raises(RuntimeError), ctx.model_lock(model_name):
        raise RuntimeError("boom")
    with ctx.model_lock(model_name):
        pass


# --------------------------------------------------------------------------- last admin
@pytest.fixture
def two_admins(ctx: Any) -> tuple[int, int]:
    with ctx.db.session() as s:
        first = s.scalars(select(User)).one()
        second = users.create_user(
            s, email="second@driftwise.dev", name="Second", password=PASSWORD, role="admin"
        )
        return first.id, second.id


@pytest.fixture
def slow_admin_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both requests count the admins before either of them commits."""
    barrier = threading.Barrier(2)
    count = users.count_active_admins

    def count_together(session: Any) -> int:
        result = count(session)
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=1)  # with a lock the second request never gets here in time
        return result

    monkeypatch.setattr(users, "count_active_admins", count_together)


@pytest.mark.parametrize("action", ["demote", "deactivate", "delete"])
@pytest.mark.usefixtures("slow_admin_count")
def test_two_admins_cannot_remove_each_other(
    ctx: Any, two_admins: tuple[int, int], action: str
) -> None:
    def remove(actor_id: int, target_id: int) -> None:
        with ctx.db.session() as s:
            actor = users.get_user(s, actor_id)
            if action == "delete":
                users.delete_user(s, target_id, actor=actor)
            elif action == "demote":
                users.update_user(s, target_id, actor=actor, role="viewer")
            else:
                users.update_user(s, target_id, actor=actor, is_active=False)

    a, b = two_admins
    outcomes = _together(lambda: remove(a, b), lambda: remove(b, a))
    with ctx.db.session() as s:
        assert users.count_active_admins(s) == 1
    errors = [o for o in outcomes if o is not None]
    assert len(errors) == 1
    assert isinstance(errors[0], ConflictError)
    assert errors[0].code == "last_admin"


# --------------------------------------------------------------------------- sign-in throttle
def test_parallel_wrong_passwords_cannot_pass_the_limit(
    client: Any, ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []
    authenticate = users.authenticate

    def counting(session: Any, email: str, password: str) -> Any:
        checked.append(password)
        threading.Event().wait(0.2)  # bcrypt at production cost
        return authenticate(session, email, password)

    monkeypatch.setattr(users, "authenticate", counting)
    n = ctx.settings.login_max_attempts * 3

    def attempt(i: int) -> Callable[[], int]:
        body = {"email": "admin@driftwise.dev", "password": f"wrong-{i}"}
        return lambda: client.post(f"{API}/auth/login", json=body).status_code

    statuses = _together(*(attempt(i) for i in range(n)))
    assert len(checked) == ctx.settings.login_max_attempts
    assert statuses.count(401) == ctx.settings.login_max_attempts
    assert statuses.count(429) == n - ctx.settings.login_max_attempts


def test_parallel_correct_sign_ins_all_succeed(client: Any, ctx: Any) -> None:
    body = {"email": "admin@driftwise.dev", "password": PASSWORD}
    n = ctx.settings.login_max_attempts * 2
    calls = [lambda: client.post(f"{API}/auth/login", json=body).status_code] * n
    assert _together(*calls) == [200] * n


# --------------------------------------------------------------------------- duplicate creates
def test_same_user_created_twice_answers_409(
    client: Any, auth: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = {"email": "twin@driftwise.dev", "name": "T", "password": PASSWORD, "role": "viewer"}
    headers = auth.admin
    assert client.post(f"{API}/users", json=body, headers=headers).status_code == 201
    # The other request committed after this one looked for duplicates.
    monkeypatch.setattr(users, "get_user_by_email", lambda *_: None)
    response = client.post(f"{API}/users", json=body, headers=headers)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "email_taken"


def test_same_model_created_twice_answers_409_and_keeps_the_first(
    client: Any, auth: Any, ctx: Any, model_name: str
) -> None:
    body = {"name": model_name, "display_name": "M", "dataset": "iris", "train_now": False}
    headers = auth.editor
    calls = [lambda: client.post(f"{API}/models", json=body, headers=headers)] * 4
    responses = _together(*calls)
    assert sorted(r.status_code for r in responses) == [201, 409, 409, 409]
    assert {r.json()["error"]["code"] for r in responses if r.status_code == 409} == {
        "model_exists"
    }
    with ctx.db.session() as s:
        model = s.scalars(select(MLModel).where(MLModel.name == model_name)).one()
        created = select(Event).where(Event.type == "model.created", Event.model_name == model_name)
        assert len(s.scalars(created).all()) == 1
        reference = model.reference_dataset
        assert reference is not None
        # The losers removed their own snapshot, not the winner's.
        files = list((Path(ctx.settings.data_dir) / "reference").glob(f"{model_name}-*.csv"))
        assert [f.name for f in files] == [Path(reference.path).name]


def test_two_processes_starting_together_create_one_admin(
    ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftwise.errors import ConflictError

    with ctx.db.session() as s:
        s.delete(s.scalars(select(User)).one())
        s.commit()
    create = users.create_user

    def created_elsewhere(session: Any, **kwargs: Any) -> Any:
        with ctx.db.session() as other:
            create(other, **kwargs)
        raise ConflictError("taken", code="email_taken")

    monkeypatch.setattr(users, "create_user", created_elsewhere)
    with ctx.db.session() as s:
        assert users.ensure_bootstrap_admin(s, ctx.settings) is None
        assert len(users.list_users(s)) == 1


def test_default_policy_created_twice_returns_the_stored_one(
    ctx: Any, model_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = policies.default_policy

    def created_elsewhere(name: str, actor: str | None = None) -> Any:
        with ctx.db.session() as other:
            stored = default(name)
            stored.min_samples = 77
            other.add(stored)
            other.commit()
        return default(name, actor)

    monkeypatch.setattr(policies, "default_policy", created_elsewhere)
    with ctx.db.session() as s:
        assert policies.get_policy(s, model_name).min_samples == 77
