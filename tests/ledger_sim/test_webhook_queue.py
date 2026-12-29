import dataclasses
import json
import sqlite3

import pytest

from subnet_replay.ledger_sim.clock_and_retry import RetryPolicy
from subnet_replay.ledger_sim.webhook_queue import WebhookEvent, WebhookQueue
from subnet_replay.ledger_sim.webhook_signer import verify_webhook

SECRET = "hunter2"
T0 = 1_700_000_000.0


class RecordingSender:
    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    def __call__(self, event_type, body, headers):
        self.calls.append((event_type, body, headers))
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(tmp_path / "webhooks.db")
    yield c
    c.close()


def make_queue(conn, policy=None):
    q = WebhookQueue(conn, secret=SECRET, policy=policy)
    q.init_schema()
    return q


def test_init_schema_enables_wal(conn):
    make_queue(conn)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_enqueue_creates_pending_event(conn):
    q = make_queue(conn)
    event = q.enqueue("esc-1", "escrow.released", {"b": 2, "a": 1}, now_s=T0)
    assert isinstance(event, WebhookEvent)
    assert event.status == "pending"
    assert event.attempts == 0
    assert event.next_attempt_at_s == T0
    assert event.created_at_s == T0
    assert event.last_error is None
    assert json.loads(event.payload_json) == {"a": 1, "b": 2}
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.status = "delivered"


def test_enqueue_is_idempotent_on_escrow_and_event_type(conn):
    q = make_queue(conn)
    first = q.enqueue("esc-1", "escrow.released", {"a": 1}, now_s=T0)
    again = q.enqueue("esc-1", "escrow.released", {"a": 1}, now_s=T0 + 60)
    assert again == first
    assert len(q.list_events()) == 1
    other = q.enqueue("esc-1", "escrow.refunded", {"a": 1}, now_s=T0)
    assert other.event_id != first.event_id
    assert len(q.list_events()) == 2


def test_enqueue_after_restart_does_not_duplicate(tmp_path):
    path = tmp_path / "restart.db"
    c1 = sqlite3.connect(path)
    first = make_queue(c1).enqueue("esc-1", "escrow.released", {"a": 1}, now_s=T0)
    c1.close()
    c2 = sqlite3.connect(path)
    q = make_queue(c2)
    assert q.enqueue("esc-1", "escrow.released", {"a": 1}, now_s=T0 + 5) == first
    assert len(q.list_events()) == 1
    c2.close()


@pytest.mark.parametrize(
    "escrow_id, event_type, payload, now_s, exc",
    [
        ("", "escrow.released", {}, T0, ValueError),
        ("esc-1", "", {}, T0, ValueError),
        (None, "escrow.released", {}, T0, ValueError),
        ("esc-1", "escrow.released", [1], T0, TypeError),
        ("esc-1", "escrow.released", {"amount": float("nan")}, T0, ValueError),
        ("esc-1", "escrow.released", {}, float("nan"), ValueError),
        ("esc-1", "escrow.released", {}, -1.0, ValueError),
        ("esc-1", "escrow.released", {}, True, TypeError),
    ],
)
def test_enqueue_rejects_invalid_input(conn, escrow_id, event_type, payload, now_s, exc):
    q = make_queue(conn)
    with pytest.raises(exc):
        q.enqueue(escrow_id, event_type, payload, now_s=now_s)
    assert q.list_events() == []


def test_constructor_rejects_empty_secret(conn):
    with pytest.raises(ValueError):
        WebhookQueue(conn, secret="")


def test_deliver_due_signs_payload_and_marks_delivered(conn):
    q = make_queue(conn)
    event = q.enqueue("esc-1", "escrow.released", {"amount": "10.00"}, now_s=T0)
    sender = RecordingSender([True])
    assert q.deliver_due(T0, sender) == {"delivered": 1, "retried": 0, "dead_lettered": 0}
    event_type, body, headers = sender.calls[0]
    assert event_type == "escrow.released"
    assert body == event.payload_json.encode("utf-8")
    assert verify_webhook(SECRET, headers["X-Ormas-Signature"], body, now_s=T0)
    assert not verify_webhook("other-secret", headers["X-Ormas-Signature"], body, now_s=T0)
    (delivered,) = q.list_events("delivered")
    assert delivered.attempts == 1 and delivered.last_error is None
    assert q.deliver_due(T0 + 1000, RecordingSender([])) == {
        "delivered": 0,
        "retried": 0,
        "dead_lettered": 0,
    }


def test_deliver_due_skips_events_not_yet_due(conn):
    q = make_queue(conn)
    q.enqueue("esc-1", "escrow.released", {}, now_s=T0 + 10)
    sender = RecordingSender([])
    assert q.deliver_due(T0, sender)["delivered"] == 0
    assert sender.calls == []


def test_failed_delivery_respects_backoff(conn):
    policy = RetryPolicy(base_delay_s=5.0, multiplier=2.0, max_attempts=5)
    q = make_queue(conn, policy)
    q.enqueue("esc-1", "escrow.released", {}, now_s=T0)
    sender = RecordingSender([False, RuntimeError("boom"), True])

    assert q.deliver_due(T0, sender)["retried"] == 1
    (event,) = q.list_events("pending")
    assert event.attempts == 1
    assert event.next_attempt_at_s == T0 + 5.0
    assert event.last_error == "sender returned False"

    assert q.deliver_due(T0 + 4.9, sender)["retried"] == 0
    assert len(sender.calls) == 1

    assert q.deliver_due(T0 + 5.0, sender)["retried"] == 1
    (event,) = q.list_events("pending")
    assert event.attempts == 2
    assert event.next_attempt_at_s == T0 + 5.0 + 10.0
    assert event.last_error == "RuntimeError: boom"

    assert q.deliver_due(T0 + 15.0, sender)["delivered"] == 1
    assert q.list_events("pending") == []


def test_event_dead_letters_after_max_attempts_and_is_never_retried(conn):
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=1.0, max_attempts=3)
    q = make_queue(conn, policy)
    q.enqueue("esc-1", "escrow.released", {}, now_s=T0)
    sender = RecordingSender([False, False, RuntimeError("down")])

    now = T0
    results = []
    for _ in range(3):
        results.append(q.deliver_due(now, sender))
        now += 1.0
    assert [r["retried"] for r in results] == [1, 1, 0]
    assert results[-1]["dead_lettered"] == 1

    (dead,) = q.list_events("dead_letter")
    assert dead.attempts == 3
    assert dead.last_error == "RuntimeError: down"
    assert q.list_events("pending") == []

    idle = RecordingSender([])
    assert q.deliver_due(now + 10_000, idle) == {"delivered": 0, "retried": 0, "dead_lettered": 0}
    assert idle.calls == []
    assert q.enqueue("esc-1", "escrow.released", {}, now_s=now).status == "dead_letter"


def test_list_events_filters_by_status_and_rejects_unknown(conn):
    q = make_queue(conn, RetryPolicy(max_attempts=1))
    q.enqueue("esc-1", "escrow.released", {}, now_s=T0)
    q.enqueue("esc-2", "escrow.released", {}, now_s=T0)
    q.deliver_due(T0, RecordingSender([True, False]))
    assert [e.escrow_id for e in q.list_events()] == ["esc-1", "esc-2"]
    assert [e.escrow_id for e in q.list_events("delivered")] == ["esc-1"]
    assert [e.escrow_id for e in q.list_events("dead_letter")] == ["esc-2"]
    with pytest.raises(ValueError):
        q.list_events("bogus")
