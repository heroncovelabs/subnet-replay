import json
import sqlite3

import pytest

from subnet_replay.ledger_sim.clock_and_retry import RetryPolicy, next_retry_delay_s
from subnet_replay.ledger_sim.webhook_queue import WebhookEvent, WebhookQueue
from subnet_replay.ledger_sim.webhook_signer import verify_webhook

SECRET = "hunter2"
T0 = 1_700_000_000.0


class RecordingSender:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def __call__(self, event_id, payload_bytes, headers):
        self.calls.append((event_id, payload_bytes, headers))
        result = self.results.pop(0) if self.results else True
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


def make_queue(conn, policy=None):
    queue = WebhookQueue(conn, secret=SECRET, policy=policy)
    queue.init_schema()
    return queue


def test_enqueue_returns_pending_event(conn):
    queue = make_queue(conn)
    event = queue.enqueue("esc-1", "escrow.funded", {"b": 2, "a": 1}, T0)
    assert isinstance(event, WebhookEvent)
    assert event.escrow_id == "esc-1"
    assert event.event_type == "escrow.funded"
    assert event.payload_json == '{"a":1,"b":2}'
    assert event.status == "pending"
    assert event.attempts == 0
    assert event.next_attempt_at_s == T0
    assert event.last_error is None
    assert event.created_at_s == T0
    assert queue.list_events() == [event]


def test_enqueue_is_idempotent_on_escrow_and_event_type(conn):
    queue = make_queue(conn)
    first = queue.enqueue("esc-1", "escrow.funded", {"amount": 1}, T0)
    again = queue.enqueue("esc-1", "escrow.funded", {"amount": 999}, T0 + 50)
    assert again == first
    other_type = queue.enqueue("esc-1", "escrow.released", {"amount": 1}, T0)
    other_escrow = queue.enqueue("esc-2", "escrow.funded", {"amount": 1}, T0)
    assert len({first.event_id, other_type.event_id, other_escrow.event_id}) == 3
    assert len(queue.list_events()) == 3


def test_enqueue_after_restart_does_not_duplicate(tmp_path):
    path = tmp_path / "outbox.db"
    conn1 = sqlite3.connect(path)
    first = make_queue(conn1).enqueue("esc-1", "escrow.funded", {"a": 1}, T0)
    conn1.close()

    conn2 = sqlite3.connect(path)
    try:
        queue = make_queue(conn2)
        assert queue.enqueue("esc-1", "escrow.funded", {"a": 1}, T0 + 1) == first
        assert queue.list_events() == [first]
    finally:
        conn2.close()


def test_enqueue_does_not_reset_delivered_event(conn):
    queue = make_queue(conn)
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    queue.deliver_due(T0, RecordingSender())
    again = queue.enqueue("esc-1", "escrow.funded", {}, T0 + 1)
    assert again.status == "delivered"
    assert queue.deliver_due(T0 + 1, RecordingSender())["attempted"] == 0


def test_deliver_due_signs_payload_and_marks_delivered(conn):
    queue = make_queue(conn)
    event = queue.enqueue("esc-1", "escrow.funded", {"amount": 42}, T0)
    sender = RecordingSender([True])
    now = T0 + 3.7
    counts = queue.deliver_due(now, sender)
    assert counts == {"attempted": 1, "delivered": 1, "retried": 0, "dead_lettered": 0}

    [(event_id, payload_bytes, headers)] = sender.calls
    assert event_id == event.event_id
    assert json.loads(payload_bytes) == {"amount": 42}
    assert set(headers) == {"X-Ormas-Signature", "Content-Type"}
    assert headers["Content-Type"] == "application/json"
    assert verify_webhook(SECRET, headers["X-Ormas-Signature"], payload_bytes, now_s=now)
    assert not verify_webhook(
        "not-" + SECRET, headers["X-Ormas-Signature"], payload_bytes, now_s=now
    )

    [stored] = queue.list_events()
    assert stored.status == "delivered"
    assert stored.attempts == 1
    assert stored.last_error is None


def test_deliver_due_skips_events_not_yet_due(conn):
    queue = make_queue(conn)
    queue.enqueue("esc-1", "escrow.funded", {}, T0 + 10)
    sender = RecordingSender()
    assert queue.deliver_due(T0 + 9.999, sender)["attempted"] == 0
    assert sender.calls == []
    assert queue.deliver_due(T0 + 10, sender)["delivered"] == 1


def test_failure_schedules_retry_with_backoff(conn):
    policy = RetryPolicy(base_delay_s=5.0, multiplier=2.0, max_attempts=5)
    queue = make_queue(conn, policy)
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    sender = RecordingSender([False, RuntimeError("boom"), True])

    counts = queue.deliver_due(T0, sender)
    assert counts == {"attempted": 1, "delivered": 0, "retried": 1, "dead_lettered": 0}
    [event] = queue.list_events()
    assert event.status == "pending"
    assert event.attempts == 1
    assert event.next_attempt_at_s == T0 + next_retry_delay_s(1, policy) == T0 + 5
    assert event.last_error == "sender returned False"

    # Not retried before the backoff elapses.
    assert queue.deliver_due(T0 + 4.9, sender)["attempted"] == 0
    assert len(sender.calls) == 1

    assert queue.deliver_due(T0 + 5, sender)["retried"] == 1
    [event] = queue.list_events()
    assert event.attempts == 2
    assert event.next_attempt_at_s == T0 + 5 + 10
    assert event.last_error == "RuntimeError: boom"

    assert queue.deliver_due(T0 + 14.9, sender)["attempted"] == 0
    assert queue.deliver_due(T0 + 15, sender)["delivered"] == 1
    [event] = queue.list_events()
    assert event.status == "delivered"
    assert event.attempts == 3
    assert event.last_error is None


def test_non_true_return_counts_as_failure(conn):
    queue = make_queue(conn)
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    assert queue.deliver_due(T0, RecordingSender([None]))["retried"] == 1


def test_exhausted_attempts_move_to_dead_letter_and_stop(conn):
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=10.0, max_attempts=3)
    queue = make_queue(conn, policy)
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    sender = RecordingSender([False] * 10)

    now = T0
    outcomes = []
    for _ in range(3):
        counts = queue.deliver_due(now, sender)
        outcomes.append(counts)
        [event] = queue.list_events()
        now = event.next_attempt_at_s
    assert [c["retried"] for c in outcomes] == [1, 1, 0]
    assert outcomes[-1]["dead_lettered"] == 1

    [event] = queue.list_events("dead_letter")
    assert event.attempts == 3
    assert event.last_error == "sender returned False"
    assert queue.list_events("pending") == []

    assert queue.deliver_due(now + 10_000, sender)["attempted"] == 0
    assert len(sender.calls) == 3


def test_single_attempt_policy_dead_letters_immediately(conn):
    queue = make_queue(conn, RetryPolicy(max_attempts=1))
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    counts = queue.deliver_due(T0, RecordingSender([ValueError("nope")]))
    assert counts["dead_lettered"] == 1
    assert queue.list_events()[0].status == "dead_letter"


def test_one_failure_does_not_block_other_events(conn):
    queue = make_queue(conn)
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    queue.enqueue("esc-2", "escrow.funded", {}, T0 + 1)
    counts = queue.deliver_due(T0 + 1, RecordingSender([RuntimeError("down"), True]))
    assert counts == {"attempted": 2, "delivered": 1, "retried": 1, "dead_lettered": 0}
    assert [e.escrow_id for e in queue.list_events("delivered")] == ["esc-2"]


def test_list_events_filters_by_status(conn):
    queue = make_queue(conn)
    queue.enqueue("esc-1", "escrow.funded", {}, T0)
    queue.enqueue("esc-2", "escrow.funded", {}, T0 + 100)
    queue.deliver_due(T0, RecordingSender())
    assert [e.escrow_id for e in queue.list_events("delivered")] == ["esc-1"]
    assert [e.escrow_id for e in queue.list_events("pending")] == ["esc-2"]
    assert queue.list_events("dead_letter") == []
    assert [e.escrow_id for e in queue.list_events()] == ["esc-1", "esc-2"]


@pytest.mark.parametrize("status", ["", "Pending", "pending\n", "failed", 1])
def test_list_events_rejects_unknown_status(conn, status):
    with pytest.raises(ValueError):
        make_queue(conn).list_events(status)


@pytest.mark.parametrize(
    "escrow_id, event_type", [("", "escrow.funded"), ("esc-1", ""), (None, "x"), ("x", 3)]
)
def test_enqueue_rejects_bad_identifiers(conn, escrow_id, event_type):
    with pytest.raises(ValueError):
        make_queue(conn).enqueue(escrow_id, event_type, {}, T0)


@pytest.mark.parametrize("payload", [None, [], "{}", {"x": float("nan")}])
def test_enqueue_rejects_bad_payload(conn, payload):
    with pytest.raises((TypeError, ValueError)):
        make_queue(conn).enqueue("esc-1", "escrow.funded", payload, T0)


@pytest.mark.parametrize("now_s", [float("nan"), float("inf"), "1", True, None])
def test_rejects_bad_times(conn, now_s):
    queue = make_queue(conn)
    with pytest.raises((TypeError, ValueError)):
        queue.enqueue("esc-1", "escrow.funded", {}, now_s)
    with pytest.raises((TypeError, ValueError)):
        queue.deliver_due(now_s, RecordingSender())
    assert queue.list_events() == []


def test_rejects_empty_secret(conn):
    with pytest.raises(ValueError):
        WebhookQueue(conn, secret="")


def test_schema_matches_canonical_table(conn):
    make_queue(conn)
    columns = [row[1] for row in conn.execute("PRAGMA table_info(webhook_outbox)")]
    assert columns == [
        "event_id",
        "escrow_id",
        "event_type",
        "payload_json",
        "status",
        "attempts",
        "next_attempt_at_s",
        "last_error",
        "created_at_s",
    ]
    make_queue(conn)  # init_schema is safe to call twice
