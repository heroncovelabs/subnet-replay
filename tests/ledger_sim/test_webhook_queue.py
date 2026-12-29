"""Unit tests for WebhookQueue outbox signing, backoff, and dead-lettering (P8-09)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from subnet_replay.ledger_sim.clock_and_retry import RetryPolicy
from subnet_replay.ledger_sim.webhook_queue import WebhookEvent, WebhookQueue
from subnet_replay.ledger_sim.webhook_signer import verify_webhook


def test_webhook_queue_enqueue_idempotent_and_signed_delivery(tmp_path: Path) -> None:
    secret = "whsec_queue_test"
    conn = sqlite3.connect(tmp_path / "webhooks.db")
    try:
        queue = WebhookQueue(conn, secret=secret)
        queue.init_schema()

        ev1 = queue.enqueue(
            "e1",
            "escrow.settled_paid",
            {"escrow_id": "e1", "amount_micros": 1_000_000},
            now_s=1_700_000_000.0,
        )
        ev2 = queue.enqueue(
            "e1",
            "escrow.settled_paid",
            {"escrow_id": "e1", "amount_micros": 1_000_000},
            now_s=1_700_000_010.0,
        )
        assert isinstance(ev1, WebhookEvent)
        assert ev1 == ev2
        assert len(queue.list_events()) == 1

        received: list[tuple[WebhookEvent, dict[str, str], bytes]] = []

        def sender(event: WebhookEvent, headers: dict[str, str], body: bytes) -> bool:
            received.append((event, headers, body))
            return True

        delivered = queue.deliver_due(1_700_000_005.0, sender)
        assert len(delivered) == 1
        assert delivered[0].status == "delivered"
        assert delivered[0].attempts == 1
        assert delivered[0].last_error is None

        assert len(received) == 1
        _, hdrs, payload_bytes = received[0]
        assert "X-Ormas-Signature" in hdrs
        assert (
            verify_webhook(
                secret,
                hdrs["X-Ormas-Signature"],
                payload_bytes,
                now_s=1_700_000_005.0,
            )
            is True
        )

        # Already delivered -> not re-delivered
        assert queue.deliver_due(1_700_000_010.0, sender) == []
        assert len(queue.list_events(status="delivered")) == 1
        assert queue.list_events(status="pending") == []
    finally:
        conn.close()


def test_webhook_queue_retries_and_dead_letters_at_max_attempts(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "webhooks_dlq.db")
    try:
        policy = RetryPolicy(
            base_delay_s=5.0,
            max_delay_s=20.0,
            multiplier=2.0,
            max_attempts=3,
            jitter_ratio=0.0,
        )
        queue = WebhookQueue(conn, secret="whsec_dlq", policy=policy)
        queue.init_schema()
        queue.enqueue("e-fail", "escrow.settled_paid", {"id": "e-fail"}, now_s=100.0)

        def always_fail(event: WebhookEvent, headers: dict[str, str], body: bytes) -> None:
            raise ConnectionError("downstream 503")

        # Attempt 1 at t=100 -> next due at t=105
        r1 = queue.deliver_due(100.0, always_fail)
        assert r1[0].status == "pending"
        assert r1[0].attempts == 1
        assert r1[0].next_attempt_at_s == 105.0
        assert "downstream 503" in (r1[0].last_error or "")

        # Not due yet at t=104
        assert queue.deliver_due(104.0, always_fail) == []

        # Attempt 2 at t=105 -> next due at t=115 (+10s)
        r2 = queue.deliver_due(105.0, always_fail)
        assert r2[0].status == "pending"
        assert r2[0].attempts == 2
        assert r2[0].next_attempt_at_s == 115.0

        # Attempt 3 at t=115 -> dead_letter
        r3 = queue.deliver_due(115.0, always_fail)
        assert r3[0].status == "dead_letter"
        assert r3[0].attempts == 3

        assert len(queue.list_events(status="dead_letter")) == 1
        assert queue.deliver_due(1000.0, always_fail) == []
    finally:
        conn.close()
