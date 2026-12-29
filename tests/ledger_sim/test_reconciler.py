"""Unit tests for idempotent database reconciler (P8-08)."""

from __future__ import annotations

from pathlib import Path

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService, escrow_hold_account
from subnet_replay.ledger_sim.reconciler import ReconcileReport, reconcile_database
from subnet_replay.ledger_sim.webhook_queue import WebhookQueue


def test_reconcile_refunds_expired_leases_and_recovers_webhooks_idempotently(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rec.db"
    clock = ManualClock(1_700_000_000.0)

    with EscrowService(db_path, clock=clock) as svc:
        queue = WebhookQueue(svc.connection, secret="whsec_rec")
        queue.init_schema()

        svc.credit_account("buyer:1", 3_000_000)

        # e1: leased and will expire at t + 60
        svc.create_and_fund("e1", "buyer:1", 1_000_000)
        svc.lease("e1", "miner:1", lease_ttl_s=60.0)

        # e2: leased and will NOT expire at t + 100 (expires at t + 300)
        svc.create_and_fund("e2", "buyer:1", 1_000_000)
        svc.lease("e2", "miner:2", lease_ttl_s=300.0)

        # e3: settled_paid directly without enqueueing a webhook (simulating crash)
        svc.create_and_fund("e3", "buyer:1", 1_000_000)
        svc.lease("e3", "miner:3", lease_ttl_s=60.0)
        svc.deliver("e3", "ref-3")
        svc.settle_paid("e3", settled_cost_micros=950_000)

    # Run reconciliation at t + 100
    report1 = reconcile_database(db_path, now_s=1_700_000_100.0)
    assert isinstance(report1, ReconcileReport)
    assert report1.expired_leases_refunded == 1
    assert report1.webhooks_enqueued == 2  # e1 (settled_refunded) + e3 (settled_paid)
    assert report1.invariants_ok is True
    assert report1.violations == ()

    # Second run at same timestamp is completely idempotent
    report2 = reconcile_database(db_path, now_s=1_700_000_100.0)
    assert report2.expired_leases_refunded == 0
    assert report2.webhooks_enqueued == 0
    assert report2.invariants_ok is True
    assert report2.violations == ()

    with EscrowService(db_path) as svc:
        assert svc.get_escrow("e1").state == "settled_refunded"
        assert svc.get_escrow("e2").state == "leased"
        assert svc.balance_micros("buyer:1") == 1_000_000
        assert svc.balance_micros(escrow_hold_account("e1")) == 0
        assert svc.balance_micros(escrow_hold_account("e2")) == 1_000_000
        events = WebhookQueue(svc.connection, secret="whsec_rec").list_events()
        assert {(e.escrow_id, e.event_type) for e in events} == {
            ("e1", "escrow.settled_refunded"),
            ("e3", "escrow.settled_paid"),
        }


def test_reconcile_without_webhook_outbox_table(tmp_path: Path) -> None:
    db_path = tmp_path / "no_outbox.db"
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(db_path, clock=clock) as svc:
        svc.credit_account("buyer:1", 500_000)
        svc.create_and_fund("e1", "buyer:1", 500_000)
        svc.lease("e1", "miner:1", lease_ttl_s=10.0)

    report = reconcile_database(db_path, now_s=1_700_000_020.0)
    assert report.expired_leases_refunded == 1
    assert report.webhooks_enqueued == 0
    assert report.invariants_ok is True
