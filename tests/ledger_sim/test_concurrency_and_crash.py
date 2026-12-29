"""Concurrency race and post-commit crash recovery tests (P8-15)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService, escrow_hold_account
from subnet_replay.ledger_sim.reconciler import reconcile_database
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError
from subnet_replay.ledger_sim.webhook_queue import WebhookEvent, WebhookQueue
from subnet_replay.ledger_sim.webhook_signer import verify_webhook


def test_multithreaded_duplicate_settlement_race_pays_exactly_once(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "race.db"
    clock = ManualClock(1_700_000_000.0)

    with EscrowService(db_path, clock=clock) as svc:
        svc.credit_account("buyer:race", 5_000_000)
        svc.create_and_fund("e-race", "buyer:race", 2_000_000)
        svc.lease("e-race", "miner:race", lease_ttl_s=300.0)
        svc.deliver("e-race", "ref-race")

        workers = 12
        barrier = threading.Barrier(workers)

        def attempt_settle(idx: int) -> str:
            barrier.wait()
            try:
                if idx % 2 == 0:
                    svc.settle_paid("e-race", settled_cost_micros=1_900_000)
                    return "paid"
                svc.settle_refund("e-race", reason=f"race-{idx}")
                return "refunded"
            except InvalidTransitionError:
                return "rejected"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(attempt_settle, range(workers)))

        winners = [o for o in outcomes if o != "rejected"]
        assert len(winners) == 1
        assert outcomes.count("rejected") == workers - 1

        # Verify exact financial conservation and single settlement
        ok, violations = svc.verify_invariants()
        assert ok is True
        assert violations == []
        assert svc.balance_micros(escrow_hold_account("e-race")) == 0
        if winners[0] == "paid":
            assert svc.balance_micros("miner:race") == 2_000_000
            assert svc.balance_micros("buyer:race") == 3_000_000
        else:
            assert svc.balance_micros("miner:race") == 0
            assert svc.balance_micros("buyer:race") == 5_000_000


def test_post_commit_crash_before_webhook_enqueue_recovered_by_reconciler(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "crash.db"
    secret = "whsec_crash_recovery"
    clock = ManualClock(1_700_000_000.0)

    # Simulate service committing settlement, then crashing before webhook_queue.enqueue() runs
    with EscrowService(db_path, clock=clock) as svc:
        queue = WebhookQueue(svc.connection, secret=secret)
        queue.init_schema()

        svc.credit_account("buyer:crash", 3_000_000)
        svc.create_and_fund("e-crash-1", "buyer:crash", 1_000_000)
        svc.lease("e-crash-1", "miner:crash", lease_ttl_s=120.0)
        svc.deliver("e-crash-1", "ref-crash-1")
        svc.settle_paid("e-crash-1", settled_cost_micros=900_000)
        # Crash happens here: settlement is durably committed, but webhook_outbox has 0 rows!
        assert queue.list_events() == []

    # Recovery via reconciler
    report = reconcile_database(db_path, now_s=1_700_000_050.0)
    assert report.expired_leases_refunded == 0
    assert report.webhooks_enqueued == 1
    assert report.invariants_ok is True
    assert report.violations == ()

    # Re-running reconciler is idempotent
    report_again = reconcile_database(db_path, now_s=1_700_000_055.0)
    assert report_again.webhooks_enqueued == 0
    assert report_again.invariants_ok is True

    # Recovered webhook delivers and verifies cleanly
    with EscrowService(db_path) as svc:
        queue = WebhookQueue(svc.connection, secret=secret)
        delivered_ids: list[str] = []

        def sender(ev: WebhookEvent, hdrs: dict[str, str], payload: bytes) -> bool:
            assert verify_webhook(
                secret,
                hdrs["X-Ormas-Signature"],
                payload,
                now_s=1_700_000_060.0,
            )
            delivered_ids.append(ev.escrow_id)
            return True

        delivered = queue.deliver_due(1_700_000_060.0, sender)
        assert len(delivered) == 1
        assert delivered[0].status == "delivered"
        assert delivered_ids == ["e-crash-1"]
