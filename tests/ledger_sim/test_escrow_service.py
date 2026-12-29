"""Unit tests for transactional EscrowService (P8-07)."""

from __future__ import annotations

from pathlib import Path
import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import (
    EscrowAlreadyExistsError,
    EscrowNotFoundError,
    EscrowRecord,
    EscrowService,
    LeaseExpiredError,
    MINT_ACCOUNT,
    escrow_hold_account,
)
from subnet_replay.ledger_sim.idempotency import IdempotencyConflictError
from subnet_replay.ledger_sim.ledger_store import InsufficientFundsError
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError


def test_escrow_happy_path_paid_and_invariants(tmp_path: Path) -> None:
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(tmp_path / "escrow.db", clock=clock) as svc:
        bal = svc.credit_account("buyer:1", 5_000_000)
        assert bal == 5_000_000
        assert svc.balance_micros(MINT_ACCOUNT) == -5_000_000

        rec = svc.create_and_fund("e1", "buyer:1", 2_000_000)
        assert isinstance(rec, EscrowRecord)
        assert rec.state == "funded"
        assert svc.balance_micros("buyer:1") == 3_000_000
        assert svc.balance_micros(escrow_hold_account("e1")) == 2_000_000

        clock.advance(5.0)
        leased = svc.lease("e1", "miner:1", lease_ttl_s=60.0)
        assert leased.state == "leased"
        assert leased.miner_account == "miner:1"
        assert leased.lease_expires_at_s == 1_700_000_065.0

        clock.advance(10.0)
        delivered = svc.deliver("e1", "sha256:abc123")
        assert delivered.state == "delivered"
        assert delivered.delivery_ref == "sha256:abc123"

        clock.advance(5.0)
        paid = svc.settle_paid("e1", settled_cost_micros=1_850_000)
        assert paid.state == "settled_paid"
        assert paid.settled_cost_micros == 1_850_000
        assert paid.cost_known is True

        assert svc.balance_micros("miner:1") == 2_000_000
        assert svc.balance_micros(escrow_hold_account("e1")) == 0
        assert svc.get_escrow("e1") == paid
        assert len(svc.list_escrows()) == 1

        ok, violations = svc.verify_invariants()
        assert ok is True
        assert violations == []


def test_escrow_rejects_expired_lease_delivery_and_allows_refund(tmp_path: Path) -> None:
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(tmp_path / "expired.db", clock=clock) as svc:
        svc.credit_account("buyer:1", 1_000_000)
        svc.create_and_fund("e-exp", "buyer:1", 1_000_000)
        svc.lease("e-exp", "miner:1", lease_ttl_s=30.0)

        clock.advance(30.0)
        with pytest.raises(LeaseExpiredError):
            svc.deliver("e-exp", "late-delivery")

        assert svc.get_escrow("e-exp").state == "leased"

        refunded = svc.settle_refund("e-exp", reason="expired")
        assert refunded.state == "settled_refunded"
        assert svc.balance_micros("buyer:1") == 1_000_000
        assert svc.balance_micros(escrow_hold_account("e-exp")) == 0
        assert svc.verify_invariants() == (True, [])


def test_escrow_dispute_paths_and_error_guards(tmp_path: Path) -> None:
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(tmp_path / "dispute.db", clock=clock) as svc:
        svc.credit_account("buyer:1", 4_000_000)

        with pytest.raises(InsufficientFundsError):
            svc.create_and_fund("e-too-big", "buyer:1", 5_000_000)

        # Dispute resolved -> paid
        svc.create_and_fund("e-d1", "buyer:1", 1_000_000)
        with pytest.raises(EscrowAlreadyExistsError):
            svc.create_and_fund("e-d1", "buyer:1", 1_000_000)

        svc.lease("e-d1", "miner:1", lease_ttl_s=60.0)
        svc.deliver("e-d1", "ref-1")
        svc.open_dispute("e-d1", reason="quality check")
        res1 = svc.resolve_dispute("e-d1", pay_miner=True, settled_cost_micros=900_000)
        assert res1.state == "resolved_paid"
        assert res1.cost_known is True
        assert svc.balance_micros("miner:1") == 1_000_000

        # Cannot transition out of terminal state
        with pytest.raises(InvalidTransitionError):
            svc.settle_refund("e-d1")

        # Dispute resolved -> refunded
        svc.create_and_fund("e-d2", "buyer:1", 1_000_000)
        svc.lease("e-d2", "miner:2", lease_ttl_s=60.0)
        svc.deliver("e-d2", "ref-2")
        svc.open_dispute("e-d2")
        res2 = svc.resolve_dispute("e-d2", pay_miner=False)
        assert res2.state == "resolved_refunded"
        assert svc.balance_micros("buyer:1") == 3_000_000
        assert svc.balance_micros("miner:2") == 0

        with pytest.raises(EscrowNotFoundError):
            svc.get_escrow("does-not-exist")

        # Idempotency check on EscrowService methods
        c1 = svc.credit_account("buyer:1", 500_000, idempotency_key="cred-1")
        c2 = svc.credit_account("buyer:1", 500_000, idempotency_key="cred-1")
        assert c1 == c2 == 3_500_000
        with pytest.raises(IdempotencyConflictError):
            svc.credit_account("buyer:1", 999_000, idempotency_key="cred-1")

        assert svc.verify_invariants() == (True, [])
