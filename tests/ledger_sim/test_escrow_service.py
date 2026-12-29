import dataclasses
import threading

import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import (
    EscrowRecord,
    EscrowService,
    LeaseExpiredError,
)
from subnet_replay.ledger_sim.idempotency import IdempotencyConflictError
from subnet_replay.ledger_sim.ledger_store import InsufficientFundsError
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError


@pytest.fixture
def clock():
    return ManualClock(start_s=1_000.0)


@pytest.fixture
def svc(tmp_path, clock):
    service = EscrowService(tmp_path / "escrow.db", clock=clock)
    yield service
    service.close()


def _total(svc, accounts):
    return sum(svc.balance_micros(a) for a in ["system:mint", *accounts])


def _delivered(svc, escrow_id="e1", amount=600):
    svc.credit_account("alice", 1_000, f"credit-{escrow_id}")
    svc.create_and_fund(escrow_id, "alice", amount, f"fund-{escrow_id}")
    svc.lease(escrow_id, "miner", 60, f"lease-{escrow_id}")
    return svc.deliver(
        escrow_id, "ref-1", f"deliver-{escrow_id}", cost_micros=amount // 2, cost_known=True
    )


def _assert_ok(svc):
    ok, problems = svc.verify_invariants()
    assert ok, problems


def test_happy_path_paid(svc, clock):
    assert svc.credit_account("alice", 1_000, "c1") == 1_000
    funded = svc.create_and_fund("e1", "alice", 600, "f1")
    assert funded.state == "funded" and funded.created_at_s == 1_000.0
    assert svc.balance_micros("alice") == 400
    assert svc.balance_micros("escrow:e1") == 600

    clock.advance(5)
    leased = svc.lease("e1", "miner", 30, "l1")
    assert leased.state == "leased"
    assert leased.miner_account == "miner"
    assert leased.lease_expires_at_s == 1_035.0

    delivered = svc.deliver("e1", "ref-1", "d1", cost_micros=500, cost_known=True)
    assert delivered.state == "delivered"
    assert delivered.delivery_ref == "ref-1"
    assert delivered.settled_cost_micros == 500 and delivered.cost_known is True

    paid = svc.settle_paid("e1", "s1")
    assert paid.state == "settled_paid"
    assert svc.balance_micros("miner") == 600
    assert svc.balance_micros("escrow:e1") == 0
    assert _total(svc, ["alice", "miner", "escrow:e1"]) == 0
    assert svc.get_escrow("e1") == paid
    assert svc.list_escrows() == [paid]
    _assert_ok(svc)


def test_record_is_frozen(svc):
    record = _delivered(svc)
    assert isinstance(record, EscrowRecord)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.state = "settled_paid"


def test_refund_from_funded_returns_funds(svc):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 600, "f1")
    refunded = svc.settle_refund("e1", "r1", reason="buyer cancelled")
    assert refunded.state == "settled_refunded"
    assert svc.balance_micros("alice") == 1_000
    assert svc.balance_micros("escrow:e1") == 0
    _assert_ok(svc)


@pytest.mark.parametrize(
    ("decision", "state", "miner_balance", "alice_balance"),
    [("paid", "resolved_paid", 600, 400), ("refunded", "resolved_refunded", 0, 1_000)],
)
def test_dispute_resolution(svc, decision, state, miner_balance, alice_balance):
    _delivered(svc)
    assert svc.open_dispute("e1", "o1", reason="bad output").state == "disputed"
    resolved = svc.resolve_dispute("e1", decision, "x1")
    assert resolved.state == state
    assert svc.balance_micros("escrow:e1") == 0
    assert svc.balance_micros("miner") == miner_balance
    assert svc.balance_micros("alice") == alice_balance
    _assert_ok(svc)


@pytest.mark.parametrize("decision", ["Paid", "", "paid ", None, 1])
def test_resolve_dispute_rejects_bad_decision(svc, decision):
    _delivered(svc)
    svc.open_dispute("e1", "o1")
    with pytest.raises(ValueError):
        svc.resolve_dispute("e1", decision, "x1")
    assert svc.get_escrow("e1").state == "disputed"


def test_idempotent_replay_returns_same_result_without_side_effects(svc, clock):
    assert svc.credit_account("alice", 1_000, "c1") == 1_000
    assert svc.credit_account("alice", 1_000, "c1") == 1_000
    assert svc.balance_micros("alice") == 1_000

    first = svc.create_and_fund("e1", "alice", 600, "f1")
    clock.advance(1)
    assert svc.create_and_fund("e1", "alice", 600, "f1") == first
    assert svc.balance_micros("alice") == 400

    svc.lease("e1", "miner", 60, "l1")
    svc.deliver("e1", "ref", "d1")
    paid = svc.settle_paid("e1", "s1")
    assert svc.settle_paid("e1", "s1") == paid
    assert svc.balance_micros("miner") == 600
    _assert_ok(svc)


def test_idempotent_refund_and_resolve(svc):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 100, "f1")
    refunded = svc.settle_refund("e1", "r1")
    assert svc.settle_refund("e1", "r1") == refunded

    _delivered(svc, "e2", 200)
    svc.open_dispute("e2", "o2")
    resolved = svc.resolve_dispute("e2", "refunded", "x2")
    assert svc.resolve_dispute("e2", "refunded", "x2") == resolved
    assert svc.balance_micros("alice") == 2_000
    _assert_ok(svc)


def test_idempotency_key_reuse_with_different_payload_conflicts(svc):
    svc.credit_account("alice", 1_000, "k1")
    with pytest.raises(IdempotencyConflictError):
        svc.credit_account("alice", 999, "k1")
    with pytest.raises(IdempotencyConflictError):
        svc.create_and_fund("e1", "alice", 100, "k1")
    assert svc.balance_micros("alice") == 1_000
    assert svc.get_escrow("e1") is None


def test_insufficient_funds_is_atomic(svc):
    svc.credit_account("alice", 100, "c1")
    with pytest.raises(InsufficientFundsError):
        svc.create_and_fund("e1", "alice", 101, "f1")
    assert svc.get_escrow("e1") is None
    assert svc.balance_micros("alice") == 100
    # A failed call does not burn the key: retrying it after a top-up succeeds.
    svc.credit_account("alice", 1, "c2")
    assert svc.create_and_fund("e1", "alice", 101, "f1").state == "funded"
    _assert_ok(svc)


def test_duplicate_escrow_id_rejected(svc):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 100, "f1")
    with pytest.raises(ValueError, match="already exists"):
        svc.create_and_fund("e1", "alice", 100, "f2")
    assert svc.balance_micros("alice") == 900


@pytest.mark.parametrize("elapsed", [60, 61])
def test_deliver_rejects_expired_lease_without_mutation(svc, clock, elapsed):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 600, "f1")
    leased = svc.lease("e1", "miner", 60, "l1")
    clock.advance(elapsed)
    with pytest.raises(LeaseExpiredError):
        svc.deliver("e1", "ref", "d1", cost_micros=10, cost_known=True)
    assert issubclass(LeaseExpiredError, ValueError)
    assert svc.get_escrow("e1") == leased
    # The rejected key was not recorded, and the escrow can still be refunded.
    assert svc.settle_refund("e1", "r1").state == "settled_refunded"
    _assert_ok(svc)


def test_deliver_just_before_expiry_succeeds(svc, clock):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 600, "f1")
    svc.lease("e1", "miner", 60, "l1")
    clock.advance(59.999)
    assert svc.deliver("e1", "ref", "d1").state == "delivered"


def test_terminal_states_fail_closed(svc):
    _delivered(svc, "paid")
    svc.settle_paid("paid", "s-paid")
    svc.credit_account("alice", 1_000, "c-ref")
    svc.create_and_fund("ref", "alice", 100, "f-ref")
    svc.settle_refund("ref", "r-ref")
    _delivered(svc, "rp")
    svc.open_dispute("rp", "o-rp")
    svc.resolve_dispute("rp", "paid", "x-rp")
    _delivered(svc, "rr")
    svc.open_dispute("rr", "o-rr")
    svc.resolve_dispute("rr", "refunded", "x-rr")

    snapshot = {a: svc.balance_micros(a) for a in ["alice", "miner"]}
    for escrow_id in ["paid", "ref", "rp", "rr"]:
        before = svc.get_escrow(escrow_id)
        attempts = [
            lambda: svc.lease(escrow_id, "miner", 10, f"{escrow_id}-l"),
            lambda: svc.deliver(escrow_id, "ref", f"{escrow_id}-d"),
            lambda: svc.settle_paid(escrow_id, f"{escrow_id}-s"),
            lambda: svc.settle_refund(escrow_id, f"{escrow_id}-r"),
            lambda: svc.open_dispute(escrow_id, f"{escrow_id}-o"),
            lambda: svc.resolve_dispute(escrow_id, "paid", f"{escrow_id}-x"),
            lambda: svc.resolve_dispute(escrow_id, "refunded", f"{escrow_id}-y"),
        ]
        for attempt in attempts:
            with pytest.raises(InvalidTransitionError):
                attempt()
        assert svc.get_escrow(escrow_id) == before
    assert {a: svc.balance_micros(a) for a in ["alice", "miner"]} == snapshot
    _assert_ok(svc)


def test_illegal_non_terminal_transitions(svc):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 100, "f1")
    with pytest.raises(InvalidTransitionError):
        svc.deliver("e1", "ref", "d1")
    with pytest.raises(InvalidTransitionError):
        svc.settle_paid("e1", "s1")
    with pytest.raises(InvalidTransitionError):
        svc.open_dispute("e1", "o1")
    with pytest.raises(InvalidTransitionError):
        svc.resolve_dispute("e1", "paid", "x1")
    assert svc.get_escrow("e1").state == "funded"


def test_unknown_escrow_raises_key_error(svc):
    assert svc.get_escrow("nope") is None
    with pytest.raises(KeyError):
        svc.settle_paid("nope", "s1")


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.credit_account("", 1, "k"),
        lambda s: s.credit_account("system:mint", 1, "k"),
        lambda s: s.credit_account("escrow:e1", 1, "k"),
        lambda s: s.credit_account("alice\n", 1, "k"),
        lambda s: s.credit_account("alice", 0, "k"),
        lambda s: s.credit_account("alice", -5, "k"),
        lambda s: s.credit_account("alice", 10**16, "k"),
        lambda s: s.credit_account("alice", 1, ""),
        lambda s: s.credit_account("alice", 1, "key with space"),
        lambda s: s.credit_account("alice", 1, "k\n"),
        lambda s: s.create_and_fund("bad id", "alice", 1, "k"),
        lambda s: s.create_and_fund("e:1", "alice", 1, "k"),
        lambda s: s.create_and_fund("e1\n", "alice", 1, "k"),
        lambda s: s.lease("e1", "miner", 0, "k"),
        lambda s: s.lease("e1", "miner", -1, "k"),
        lambda s: s.lease("e1", "miner", float("inf"), "k"),
        lambda s: s.lease("e1", "miner", float("nan"), "k"),
        lambda s: s.deliver("e1", "", "k"),
        lambda s: s.deliver("e1", "ref\n", "k"),
        lambda s: s.deliver("e1", "ref", "k", cost_micros=-1),
        lambda s: s.deliver("e1", "ref", "k", cost_known=True),
    ],
)
def test_rejects_malformed_values(svc, call):
    with pytest.raises(ValueError):
        call(svc)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.credit_account("alice", True, "k"),
        lambda s: s.credit_account("alice", 1.0, "k"),
        lambda s: s.lease("e1", "miner", True, "k"),
        lambda s: s.deliver("e1", "ref", "k", cost_known=1),
        lambda s: s.settle_refund("e1", "k", reason=None),
    ],
)
def test_rejects_wrong_types(svc, call):
    with pytest.raises(TypeError):
        call(svc)


def test_deliver_rejects_cost_above_escrow(svc):
    svc.credit_account("alice", 1_000, "c1")
    svc.create_and_fund("e1", "alice", 100, "f1")
    svc.lease("e1", "miner", 60, "l1")
    with pytest.raises(ValueError, match="exceeds"):
        svc.deliver("e1", "ref", "d1", cost_micros=101, cost_known=True)
    assert svc.get_escrow("e1").state == "leased"


def test_state_persists_across_instances(tmp_path, clock):
    path = tmp_path / "escrow.db"
    first = EscrowService(path, clock=clock)
    first.credit_account("alice", 1_000, "c1")
    funded = first.create_and_fund("e1", "alice", 100, "f1")
    first.close()

    second = EscrowService(str(path), clock=clock)
    assert second.get_escrow("e1") == funded
    assert second.create_and_fund("e1", "alice", 100, "f1") == funded
    assert second.balance_micros("alice") == 900
    second.close()


def test_verify_invariants_detects_tampering(svc):
    _delivered(svc)
    svc._conn.execute("UPDATE escrows SET state = 'settled_paid' WHERE escrow_id = 'e1'")
    ok, problems = svc.verify_invariants()
    assert not ok
    assert any("escrow:e1" in p for p in problems)


def test_concurrent_settlement_has_single_winner(svc):
    _delivered(svc)
    barrier = threading.Barrier(8)
    outcomes = []

    def worker(i):
        barrier.wait()
        try:
            if i % 2:
                svc.settle_paid("e1", f"s{i}")
            else:
                svc.settle_refund("e1", f"r{i}")
            outcomes.append("ok")
        except InvalidTransitionError:
            outcomes.append("rejected")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert outcomes.count("ok") == 1
    assert outcomes.count("rejected") == 7
    assert svc.balance_micros("escrow:e1") == 0
    assert svc.balance_micros("miner") + svc.balance_micros("alice") == 1_000
    _assert_ok(svc)


def test_concurrent_same_key_applies_once(svc):
    svc.credit_account("alice", 10_000, "c1")
    barrier = threading.Barrier(8)
    results = []

    def worker():
        barrier.wait()
        results.append(svc.create_and_fund("e1", "alice", 500, "same-key"))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 8 and len(set(results)) == 1
    assert svc.balance_micros("alice") == 9_500
    _assert_ok(svc)
