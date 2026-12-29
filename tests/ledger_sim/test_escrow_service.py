import dataclasses
import threading
from pathlib import Path

import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowRecord, EscrowService
from subnet_replay.ledger_sim.idempotency import IdempotencyConflictError
from subnet_replay.ledger_sim.ledger_store import InsufficientFundsError
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError

AMOUNT = 1_000_000


@pytest.fixture
def clock():
    return ManualClock()


@pytest.fixture
def svc(tmp_path, clock):
    service = EscrowService(tmp_path / "escrow.db", clock=clock)
    service.credit_account("buyer", 5 * AMOUNT, "mint-1")
    yield service
    service.close()


def _funded(svc, escrow_id="e1"):
    return svc.create_and_fund(escrow_id, "buyer", AMOUNT, f"fund-{escrow_id}")


def _delivered(svc, escrow_id="e1"):
    _funded(svc, escrow_id)
    svc.lease(escrow_id, "miner", 60, f"lease-{escrow_id}")
    return svc.deliver(escrow_id, "ref-1", f"deliver-{escrow_id}")


def _disputed(svc, escrow_id="e1"):
    _delivered(svc, escrow_id)
    return svc.open_dispute(escrow_id, f"dispute-{escrow_id}", reason="bad output")


def _assert_conserved(svc):
    ok, problems = svc.verify_invariants()
    assert ok, problems
    total = sum(
        row[0]
        for row in svc._conn.execute("SELECT SUM(delta_micros) FROM ledger_entries")
    )
    assert total == 0


def _table_counts(svc):
    return tuple(
        svc._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("escrows", "ledger_entries", "idempotency_keys")
    )


def test_exposes_db_path_clock_and_wal(tmp_path, clock):
    service = EscrowService(str(tmp_path / "x.db"), clock=clock)
    assert service.db_path == tmp_path / "x.db"
    assert isinstance(service.db_path, Path)
    assert service.clock is clock
    mode = service._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"
    service.close()


def test_record_is_frozen(svc):
    record = _funded(svc)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.state = "leased"


def test_credit_account_mints_from_system(svc):
    assert svc.balance_micros("buyer") == 5 * AMOUNT
    assert svc.balance_micros("system:mint") == -5 * AMOUNT
    _assert_conserved(svc)


def test_credit_account_is_idempotent(svc):
    assert svc.credit_account("buyer", AMOUNT, "mint-2") == 6 * AMOUNT
    assert svc.credit_account("buyer", AMOUNT, "mint-2") == 6 * AMOUNT
    assert svc.balance_micros("buyer") == 6 * AMOUNT
    with pytest.raises(IdempotencyConflictError):
        svc.credit_account("buyer", 2 * AMOUNT, "mint-2")


def test_create_and_fund_moves_funds_into_hold(svc, clock):
    record = _funded(svc)
    assert record == EscrowRecord(
        escrow_id="e1",
        buyer_account="buyer",
        miner_account=None,
        amount_micros=AMOUNT,
        state="funded",
        lease_expires_at_s=None,
        delivery_ref=None,
        created_at_s=clock.now(),
        updated_at_s=clock.now(),
        settled_cost_micros=None,
        cost_known=False,
    )
    assert svc.balance_micros("buyer") == 4 * AMOUNT
    assert svc.balance_micros("escrow:e1") == AMOUNT
    assert svc.get_escrow("e1") == record
    _assert_conserved(svc)


def test_create_and_fund_is_idempotent(svc):
    first = _funded(svc)
    counts = _table_counts(svc)
    assert _funded(svc) == first
    assert _table_counts(svc) == counts
    assert svc.balance_micros("escrow:e1") == AMOUNT
    with pytest.raises(IdempotencyConflictError):
        svc.create_and_fund("e1", "buyer", AMOUNT + 1, "fund-e1")


def test_create_and_fund_rejects_duplicate_escrow_with_new_key(svc):
    _funded(svc)
    with pytest.raises(ValueError, match="already exists"):
        svc.create_and_fund("e1", "buyer", AMOUNT, "other-key")
    assert svc.balance_micros("escrow:e1") == AMOUNT


def test_create_and_fund_is_atomic_on_insufficient_funds(svc):
    counts = _table_counts(svc)
    with pytest.raises(InsufficientFundsError):
        svc.create_and_fund("e1", "buyer", 6 * AMOUNT, "fund-big")
    assert svc.get_escrow("e1") is None
    assert _table_counts(svc) == counts
    # The failed key was not recorded, so it can be retried with a new payload.
    svc.create_and_fund("e1", "buyer", AMOUNT, "fund-big")
    _assert_conserved(svc)


def test_lease_sets_miner_and_expiry(svc, clock):
    _funded(svc)
    record = svc.lease("e1", "miner", 30, "lease-e1")
    assert record.state == "leased"
    assert record.miner_account == "miner"
    assert record.lease_expires_at_s == clock.now() + 30


def test_deliver_records_ref_and_cost(svc):
    _funded(svc)
    svc.lease("e1", "miner", 30, "lease-e1")
    record = svc.deliver("e1", "ref-9", "deliver-e1", cost_micros=400, cost_known=True)
    assert record.state == "delivered"
    assert record.delivery_ref == "ref-9"
    assert record.settled_cost_micros == 400
    assert record.cost_known is True
    assert svc.get_escrow("e1") == record


@pytest.mark.parametrize("elapsed", [30, 31])
def test_deliver_rejects_expired_lease_without_mutation(svc, clock, elapsed):
    _funded(svc)
    leased = svc.lease("e1", "miner", 30, "lease-e1")
    counts = _table_counts(svc)
    clock.advance(elapsed)
    with pytest.raises(ValueError, match="expired"):
        svc.deliver("e1", "ref-1", "deliver-e1")
    assert svc.get_escrow("e1") == leased
    assert _table_counts(svc) == counts


def test_deliver_just_before_expiry_succeeds(svc, clock):
    _funded(svc)
    svc.lease("e1", "miner", 30, "lease-e1")
    clock.advance(29.999)
    assert svc.deliver("e1", "ref-1", "deliver-e1").state == "delivered"


def test_expired_lease_can_be_refunded(svc, clock):
    _funded(svc)
    svc.lease("e1", "miner", 30, "lease-e1")
    clock.advance(60)
    record = svc.settle_refund("e1", "refund-e1", reason="lease expired")
    assert record.state == "settled_refunded"
    assert svc.balance_micros("buyer") == 5 * AMOUNT
    _assert_conserved(svc)


def test_settle_paid_moves_hold_to_miner(svc):
    _delivered(svc)
    record = svc.settle_paid("e1", "pay-e1")
    assert record.state == "settled_paid"
    assert svc.balance_micros("escrow:e1") == 0
    assert svc.balance_micros("miner") == AMOUNT
    assert svc.balance_micros("buyer") == 4 * AMOUNT
    _assert_conserved(svc)


def test_settle_paid_is_idempotent(svc):
    _delivered(svc)
    first = svc.settle_paid("e1", "pay-e1")
    counts = _table_counts(svc)
    assert svc.settle_paid("e1", "pay-e1") == first
    assert _table_counts(svc) == counts
    assert svc.balance_micros("miner") == AMOUNT


def test_settle_refund_returns_hold_to_buyer_and_is_idempotent(svc):
    _funded(svc)
    first = svc.settle_refund("e1", "refund-e1", reason="cancelled")
    assert first.state == "settled_refunded"
    assert svc.settle_refund("e1", "refund-e1", reason="cancelled") == first
    with pytest.raises(IdempotencyConflictError):
        svc.settle_refund("e1", "refund-e1", reason="other")
    assert svc.balance_micros("buyer") == 5 * AMOUNT
    _assert_conserved(svc)


@pytest.mark.parametrize(
    "decision, state, recipient, buyer_balance",
    [
        ("paid", "resolved_paid", "miner", 4 * AMOUNT),
        ("refunded", "resolved_refunded", "buyer", 5 * AMOUNT),
    ],
)
def test_resolve_dispute(svc, decision, state, recipient, buyer_balance):
    assert _disputed(svc).state == "disputed"
    assert svc.balance_micros("escrow:e1") == AMOUNT
    first = svc.resolve_dispute("e1", decision, "resolve-e1")
    assert first.state == state
    assert svc.resolve_dispute("e1", decision, "resolve-e1") == first
    assert svc.balance_micros("escrow:e1") == 0
    assert svc.balance_micros("buyer") == buyer_balance
    assert svc.balance_micros(recipient) >= AMOUNT
    _assert_conserved(svc)


@pytest.mark.parametrize("decision", ["Paid", "paid ", "", "refund", None])
def test_resolve_dispute_rejects_unknown_decision(svc, decision):
    _disputed(svc)
    with pytest.raises(ValueError):
        svc.resolve_dispute("e1", decision, "resolve-e1")
    assert svc.get_escrow("e1").state == "disputed"


def _settled_paid(svc):
    _delivered(svc)
    svc.settle_paid("e1", "pay-e1")


def _settled_refunded(svc):
    _funded(svc)
    svc.settle_refund("e1", "refund-e1")


def _resolved_paid(svc):
    _disputed(svc)
    svc.resolve_dispute("e1", "paid", "resolve-e1")


def _resolved_refunded(svc):
    _disputed(svc)
    svc.resolve_dispute("e1", "refunded", "resolve-e1")


@pytest.mark.parametrize(
    "reach_terminal", [_settled_paid, _settled_refunded, _resolved_paid, _resolved_refunded]
)
def test_post_terminal_transitions_fail_closed(svc, reach_terminal):
    reach_terminal(svc)
    terminal = svc.get_escrow("e1")
    counts = _table_counts(svc)
    attempts = [
        lambda: svc.lease("e1", "miner", 30, "t-lease"),
        lambda: svc.deliver("e1", "ref-2", "t-deliver"),
        lambda: svc.settle_paid("e1", "t-pay"),
        lambda: svc.settle_refund("e1", "t-refund"),
        lambda: svc.open_dispute("e1", "t-dispute"),
        lambda: svc.resolve_dispute("e1", "paid", "t-resolve-paid"),
        lambda: svc.resolve_dispute("e1", "refunded", "t-resolve-refunded"),
    ]
    for attempt in attempts:
        with pytest.raises(InvalidTransitionError):
            attempt()
    assert svc.get_escrow("e1") == terminal
    assert _table_counts(svc) == counts
    _assert_conserved(svc)


def test_out_of_order_transitions_are_rejected(svc):
    _funded(svc)
    with pytest.raises(InvalidTransitionError):
        svc.settle_paid("e1", "pay-early")
    with pytest.raises(InvalidTransitionError):
        svc.deliver("e1", "ref", "deliver-early")
    with pytest.raises(InvalidTransitionError):
        svc.open_dispute("e1", "dispute-early")


def test_unknown_escrow_is_rejected(svc):
    assert svc.get_escrow("missing") is None
    with pytest.raises(ValueError, match="unknown escrow"):
        svc.settle_paid("missing", "pay-missing")


def test_key_reused_across_operations_conflicts(svc):
    _funded(svc)
    with pytest.raises(IdempotencyConflictError):
        svc.lease("e1", "miner", 30, "fund-e1")


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.credit_account("buyer", 0, "k"),
        lambda s: s.credit_account("buyer", -1, "k"),
        lambda s: s.credit_account("buyer", 10**15 + 1, "k"),
        lambda s: s.credit_account("escrow:e1", 1, "k"),
        lambda s: s.credit_account("system:mint", 1, "k"),
        lambda s: s.credit_account("buyer", 1, ""),
        lambda s: s.credit_account("buyer", 1, " k"),
        lambda s: s.create_and_fund("", "buyer", 1, "k"),
        lambda s: s.create_and_fund("e1\n", "buyer", 1, "k"),
        lambda s: s.create_and_fund("e1", "", 1, "k"),
        lambda s: s.create_and_fund("e1", "buyer", 0, "k"),
        lambda s: s.lease("e1", "miner", 0, "k"),
        lambda s: s.lease("e1", "miner", -5, "k"),
        lambda s: s.lease("e1", "miner", float("nan"), "k"),
        lambda s: s.lease("e1", "miner", float("inf"), "k"),
        lambda s: s.lease("e1", "escrow:x", 30, "k"),
        lambda s: s.deliver("e1", "", "k"),
        lambda s: s.deliver("e1", "ref", "k", cost_micros=-1),
        lambda s: s.deliver("e1", "ref", "k", cost_known=True),
    ],
)
def test_malformed_arguments_raise_value_error(svc, call):
    _funded(svc)
    counts = _table_counts(svc)
    with pytest.raises(ValueError):
        call(svc)
    assert _table_counts(svc) == counts


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.credit_account("buyer", True, "k"),
        lambda s: s.credit_account("buyer", 1.0, "k"),
        lambda s: s.lease("e1", "miner", "30", "k"),
        lambda s: s.deliver("e1", "ref", "k", cost_known=1),
    ],
)
def test_wrong_types_raise_type_error(svc, call):
    _funded(svc)
    with pytest.raises(TypeError):
        call(svc)


def test_deliver_rejects_cost_above_amount(svc):
    _funded(svc)
    svc.lease("e1", "miner", 30, "lease-e1")
    with pytest.raises(ValueError, match="exceeds"):
        svc.deliver("e1", "ref", "deliver-e1", cost_micros=AMOUNT + 1)
    assert svc.get_escrow("e1").state == "leased"


def test_list_escrows_and_persistence(tmp_path, clock):
    path = tmp_path / "escrow.db"
    service = EscrowService(path, clock=clock)
    service.credit_account("buyer", 3 * AMOUNT, "mint")
    for escrow_id in ("a", "b"):
        _funded(service, escrow_id)
    service.close()

    reopened = EscrowService(path, clock=clock)
    assert [r.escrow_id for r in reopened.list_escrows()] == ["a", "b"]
    assert reopened.create_and_fund("a", "buyer", AMOUNT, "fund-a").state == "funded"
    assert reopened.balance_micros("buyer") == AMOUNT
    _assert_conserved(reopened)
    reopened.close()


def test_verify_invariants_detects_tampering(svc):
    _funded(svc)
    svc._conn.execute("UPDATE escrows SET amount_micros = 5 WHERE escrow_id = 'e1'")
    ok, problems = svc.verify_invariants()
    assert not ok
    assert any("e1" in p for p in problems)


def test_concurrent_settlement_pays_exactly_once(svc):
    _delivered(svc)
    results, errors = [], []
    barrier = threading.Barrier(8)

    def worker(i):
        barrier.wait()
        try:
            if i % 2:
                results.append(svc.settle_paid("e1", f"pay-{i}"))
            else:
                results.append(svc.settle_refund("e1", f"refund-{i}"))
        except InvalidTransitionError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 1 and len(errors) == 7
    assert svc.balance_micros("escrow:e1") == 0
    assert svc.balance_micros("miner") + svc.balance_micros("buyer") == 5 * AMOUNT
    _assert_conserved(svc)


def test_concurrent_funding_and_crediting_conserves_money(svc):
    errors = []

    def worker(i):
        try:
            svc.credit_account(f"acct-{i}", AMOUNT, f"acct-mint-{i}")
            svc.create_and_fund(f"e{i}", f"acct-{i}", AMOUNT, f"fund-{i}")
            svc.create_and_fund(f"e{i}", f"acct-{i}", AMOUNT, f"fund-{i}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(svc.list_escrows()) == 10
    assert all(svc.balance_micros(f"escrow:e{i}") == AMOUNT for i in range(10))
    _assert_conserved(svc)


def test_two_services_share_one_database(tmp_path, clock):
    path = tmp_path / "shared.db"
    first = EscrowService(path, clock=clock)
    second = EscrowService(path, clock=clock)
    first.credit_account("buyer", AMOUNT, "mint")
    _funded(first)
    assert second.get_escrow("e1").state == "funded"
    assert second.create_and_fund("e1", "buyer", AMOUNT, "fund-e1").state == "funded"
    with pytest.raises(InvalidTransitionError):
        second.open_dispute("e1", "dispute")
    _assert_conserved(second)
    first.close()
    second.close()
