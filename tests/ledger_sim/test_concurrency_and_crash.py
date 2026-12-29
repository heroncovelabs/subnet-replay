"""Concurrency and crash-recovery tests against a real on-disk SQLite WAL database.

Every racing thread gets its own :class:`EscrowService` (and so its own SQLite
connection), so serialisation comes from SQLite's ``BEGIN IMMEDIATE`` write
lock rather than from the per-service thread lock.
"""
import sqlite3
import threading

import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.idempotency import IdempotencyConflictError
from subnet_replay.ledger_sim.reconciler import reconcile_database
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError
from subnet_replay.ledger_sim.webhook_queue import WebhookQueue, webhook_event_id

AMOUNT = 1_000_000
BUYER = "buyer"
MINER = "miner"
LEASE_TTL_S = 60.0


class SimulatedCrash(Exception):
    """Process death after the settlement commit, before the webhook enqueue."""


@pytest.fixture
def clock():
    return ManualClock()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "ledger.db"


@pytest.fixture
def svc(db_path, clock):
    service = EscrowService(db_path, clock=clock)
    assert _scalar(db_path, "PRAGMA journal_mode") == "wal"
    service.credit_account(BUYER, 10 * AMOUNT, "mint-buyer")
    yield service
    service.close()


@pytest.fixture
def queue_conn(svc, db_path):
    conn = sqlite3.connect(db_path, timeout=30.0)
    yield conn
    conn.close()


def _delivered(svc, escrow_id):
    svc.create_and_fund(escrow_id, BUYER, AMOUNT, f"fund-{escrow_id}")
    svc.lease(escrow_id, MINER, LEASE_TTL_S, f"lease-{escrow_id}")
    return svc.deliver(escrow_id, f"ref-{escrow_id}", f"deliver-{escrow_id}")


def _race(db_path, clock, calls):
    """Run each ``call(service)`` in its own thread and service, released together.

    Returns ``(outcome, ...)`` in call order, where an outcome is the call's
    return value or the exception it raised.
    """
    services = [EscrowService(db_path, clock=clock) for _ in calls]
    outcomes = [None] * len(calls)
    barrier = threading.Barrier(len(calls))

    def worker(index):
        barrier.wait()
        try:
            outcomes[index] = calls[index](services[index])
        except Exception as exc:
            outcomes[index] = exc

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(calls))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for service in services:
        service.close()
    return outcomes


def _split(outcomes):
    successes = [o for o in outcomes if not isinstance(o, Exception)]
    failures = [o for o in outcomes if isinstance(o, Exception)]
    return successes, failures


def _scalar(db_path, sql, params=()):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql, params).fetchone()[0]
    finally:
        conn.close()


def _closing_rows(db_path, escrow_id):
    """Ledger rows that move money out of the escrow hold."""
    return _scalar(
        db_path,
        "SELECT COUNT(*) FROM ledger_entries WHERE account = ? AND delta_micros < 0",
        (f"escrow:{escrow_id}",),
    )


def _assert_conserved(svc, db_path):
    ok, problems = svc.verify_invariants()
    assert ok, problems
    assert _scalar(db_path, "SELECT SUM(delta_micros) FROM ledger_entries") == 0


def _settle_and_notify(svc, queue, op, escrow_id, key, *, crash_before_enqueue=False):
    """Client flow: settle (one committed transaction), then enqueue the webhook."""
    record = getattr(svc, op)(escrow_id, key)
    if crash_before_enqueue:
        raise SimulatedCrash(escrow_id)
    event_type = f"escrow.{record.state}"
    return queue.enqueue(
        escrow_id,
        event_type,
        {"escrow_id": escrow_id, "event_type": event_type, "state": record.state},
        svc.clock.now(),
    )


def test_racing_settle_paid_and_refund_close_each_escrow_once(svc, db_path, clock):
    escrow_ids = [f"e{i}" for i in range(4)]
    for escrow_id in escrow_ids:
        _delivered(svc, escrow_id)

    calls = []
    for escrow_id in escrow_ids:
        for attempt in range(4):
            if attempt % 2:
                calls.append(lambda s, e=escrow_id, a=attempt: s.settle_paid(e, f"pay-{e}-{a}"))
            else:
                calls.append(lambda s, e=escrow_id, a=attempt: s.settle_refund(e, f"refund-{e}-{a}"))
    outcomes = _race(db_path, clock, calls)

    successes, failures = _split(outcomes)
    assert sorted(record.escrow_id for record in successes) == escrow_ids
    assert len(failures) == len(calls) - len(escrow_ids)
    assert all(isinstance(exc, InvalidTransitionError) for exc in failures)
    for escrow_id in escrow_ids:
        assert svc.balance_micros(f"escrow:{escrow_id}") == 0
        assert _closing_rows(db_path, escrow_id) == 1
    paid = sum(record.state == "settled_paid" for record in successes)
    assert svc.balance_micros(MINER) == paid * AMOUNT
    assert svc.balance_micros(BUYER) == 10 * AMOUNT - paid * AMOUNT
    _assert_conserved(svc, db_path)


def test_racing_retries_with_one_idempotency_key_settle_once(svc, db_path, clock):
    _delivered(svc, "e1")

    outcomes = _race(db_path, clock, [lambda s: s.settle_paid("e1", "pay-e1")] * 8)

    successes, failures = _split(outcomes)
    assert failures == []
    assert len(successes) == 8
    assert all(record == successes[0] for record in successes)
    assert successes[0].state == "settled_paid"
    assert _closing_rows(db_path, "e1") == 1
    assert _scalar(
        db_path, "SELECT COUNT(*) FROM idempotency_keys WHERE key = ?", ("pay-e1",)
    ) == 1
    assert svc.balance_micros(MINER) == AMOUNT
    _assert_conserved(svc, db_path)


def test_one_key_reused_for_paid_and_refund_conflicts_instead_of_double_settling(
    svc, db_path, clock
):
    _delivered(svc, "e1")

    calls = [
        (lambda s: s.settle_paid("e1", "settle-e1"))
        if i % 2
        else (lambda s: s.settle_refund("e1", "settle-e1"))
        for i in range(8)
    ]
    outcomes = _race(db_path, clock, calls)

    successes, failures = _split(outcomes)
    assert successes and all(record == successes[0] for record in successes)
    assert all(isinstance(exc, IdempotencyConflictError) for exc in failures)
    assert len(successes) + len(failures) == 8
    assert _closing_rows(db_path, "e1") == 1
    assert svc.balance_micros("escrow:e1") == 0
    assert svc.balance_micros(MINER) + svc.balance_micros(BUYER) == 10 * AMOUNT
    _assert_conserved(svc, db_path)


def test_reconciler_racing_settle_refund_on_expired_lease_refunds_once(svc, db_path, clock):
    svc.create_and_fund("e1", BUYER, AMOUNT, "fund-e1")
    svc.lease("e1", MINER, LEASE_TTL_S, "lease-e1")
    now_s = clock.advance(LEASE_TTL_S + 1)

    calls = [
        (lambda s: reconcile_database(db_path, now_s=now_s))
        if i % 2
        else (lambda s, i=i: s.settle_refund("e1", f"refund-e1-{i}", reason="lease expired"))
        for i in range(6)
    ]
    outcomes = _race(db_path, clock, calls)

    reports = outcomes[1::2]
    refunds, refund_failures = _split(outcomes[0::2])
    assert all(isinstance(exc, InvalidTransitionError) for exc in refund_failures)
    reconciled = sum(len(report.expired_leases_refunded) for report in reports)
    assert reconciled + len(refunds) == 1
    assert svc.get_escrow("e1").state == "settled_refunded"
    assert _closing_rows(db_path, "e1") == 1
    assert svc.balance_micros(BUYER) == 10 * AMOUNT
    assert svc.balance_micros(MINER) == 0
    _assert_conserved(svc, db_path)


@pytest.mark.parametrize(
    ("op", "event_type"),
    [("settle_paid", "escrow.settled_paid"), ("settle_refund", "escrow.settled_refunded")],
)
def test_crash_before_webhook_enqueue_is_healed_by_reconcile(
    svc, db_path, clock, queue_conn, op, event_type
):
    queue = WebhookQueue(queue_conn, secret="hunter2")
    queue.init_schema()
    _delivered(svc, "e1")
    _delivered(svc, "e2")
    _settle_and_notify(svc, queue, op, "e2", f"{op}-e2")

    with pytest.raises(SimulatedCrash):
        _settle_and_notify(svc, queue, op, "e1", f"{op}-e1", crash_before_enqueue=True)
    svc.close()

    # Restart: the settlement committed but its webhook never reached the outbox.
    restarted = EscrowService(db_path, clock=clock)
    assert restarted.get_escrow("e1").state == event_type.removeprefix("escrow.")
    assert [event.escrow_id for event in queue.list_events()] == ["e2"]
    entries_before = _scalar(db_path, "SELECT COUNT(*) FROM ledger_entries")

    report = reconcile_database(db_path, now_s=clock.now())
    assert report.webhooks_enqueued == ("e1",)
    assert report.expired_leases_refunded == ()
    assert report.invariants_ok, report.violations

    rerun = reconcile_database(db_path, now_s=clock.advance(1))
    assert rerun.webhooks_enqueued == ()
    assert rerun.invariants_ok, rerun.violations

    # The client retries the whole flow with its original idempotency key.
    retried = _settle_and_notify(restarted, queue, op, "e1", f"{op}-e1")
    assert retried.event_id == webhook_event_id("e1", event_type)

    events = queue.list_events()
    assert sorted((event.escrow_id, event.event_type) for event in events) == [
        ("e1", event_type),
        ("e2", event_type),
    ]
    assert all(event.status == "pending" for event in events)
    assert _scalar(db_path, "SELECT COUNT(*) FROM ledger_entries") == entries_before
    assert _closing_rows(db_path, "e1") == 1
    assert restarted.balance_micros("escrow:e1") == 0
    _assert_conserved(restarted, db_path)
    restarted.close()


def test_concurrent_reconcilers_enqueue_a_crashed_webhook_once(svc, db_path, clock, queue_conn):
    queue = WebhookQueue(queue_conn, secret="hunter2")
    queue.init_schema()
    _delivered(svc, "e1")
    with pytest.raises(SimulatedCrash):
        _settle_and_notify(svc, queue, "settle_paid", "e1", "pay-e1", crash_before_enqueue=True)
    entries_before = _scalar(db_path, "SELECT COUNT(*) FROM ledger_entries")

    now_s = clock.now()
    reports = _race(db_path, clock, [lambda s: reconcile_database(db_path, now_s=now_s)] * 6)

    assert sum(len(report.webhooks_enqueued) for report in reports) == 1
    assert all(report.invariants_ok for report in reports)
    (event,) = queue.list_events()
    assert (event.escrow_id, event.event_type) == ("e1", "escrow.settled_paid")
    assert event.event_id == webhook_event_id("e1", "escrow.settled_paid")
    assert _scalar(db_path, "SELECT COUNT(*) FROM ledger_entries") == entries_before
    assert svc.balance_micros(MINER) == AMOUNT
    _assert_conserved(svc, db_path)
