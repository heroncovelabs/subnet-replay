"""Concurrency and crash-recovery tests against a real on-disk SQLite WAL database.

Each worker thread gets its own ``EscrowService`` (its own connection), so the
races below are serialized only by SQLite's ``BEGIN IMMEDIATE`` locking, not by
the per-instance thread lock. Assertions count winners rather than naming them,
so the outcome is the same under every thread schedule.
"""
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.idempotency import IdempotencyConflictError
from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.reconciler import reconcile_database
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError

THREADS = 8
AMOUNT = 2_500_000
BUYER = "buyer:alice"
MINER = "miner:bob"

_OUTBOX_SCHEMA = """
CREATE TABLE webhook_outbox (
    event_id TEXT PRIMARY KEY,
    escrow_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at_s REAL NOT NULL
)
"""


class SimulatedCrash(RuntimeError):
    """Stands in for the process dying between the settle commit and the enqueue."""


@pytest.fixture
def clock():
    return ManualClock(start_s=1_000.0)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "ledger.db"


@pytest.fixture
def services(db_path, clock):
    opened = [EscrowService(db_path, clock=clock) for _ in range(THREADS)]
    yield opened
    for service in opened:
        service.close()


def _delivered_escrow(svc, escrow_id):
    svc.credit_account(BUYER, AMOUNT, f"credit-{escrow_id}")
    svc.create_and_fund(escrow_id, BUYER, AMOUNT, f"fund-{escrow_id}")
    svc.lease(escrow_id, MINER, 60.0, f"lease-{escrow_id}")
    svc.deliver(escrow_id, f"ref-{escrow_id}", f"deliver-{escrow_id}")


def _race(calls):
    """Start every call at once on its own thread; return ``(value, error)`` per call."""
    barrier = threading.Barrier(len(calls), timeout=30)

    def run(call):
        barrier.wait()
        try:
            return call(), None
        except Exception as exc:
            return None, exc

    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return list(pool.map(run, calls, timeout=60))


def _balances(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return LedgerStore(conn).all_balances()


def _query(db_path, sql, params=()):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(sql, params).fetchall()


def _release_count(db_path, escrow_id):
    return _query(
        db_path,
        "SELECT COUNT(DISTINCT tx_id) FROM journal_entries WHERE tx_id = ?",
        (f"release:{escrow_id}",),
    )[0][0]


def test_services_share_a_wal_database(services, db_path):
    assert _query(db_path, "PRAGMA journal_mode") == [("wal",)]


def test_same_key_settle_paid_race_pays_exactly_once(services, db_path):
    _delivered_escrow(services[0], "e1")

    outcomes = _race([lambda s=s: s.settle_paid("e1", "settle-e1") for s in services])

    assert [error for _, error in outcomes] == [None] * THREADS
    records = {record for record, _ in outcomes}
    assert len(records) == 1
    assert records.pop().state == "settled_paid"
    assert _release_count(db_path, "e1") == 1
    balances = _balances(db_path)
    assert balances[MINER] == AMOUNT
    assert balances["escrow:e1"] == 0
    assert sum(balances.values()) == 0
    assert services[0].verify_invariants() == (True, [])


def test_distinct_key_settle_paid_race_has_one_winner(services, db_path):
    _delivered_escrow(services[0], "e1")

    outcomes = _race(
        [lambda s=s, i=i: s.settle_paid("e1", f"settle-e1-{i}") for i, s in enumerate(services)]
    )

    winners = [record for record, error in outcomes if error is None]
    losers = [error for _, error in outcomes if error is not None]
    assert len(winners) == 1 and winners[0].state == "settled_paid"
    assert len(losers) == THREADS - 1
    assert all(isinstance(error, InvalidTransitionError) for error in losers)
    assert _release_count(db_path, "e1") == 1
    balances = _balances(db_path)
    assert balances[MINER] == AMOUNT
    assert sum(balances.values()) == 0
    assert services[0].verify_invariants() == (True, [])


def test_paid_versus_refund_race_settles_each_escrow_once(services, db_path):
    escrow_ids = [f"e{n}" for n in range(4)]
    for escrow_id in escrow_ids:
        _delivered_escrow(services[0], escrow_id)

    calls = []
    for escrow_id in escrow_ids:
        for i, svc in enumerate(services):
            if i % 2:
                calls.append(lambda s=svc, e=escrow_id, i=i: s.settle_refund(e, f"refund-{e}-{i}"))
            else:
                calls.append(lambda s=svc, e=escrow_id, i=i: s.settle_paid(e, f"paid-{e}-{i}"))
    outcomes = _race(calls)

    winners = [record for record, error in outcomes if error is None]
    assert sorted(record.escrow_id for record in winners) == escrow_ids
    assert all(
        isinstance(error, InvalidTransitionError) for _, error in outcomes if error is not None
    )
    paid = sum(record.state == "settled_paid" for record in winners)
    balances = _balances(db_path)
    assert balances.get(MINER, 0) == paid * AMOUNT
    assert balances.get(BUYER, 0) == (len(escrow_ids) - paid) * AMOUNT
    for escrow_id in escrow_ids:
        assert balances[f"escrow:{escrow_id}"] == 0
        assert _release_count(db_path, escrow_id) == 1
    assert sum(balances.values()) == 0
    assert services[0].verify_invariants() == (True, [])


def test_shared_key_across_paid_and_refund_races_to_one_operation(services, db_path):
    _delivered_escrow(services[0], "e1")

    calls = [
        (lambda s=s: s.settle_refund("e1", "settle-e1")) if i % 2
        else (lambda s=s: s.settle_paid("e1", "settle-e1"))
        for i, s in enumerate(services)
    ]
    outcomes = _race(calls)

    winners = {record for record, error in outcomes if error is None}
    conflicts = [error for _, error in outcomes if error is not None]
    assert len(winners) == 1
    assert len(conflicts) == THREADS // 2
    assert all(isinstance(error, IdempotencyConflictError) for error in conflicts)
    winner = winners.pop()
    assert _release_count(db_path, "e1") == 1
    balances = _balances(db_path)
    payee = MINER if winner.state == "settled_paid" else BUYER
    assert balances[payee] == AMOUNT
    assert sum(balances.values()) == 0
    assert services[0].verify_invariants() == (True, [])


# -- crash between settle commit and webhook enqueue -------------------------


def _enqueue_webhook(db_path, record, now_s):
    """Write the outbox row the reconciler expects; the event id makes it idempotent."""
    event_type = f"escrow.{record.state}"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO webhook_outbox"
            " (event_id, escrow_id, event_type, payload_json, status, created_at_s)"
            " VALUES (?, ?, ?, '{}', 'pending', ?)",
            (f"{event_type}:{record.escrow_id}", record.escrow_id, event_type, now_s),
        )


def _settle_then_enqueue(settle, db_path, now_s, *, crash_before_enqueue=False):
    record = settle()
    if crash_before_enqueue:
        raise SimulatedCrash(f"process died after committing {record.escrow_id}")
    _enqueue_webhook(db_path, record, now_s)
    return record


def test_crash_before_webhook_enqueue_is_healed_by_reconcile(db_path, clock):
    svc = EscrowService(db_path, clock=clock)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(_OUTBOX_SCHEMA)
    for escrow_id in ("e1", "e2", "e3"):
        _delivered_escrow(svc, escrow_id)

    now_s = clock.now()
    _settle_then_enqueue(lambda: svc.settle_paid("e1", "settle-e1"), db_path, now_s)
    with pytest.raises(SimulatedCrash):
        _settle_then_enqueue(
            lambda: svc.settle_paid("e2", "settle-e2"), db_path, now_s,
            crash_before_enqueue=True,
        )
    with pytest.raises(SimulatedCrash):
        _settle_then_enqueue(
            lambda: svc.settle_refund("e3", "settle-e3"), db_path, now_s,
            crash_before_enqueue=True,
        )
    svc.close()

    journal_before = _query(db_path, "SELECT seq_id, entry_hash FROM journal_entries")
    balances_before = _balances(db_path)
    assert balances_before[MINER] == 2 * AMOUNT
    assert balances_before[BUYER] == AMOUNT

    report = reconcile_database(db_path, now_s=now_s)

    assert report.webhooks_enqueued == ("escrow.settled_paid:e2", "escrow.settled_refunded:e3")
    assert report.expired_leases_refunded == ()
    assert report.invariants_ok and report.violations == ()
    assert _query(db_path, "SELECT seq_id, entry_hash FROM journal_entries") == journal_before
    assert _balances(db_path) == balances_before

    # After restart the client retries its requests with the same idempotency keys.
    restarted = EscrowService(db_path, clock=clock)
    try:
        _settle_then_enqueue(lambda: restarted.settle_paid("e2", "settle-e2"), db_path, now_s)
        _settle_then_enqueue(lambda: restarted.settle_refund("e3", "settle-e3"), db_path, now_s)
        assert restarted.verify_invariants() == (True, [])
    finally:
        restarted.close()

    again = reconcile_database(db_path, now_s=now_s + 1.0)
    assert again.webhooks_enqueued == ()
    assert again.invariants_ok
    assert _query(db_path, "SELECT seq_id, entry_hash FROM journal_entries") == journal_before
    balances = _balances(db_path)
    assert balances == balances_before
    assert sum(balances.values()) == 0
    assert _query(
        db_path, "SELECT escrow_id, event_type FROM webhook_outbox ORDER BY escrow_id"
    ) == [
        ("e1", "escrow.settled_paid"),
        ("e2", "escrow.settled_paid"),
        ("e3", "escrow.settled_refunded"),
    ]
