import dataclasses
import sqlite3

import pytest

from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.reconciler import ReconcileReport, reconcile_database


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "ledger.db"
    conn = sqlite3.connect(path)
    LedgerStore(conn).init_schema()
    conn.execute(
        "CREATE TABLE escrows (escrow_id TEXT PRIMARY KEY, state TEXT NOT NULL,"
        " buyer_account TEXT NOT NULL, lease_expires_at_s REAL)"
    )
    conn.execute(
        "CREATE TABLE webhook_outbox (event_id TEXT PRIMARY KEY, escrow_id TEXT NOT NULL,"
        " event_type TEXT NOT NULL, payload_json TEXT NOT NULL, status TEXT NOT NULL,"
        " created_at_s REAL NOT NULL)"
    )
    conn.commit()
    conn.close()
    return path


def _add_escrow(path, escrow_id, state, held, lease_expires_at_s=None, buyer="buyer:alice"):
    conn = sqlite3.connect(path)
    ledger = LedgerStore(conn)
    ledger.post_entries(f"mint:{escrow_id}", [("system:mint", -held), (buyer, held)], now_s=1.0)
    ledger.post_entries(
        f"fund:{escrow_id}", [(buyer, -held), (f"escrow:{escrow_id}", held)], now_s=2.0
    )
    conn.execute(
        "INSERT INTO escrows VALUES (?, ?, ?, ?)", (escrow_id, state, buyer, lease_expires_at_s)
    )
    conn.commit()
    conn.close()


def _query(path, sql, params=()):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _balances(path):
    conn = sqlite3.connect(path)
    try:
        return LedgerStore(conn).all_balances()
    finally:
        conn.close()


def test_report_is_frozen(db_path):
    report = reconcile_database(db_path, now_s=10.0)
    assert report == ReconcileReport((), (), True, ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.invariants_ok = False


def test_expired_lease_is_refunded_exactly_once(db_path):
    _add_escrow(db_path, "e1", "leased", 500, lease_expires_at_s=100.0)
    _add_escrow(db_path, "e2", "leased", 300, lease_expires_at_s=100.5, buyer="buyer:bob")

    first = reconcile_database(db_path, now_s=100.0)
    assert first.expired_leases_refunded == ("e1",)
    assert first.invariants_ok and first.violations == ()
    assert _balances(db_path)["buyer:alice"] == 500
    assert _balances(db_path)["escrow:e1"] == 0
    assert _balances(db_path)["escrow:e2"] == 300
    assert _query(db_path, "SELECT escrow_id, state FROM escrows ORDER BY escrow_id") == [
        ("e1", "settled_refunded"),
        ("e2", "leased"),
    ]

    journal_rows = len(_query(db_path, "SELECT seq_id FROM journal_entries"))
    again = reconcile_database(db_path, now_s=100.0)
    assert again.expired_leases_refunded == ()
    assert again.webhooks_enqueued == ()
    assert again.invariants_ok
    assert len(_query(db_path, "SELECT seq_id FROM journal_entries")) == journal_rows
    assert _balances(db_path)["buyer:alice"] == 500


def test_non_leased_or_unexpired_escrows_are_untouched(db_path):
    _add_escrow(db_path, "e1", "funded", 200, lease_expires_at_s=1.0)
    _add_escrow(db_path, "e2", "delivered", 200, lease_expires_at_s=1.0)
    report = reconcile_database(db_path, now_s=50.0)
    assert report.expired_leases_refunded == ()
    assert _query(db_path, "SELECT state FROM escrows ORDER BY escrow_id") == [
        ("funded",),
        ("delivered",),
    ]


def test_refunded_lease_gets_one_pending_webhook(db_path):
    _add_escrow(db_path, "e1", "leased", 500, lease_expires_at_s=10.0)
    report = reconcile_database(db_path, now_s=20.0)
    assert report.webhooks_enqueued == ("escrow.settled_refunded:e1",)
    assert _query(db_path, "SELECT escrow_id, event_type, status FROM webhook_outbox") == [
        ("e1", "escrow.settled_refunded", "pending")
    ]


def test_missing_terminal_webhook_is_recovered_idempotently(db_path):
    # Simulated post-commit crash: e1 settled and paid out, but no outbox row was written.
    _add_escrow(db_path, "e1", "settled_paid", 400)
    _add_escrow(db_path, "e2", "settled_paid", 100)
    conn = sqlite3.connect(db_path)
    ledger = LedgerStore(conn)
    ledger.post_entries("pay:e1", [("escrow:e1", -400), ("seller:sam", 400)], now_s=3.0)
    ledger.post_entries("pay:e2", [("escrow:e2", -100), ("seller:sam", 100)], now_s=3.0)
    conn.execute(
        "INSERT INTO webhook_outbox VALUES ('evt-e2', 'e2', 'escrow.settled_paid', '{}',"
        " 'delivered', 3.0)"
    )
    conn.commit()
    conn.close()
    balances_before = _balances(db_path)

    first = reconcile_database(db_path, now_s=30.0)
    assert first.webhooks_enqueued == ("escrow.settled_paid:e1",)
    assert first.expired_leases_refunded == ()
    assert first.invariants_ok

    second = reconcile_database(db_path, now_s=31.0)
    assert second.webhooks_enqueued == ()
    rows = _query(db_path, "SELECT escrow_id, status FROM webhook_outbox ORDER BY escrow_id")
    assert rows == [("e1", "pending"), ("e2", "delivered")]
    assert _balances(db_path) == balances_before


def test_missing_outbox_table_is_skipped(tmp_path):
    path = tmp_path / "no_outbox.db"
    conn = sqlite3.connect(path)
    LedgerStore(conn).init_schema()
    conn.execute(
        "CREATE TABLE escrows (escrow_id TEXT PRIMARY KEY, state TEXT NOT NULL,"
        " buyer_account TEXT NOT NULL, lease_expires_at_s REAL)"
    )
    conn.commit()
    conn.close()
    _add_escrow(path, "e1", "leased", 50, lease_expires_at_s=1.0)
    report = reconcile_database(str(path), now_s=2.0)
    assert report.expired_leases_refunded == ("e1",)
    assert report.webhooks_enqueued == ()
    assert report.invariants_ok


def test_corrupted_journal_row_is_reported(db_path):
    _add_escrow(db_path, "e1", "funded", 500)
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE journal_entries SET memo = 'tampered' WHERE seq_id = 2")
    conn.commit()
    conn.close()
    report = reconcile_database(db_path, now_s=5.0)
    assert not report.invariants_ok
    assert report.violations == ("hash_chain: seq_id 2: entry_hash mismatch (row was modified)",)


def test_unbalanced_accounts_are_reported(db_path):
    _add_escrow(db_path, "e1", "funded", 500)
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE journal_entries SET delta_micros = 700 WHERE seq_id = 4")
    conn.commit()
    conn.close()
    report = reconcile_database(db_path, now_s=5.0)
    assert not report.invariants_ok
    assert "conservation: account balances sum to 200 micros, expected 0" in report.violations
    assert any(v.startswith("hash_chain: seq_id 4") for v in report.violations)


def test_terminal_escrow_with_held_funds_is_reported(db_path):
    _add_escrow(db_path, "e1", "resolved_paid", 250)
    report = reconcile_database(db_path, now_s=5.0)
    assert not report.invariants_ok
    assert report.violations == (
        "escrow_hold: escrow:e1 holds 250 micros in terminal state 'resolved_paid'",
    )


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        reconcile_database(path, now_s=1.0)
    assert not path.exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1.0"])
def test_rejects_invalid_now(db_path, bad):
    with pytest.raises(ValueError):
        reconcile_database(db_path, now_s=bad)
