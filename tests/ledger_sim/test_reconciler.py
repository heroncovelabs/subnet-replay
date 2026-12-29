import dataclasses
import math
import sqlite3

import pytest

from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.reconciler import ReconcileReport, reconcile_database
from subnet_replay.ledger_sim.webhook_queue import WebhookQueue, webhook_event_id

NOW = 1_700_000_000.0
BUYER = "buyer:alice"


def _create_schema(conn, *, with_outbox=True):
    LedgerStore(conn).init_schema()
    conn.execute(
        "CREATE TABLE escrows ("
        " escrow_id TEXT PRIMARY KEY,"
        " state TEXT NOT NULL,"
        " buyer_account TEXT NOT NULL,"
        " lease_expires_at_s REAL)"
    )
    if with_outbox:
        conn.execute(
            "CREATE TABLE webhook_outbox ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " escrow_id TEXT NOT NULL,"
            " event_type TEXT NOT NULL,"
            " status TEXT NOT NULL,"
            " payload_json TEXT NOT NULL,"
            " created_at_s REAL NOT NULL,"
            " UNIQUE (escrow_id, event_type))"
        )
    conn.commit()


def _add_escrow(conn, escrow_id, state, *, held=0, expires_at_s=None):
    ledger = LedgerStore(conn)
    if held:
        ledger.post_entries(f"mint:{escrow_id}", [("system:mint", -held), (BUYER, held)], NOW)
        ledger.post_entries(
            f"fund:{escrow_id}", [(BUYER, -held), (f"escrow:{escrow_id}", held)], NOW
        )
    conn.execute(
        "INSERT INTO escrows (escrow_id, state, buyer_account, lease_expires_at_s)"
        " VALUES (?, ?, ?, ?)",
        (escrow_id, state, BUYER, expires_at_s),
    )
    conn.commit()


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "ledger.db"
    conn = sqlite3.connect(path)
    _create_schema(conn)
    conn.close()
    return path


def _open(path):
    return sqlite3.connect(path)


def _state(conn, escrow_id):
    return conn.execute(
        "SELECT state FROM escrows WHERE escrow_id = ?", (escrow_id,)
    ).fetchone()[0]


def _outbox(conn):
    return conn.execute(
        "SELECT escrow_id, event_type, status FROM webhook_outbox ORDER BY escrow_id, event_type"
    ).fetchall()


def test_report_is_frozen():
    report = ReconcileReport((), (), True, ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.invariants_ok = False


def test_clean_database_reports_nothing(db_path):
    report = reconcile_database(db_path, now_s=NOW)
    assert report == ReconcileReport((), (), True, ())


def test_expired_lease_is_refunded_exactly_once(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "e1", "leased", held=2_500_000, expires_at_s=NOW - 1)
    conn.close()

    first = reconcile_database(db_path, now_s=NOW)
    assert first.expired_leases_refunded == ("e1",)
    assert first.invariants_ok, first.violations

    second = reconcile_database(db_path, now_s=NOW + 3600)
    assert second.expired_leases_refunded == ()
    assert second.webhooks_enqueued == ()
    assert second.invariants_ok, second.violations

    conn = _open(db_path)
    ledger = LedgerStore(conn)
    assert _state(conn, "e1") == "settled_refunded"
    assert ledger.balance_micros("escrow:e1") == 0
    assert ledger.balance_micros(BUYER) == 2_500_000
    refund_rows = conn.execute(
        "SELECT COUNT(*) FROM ledger_entries WHERE tx_id = 'reconcile-refund:e1'"
    ).fetchone()[0]
    assert refund_rows == 2
    conn.close()


def test_lease_expiring_exactly_now_is_refunded(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "e1", "leased", held=100, expires_at_s=NOW)
    conn.close()
    assert reconcile_database(db_path, now_s=NOW).expired_leases_refunded == ("e1",)


def test_unexpired_and_non_leased_escrows_are_left_alone(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "future", "leased", held=100, expires_at_s=NOW + 1)
    _add_escrow(conn, "no-expiry", "leased", held=100, expires_at_s=None)
    _add_escrow(conn, "funded", "funded", held=100, expires_at_s=NOW - 10)
    conn.close()

    report = reconcile_database(db_path, now_s=NOW)
    assert report.expired_leases_refunded == ()
    assert report.invariants_ok, report.violations

    conn = _open(db_path)
    assert _state(conn, "future") == "leased"
    assert _state(conn, "no-expiry") == "leased"
    assert _state(conn, "funded") == "funded"
    conn.close()


def test_refund_enqueues_its_terminal_webhook_once(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "e1", "leased", held=100, expires_at_s=NOW - 1)
    conn.close()

    assert reconcile_database(db_path, now_s=NOW).webhooks_enqueued == ("e1",)
    assert reconcile_database(db_path, now_s=NOW).webhooks_enqueued == ()

    conn = _open(db_path)
    assert _outbox(conn) == [("e1", "escrow.settled_refunded", "pending")]
    conn.close()


def test_missing_terminal_webhooks_are_recovered_idempotently(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "paid", "settled_paid")
    _add_escrow(conn, "resolved", "resolved_refunded")
    _add_escrow(conn, "already", "settled_paid")
    _add_escrow(conn, "open", "delivered")
    conn.execute(
        "INSERT INTO webhook_outbox (escrow_id, event_type, status, payload_json, created_at_s)"
        " VALUES ('already', 'escrow.settled_paid', 'delivered', '{}', ?)",
        (NOW,),
    )
    conn.commit()
    entries_before = conn.execute("SELECT COUNT(*) FROM ledger_entries").fetchone()[0]
    conn.close()

    first = reconcile_database(db_path, now_s=NOW)
    assert first.webhooks_enqueued == ("paid", "resolved")
    second = reconcile_database(db_path, now_s=NOW)
    assert second.webhooks_enqueued == ()

    conn = _open(db_path)
    assert _outbox(conn) == [
        ("already", "escrow.settled_paid", "delivered"),
        ("paid", "escrow.settled_paid", "pending"),
        ("resolved", "escrow.resolved_refunded", "pending"),
    ]
    entries_after = conn.execute("SELECT COUNT(*) FROM ledger_entries").fetchone()[0]
    assert entries_after == entries_before
    conn.close()


def test_missing_webhook_is_recovered_into_canonical_outbox(tmp_path):
    path = tmp_path / "canonical.db"
    conn = sqlite3.connect(path)
    _create_schema(conn, with_outbox=False)
    WebhookQueue(conn, secret="whsec").init_schema()
    _add_escrow(conn, "paid", "settled_paid")
    conn.close()

    assert reconcile_database(path, now_s=NOW).webhooks_enqueued == ("paid",)
    assert reconcile_database(path, now_s=NOW).webhooks_enqueued == ()

    conn = sqlite3.connect(path)
    queue = WebhookQueue(conn, secret="whsec")
    (event,) = queue.list_events()
    assert event.event_id == webhook_event_id("paid", "escrow.settled_paid")
    assert (event.status, event.attempts, event.next_attempt_at_s) == ("pending", 0, NOW)
    replayed = queue.enqueue("paid", "escrow.settled_paid", {"other": 1}, NOW + 5)
    assert replayed == event
    conn.close()


def test_missing_outbox_table_is_skipped(tmp_path):
    path = tmp_path / "no_outbox.db"
    conn = sqlite3.connect(path)
    _create_schema(conn, with_outbox=False)
    _add_escrow(conn, "e1", "leased", held=100, expires_at_s=NOW - 1)
    conn.close()

    report = reconcile_database(path, now_s=NOW)
    assert report.expired_leases_refunded == ("e1",)
    assert report.webhooks_enqueued == ()
    assert report.invariants_ok


def test_corrupted_journal_row_is_reported(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "e1", "funded", held=100)
    conn.execute("UPDATE ledger_entries SET memo = 'tampered' WHERE seq_id = 2")
    conn.commit()
    conn.close()

    report = reconcile_database(db_path, now_s=NOW)
    assert not report.invariants_ok
    assert report.violations == (
        "journal hash chain broken: seq_id 2: entry_hash does not match row contents",
    )


def test_unbalanced_accounts_are_reported(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "e1", "funded", held=100)
    conn.execute("UPDATE ledger_entries SET delta_micros = 150 WHERE seq_id = 2")
    conn.commit()
    conn.close()

    report = reconcile_database(db_path, now_s=NOW)
    assert not report.invariants_ok
    assert "ledger balances sum to 50 micros, expected 0" in report.violations
    assert any(v.startswith("journal hash chain broken: seq_id 2") for v in report.violations)


def test_terminal_escrow_with_held_funds_is_reported(db_path):
    conn = _open(db_path)
    _add_escrow(conn, "e1", "settled_paid", held=700)
    conn.close()

    report = reconcile_database(db_path, now_s=NOW)
    assert not report.invariants_ok
    assert report.violations == ("escrow e1 is settled_paid but escrow:e1 holds 700 micros",)


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        reconcile_database(path, now_s=NOW)
    assert not path.exists()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_now_is_rejected(db_path, bad):
    with pytest.raises(ValueError):
        reconcile_database(db_path, now_s=bad)


@pytest.mark.parametrize("bad", [True, "1700000000", None])
def test_non_numeric_now_is_rejected(db_path, bad):
    with pytest.raises(TypeError):
        reconcile_database(db_path, now_s=bad)
