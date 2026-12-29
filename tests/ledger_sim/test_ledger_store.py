import dataclasses
import sqlite3

import pytest

from subnet_replay.ledger_sim.ledger_store import (
    GENESIS_HASH,
    InsufficientFundsError,
    JournalEntry,
    LedgerStore,
    UnbalancedJournalError,
)


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def store(conn):
    ledger = LedgerStore(conn)
    ledger.init_schema()
    return ledger


def _row_count(conn):
    return conn.execute("SELECT COUNT(*) FROM ledger_entries").fetchone()[0]


def test_schema_matches_contract(conn, store):
    columns = [(row[1], row[2], row[3], row[5]) for row in conn.execute("PRAGMA table_info(ledger_entries)")]
    assert columns == [
        ("seq_id", "INTEGER", 0, 1),
        ("tx_id", "TEXT", 1, 0),
        ("account", "TEXT", 1, 0),
        ("delta_micros", "INTEGER", 1, 0),
        ("created_at_s", "REAL", 1, 0),
        ("memo", "TEXT", 1, 0),
        ("prev_hash", "TEXT", 1, 0),
        ("entry_hash", "TEXT", 1, 0),
    ]
    store.init_schema()  # idempotent


def test_post_entries_returns_chained_entries_and_balances(store):
    minted = store.post_entries("tx-1", [("system:mint", -1_000), ("alice", 1_000)], now_s=10.0, memo="mint")
    paid = store.post_entries("tx-2", [("alice", -300), ("bob", 300)], now_s=11.5)

    assert [e.seq_id for e in minted + paid] == [1, 2, 3, 4]
    assert minted[0].prev_hash == GENESIS_HASH
    assert minted[1].prev_hash == minted[0].entry_hash
    assert paid[0].prev_hash == minted[1].entry_hash
    assert minted[0].memo == "mint" and paid[0].memo == ""
    assert store.list_entries() == minted + paid

    assert store.balance_micros("alice") == 700
    assert store.balance_micros("bob") == 300
    assert store.balance_micros("nobody") == 0
    balances = store.all_balances()
    assert balances == {"alice": 700, "bob": 300, "system:mint": -1_000}
    assert sum(balances.values()) == 0
    assert store.verify_chain() == (True, None)


def test_journal_entry_is_frozen(store):
    entry = store.post_entries("tx-1", [("system:mint", -1), ("alice", 1)], now_s=0.0)[0]
    assert isinstance(entry, JournalEntry)
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.delta_micros = 5


@pytest.mark.parametrize(
    "postings",
    [
        [("system:mint", -100), ("alice", 99)],
        [("alice", 1)],
        [("system:mint", -1), ("alice", 1), ("bob", 1)],
    ],
)
def test_unbalanced_postings_write_nothing(conn, store, postings):
    with pytest.raises(UnbalancedJournalError):
        store.post_entries("tx-bad", postings, now_s=1.0)
    assert _row_count(conn) == 0
    assert store.all_balances() == {}


def test_insufficient_funds_rejected_and_rolled_back(conn, store):
    store.post_entries("tx-1", [("system:mint", -500), ("alice", 500)], now_s=1.0)
    with pytest.raises(InsufficientFundsError):
        store.post_entries("tx-2", [("alice", -501), ("bob", 501)], now_s=2.0)
    assert _row_count(conn) == 2
    assert store.all_balances() == {"alice": 500, "system:mint": -500}

    store.post_entries("tx-3", [("alice", -500), ("bob", 500)], now_s=3.0)
    assert store.balance_micros("alice") == 0


def test_insufficient_funds_uses_net_delta_per_account(store):
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    # Alice receives 50 then spends 150 within one transaction: nets to -100 -> 0.
    store.post_entries("tx-2", [("alice", 50), ("alice", -150), ("bob", 100)], now_s=2.0)
    assert store.balance_micros("alice") == 0
    with pytest.raises(InsufficientFundsError):
        store.post_entries("tx-3", [("alice", 10), ("alice", -11), ("bob", 1)], now_s=3.0)


def test_allow_negative_accounts_is_configurable(store):
    with pytest.raises(InsufficientFundsError):
        store.post_entries("tx-1", [("system:mint", -1), ("alice", 1)], now_s=1.0, allow_negative_accounts=frozenset())
    store.post_entries("tx-2", [("treasury", -5), ("alice", 5)], now_s=2.0, allow_negative_accounts=frozenset({"treasury"}))
    assert store.balance_micros("treasury") == -5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tx_id": ""},
        {"tx_id": " tx"},
        {"tx_id": 7},
        {"postings": []},
        {"postings": [("", -1), ("alice", 1)]},
        {"postings": [("system:mint", -1.0), ("alice", 1.0)]},
        {"postings": [("system:mint", True), ("alice", -1)]},
        {"postings": [("system:mint", -(2**63) - 1), ("alice", 2**63 + 1)]},
        {"postings": [("system:mint", -1, "x"), ("alice", 1)]},
        {"now_s": float("nan")},
        {"now_s": float("inf")},
        {"now_s": "1.0"},
        {"memo": None},
    ],
)
def test_malformed_arguments_rejected(conn, store, kwargs):
    args = {"tx_id": "tx-1", "postings": [("system:mint", -1), ("alice", 1)], "now_s": 1.0, "memo": ""}
    args.update(kwargs)
    with pytest.raises(ValueError):
        store.post_entries(**args)
    assert _row_count(conn) == 0


def test_does_not_commit_callers_transaction(conn, store):
    conn.execute("BEGIN")
    store.post_entries("tx-1", [("system:mint", -10), ("alice", 10)], now_s=1.0)
    with pytest.raises(InsufficientFundsError):
        store.post_entries("tx-2", [("alice", -11), ("bob", 11)], now_s=2.0)
    assert conn.in_transaction
    assert store.balance_micros("alice") == 10
    conn.rollback()
    assert _row_count(conn) == 0


def test_commits_when_no_transaction_open(tmp_path):
    path = tmp_path / "ledger.db"
    writer = sqlite3.connect(path)
    LedgerStore(writer).init_schema()
    LedgerStore(writer).post_entries("tx-1", [("system:mint", -10), ("alice", 10)], now_s=1.0)
    assert not writer.in_transaction
    reader = sqlite3.connect(path)
    try:
        assert LedgerStore(reader).balance_micros("alice") == 10
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize(
    "column, value",
    [("delta_micros", 999), ("account", "mallory"), ("tx_id", "tx-forged"), ("memo", "edited"), ("created_at_s", 99.0)],
)
def test_verify_chain_detects_tampering(conn, store, column, value):
    store.post_entries("tx-1", [("system:mint", -1_000), ("alice", 1_000)], now_s=1.0)
    store.post_entries("tx-2", [("alice", -400), ("bob", 400)], now_s=2.0)
    assert store.verify_chain() == (True, None)

    conn.execute(f"UPDATE ledger_entries SET {column} = ? WHERE seq_id = 2", (value,))
    ok, reason = store.verify_chain()
    assert ok is False
    assert "seq_id 2" in reason


def test_verify_chain_detects_deleted_row(conn, store):
    store.post_entries("tx-1", [("system:mint", -1_000), ("alice", 1_000)], now_s=1.0)
    store.post_entries("tx-2", [("alice", -400), ("bob", 400)], now_s=2.0)
    conn.execute("DELETE FROM ledger_entries WHERE seq_id = 2")
    ok, reason = store.verify_chain()
    assert ok is False
    assert "seq_id 3" in reason


def test_verify_chain_on_empty_journal(store):
    assert store.verify_chain() == (True, None)
