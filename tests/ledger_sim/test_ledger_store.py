import dataclasses
import sqlite3

import pytest

from subnet_replay.ledger_sim.ledger_store import (
    InsufficientFundsError,
    JournalEntry,
    LedgerStore,
    UnbalancedJournalError,
)


@pytest.fixture
def store():
    conn = sqlite3.connect(":memory:")
    ledger = LedgerStore(conn)
    ledger.init_schema()
    yield ledger
    conn.close()


def _row_count(store):
    return len(store.list_entries())


def test_mint_and_transfer_balances(store):
    store.post_entries("tx-1", [("system:mint", -1_000), ("alice", 1_000)], now_s=1.0)
    entries = store.post_entries(
        "tx-2", [("alice", -400), ("bob", 400)], now_s=2.0, memo="pay bob"
    )
    assert [e.seq_id for e in entries] == [3, 4]
    assert all(e.memo == "pay bob" and e.tx_id == "tx-2" for e in entries)
    assert store.balance_micros("alice") == 600
    assert store.balance_micros("bob") == 400
    assert store.balance_micros("nobody") == 0
    assert store.all_balances() == {"alice": 600, "bob": 400, "system:mint": -1_000}
    assert sum(store.all_balances().values()) == 0
    assert store.list_entries()[2:] == entries


def test_journal_entry_is_frozen(store):
    (entry, _) = store.post_entries("tx-1", [("system:mint", -5), ("alice", 5)], now_s=1.0)
    assert isinstance(entry, JournalEntry)
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.delta_micros = 10


def test_unbalanced_postings_write_nothing(store):
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    with pytest.raises(UnbalancedJournalError):
        store.post_entries("tx-2", [("alice", -50), ("bob", 49)], now_s=2.0)
    assert _row_count(store) == 2
    assert store.balance_micros("bob") == 0
    assert issubclass(UnbalancedJournalError, ValueError)


def test_insufficient_funds_writes_nothing(store):
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    with pytest.raises(InsufficientFundsError):
        store.post_entries("tx-2", [("alice", -101), ("bob", 101)], now_s=2.0)
    assert _row_count(store) == 2
    assert store.balance_micros("alice") == 100
    assert issubclass(InsufficientFundsError, ValueError)


def test_insufficient_funds_uses_net_change_per_account(store):
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    with pytest.raises(InsufficientFundsError):
        store.post_entries(
            "tx-2", [("alice", -80), ("alice", -80), ("bob", 160)], now_s=2.0
        )
    store.post_entries("tx-3", [("alice", -150), ("alice", 50), ("bob", 100)], now_s=3.0)
    assert store.balance_micros("alice") == 0


def test_custom_allow_negative_accounts(store):
    with pytest.raises(InsufficientFundsError):
        store.post_entries("tx-1", [("treasury", -10), ("alice", 10)], now_s=1.0)
    store.post_entries(
        "tx-1",
        [("treasury", -10), ("alice", 10)],
        now_s=1.0,
        allow_negative_accounts=frozenset({"treasury"}),
    )
    assert store.balance_micros("treasury") == -10
    with pytest.raises(InsufficientFundsError):
        store.post_entries(
            "tx-2",
            [("system:mint", -10), ("alice", 10)],
            now_s=2.0,
            allow_negative_accounts=frozenset(),
        )


@pytest.mark.parametrize(
    "tx_id, postings, now_s",
    [
        ("", [("system:mint", -1), ("a", 1)], 1.0),
        ("tx", [], 1.0),
        ("tx", [("a", 0), ("b", 0)], 1.0),
        ("tx", [("system:mint", -1), ("", 1)], 1.0),
        ("tx", [("system:mint", -1), ("a", True)], 1.0),
        ("tx", [("system:mint", -1.0), ("a", 1.0)], 1.0),
        ("tx", [("system:mint", -1), ("a", 1)], float("nan")),
        ("tx", [("system:mint", -1), ("a", 1)], float("inf")),
        ("tx", [("system:mint", -1, "x"), ("a", 1)], 1.0),
    ],
)
def test_malformed_input_rejected(store, tx_id, postings, now_s):
    with pytest.raises((ValueError, TypeError)):
        store.post_entries(tx_id, postings, now_s=now_s)
    assert _row_count(store) == 0


def test_duplicate_tx_id_rejected(store):
    store.post_entries("tx-1", [("system:mint", -1), ("a", 1)], now_s=1.0)
    with pytest.raises(ValueError):
        store.post_entries("tx-1", [("system:mint", -1), ("a", 1)], now_s=2.0)
    assert _row_count(store) == 2


def test_hash_chain_links_rows(store):
    assert store.verify_chain() == (True, None)
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    store.post_entries("tx-2", [("alice", -30), ("bob", 30)], now_s=2.0)
    entries = store.list_entries()
    assert entries[0].prev_hash == "0" * 64
    for prev, cur in zip(entries, entries[1:]):
        assert cur.prev_hash == prev.entry_hash
    assert all(len(e.entry_hash) == 64 for e in entries)
    assert store.verify_chain() == (True, None)


@pytest.mark.parametrize(
    "column, value",
    [("delta_micros", 99), ("account", "mallory"), ("tx_id", "tx-forged"), ("memo", "x")],
)
def test_verify_chain_detects_tampering(store, column, value):
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    store.post_entries("tx-2", [("alice", -30), ("bob", 30)], now_s=2.0)
    store._conn.execute(f"UPDATE journal_entries SET {column} = ? WHERE seq_id = 2", (value,))
    ok, reason = store.verify_chain()
    assert ok is False
    assert reason and "seq_id 2" in reason


def test_verify_chain_detects_deleted_row(store):
    store.post_entries("tx-1", [("system:mint", -100), ("alice", 100)], now_s=1.0)
    store.post_entries("tx-2", [("alice", -30), ("bob", 30)], now_s=2.0)
    store._conn.execute("DELETE FROM journal_entries WHERE seq_id = 2")
    ok, reason = store.verify_chain()
    assert ok is False
    assert "seq_id 3" in reason


def test_entries_persist_across_connections(tmp_path):
    path = tmp_path / "ledger.db"
    conn = sqlite3.connect(path)
    ledger = LedgerStore(conn)
    ledger.init_schema()
    ledger.post_entries("tx-1", [("system:mint", -7), ("alice", 7)], now_s=1.5)
    conn.close()

    reopened = LedgerStore(sqlite3.connect(path))
    reopened.init_schema()
    assert reopened.balance_micros("alice") == 7
    assert reopened.verify_chain() == (True, None)
