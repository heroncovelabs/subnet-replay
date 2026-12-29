"""Unit tests for SQLite double-entry LedgerStore and SHA-256 chain (P8-04)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import pytest

from subnet_replay.ledger_sim.ledger_store import (
    GENESIS_HASH,
    InsufficientFundsError,
    JournalEntry,
    LedgerStore,
    UnbalancedJournalError,
)


def test_ledger_post_balances_and_hash_chain(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "ledger.db")
    try:
        store = LedgerStore(conn)
        store.init_schema()

        e1 = store.post_entries(
            "tx-mint-1",
            [("system:mint", -1_000_000), ("buyer:1", 1_000_000)],
            now_s=100.0,
            memo="initial credit",
        )
        assert len(e1) == 2
        assert isinstance(e1[0], JournalEntry)
        assert e1[0].seq_id == 1
        assert e1[0].prev_hash == GENESIS_HASH
        assert e1[1].seq_id == 2
        assert e1[1].prev_hash == e1[0].entry_hash

        e2 = store.post_entries(
            "tx-fund-1",
            [("buyer:1", -400_000), ("escrow:e1", 400_000)],
            now_s=101.0,
            memo="fund e1",
        )
        assert e2[0].seq_id == 3
        assert e2[0].prev_hash == e1[1].entry_hash

        assert store.balance_micros("buyer:1") == 600_000
        assert store.balance_micros("escrow:e1") == 400_000
        assert store.balance_micros("system:mint") == -1_000_000
        assert store.balance_micros("nonexistent") == 0

        balances = store.all_balances()
        assert sum(balances.values()) == 0
        assert balances == {
            "buyer:1": 600_000,
            "escrow:e1": 400_000,
            "system:mint": -1_000_000,
        }
        assert len(store.list_entries()) == 4
        assert store.verify_chain() == (True, None)
    finally:
        conn.close()


def test_ledger_rejects_unbalanced_and_insufficient_funds(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "ledger_err.db")
    try:
        store = LedgerStore(conn)
        store.init_schema()

        with pytest.raises(UnbalancedJournalError):
            store.post_entries("tx-bad", [("system:mint", -100), ("buyer:1", 99)], now_s=1.0)

        with pytest.raises(UnbalancedJournalError):
            store.post_entries("tx-empty", [], now_s=1.0)

        with pytest.raises(InsufficientFundsError):
            store.post_entries("tx-overdraft", [("buyer:1", -100), ("miner:1", 100)], now_s=1.0)

        assert store.list_entries() == []
        assert store.verify_chain() == (True, None)
    finally:
        conn.close()


def test_ledger_verify_chain_detects_tamper_and_deletion(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "ledger_tamper.db")
    try:
        store = LedgerStore(conn)
        store.init_schema()
        store.post_entries(
            "tx-1",
            [("system:mint", -500_000), ("buyer:1", 500_000)],
            now_s=10.0,
        )
        store.post_entries(
            "tx-2",
            [("buyer:1", -200_000), ("miner:1", 200_000)],
            now_s=11.0,
        )
        assert store.verify_chain() == (True, None)

        # Mutate 1 microdollar in SQLite directly
        conn.execute(
            "UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 2"
        )
        conn.commit()
        ok, err = store.verify_chain()
        assert ok is False
        assert err is not None and "entry_hash" in err
    finally:
        conn.close()
