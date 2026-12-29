"""SQLite-backed double-entry journal with a SHA-256 hash chain (stdlib only).

Every ``post_entries`` call is one transaction whose postings must sum to zero.
Each journal row stores the hash of the previous row, so any later edit of a
historical row breaks the chain and is reported by ``verify_chain``.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Sequence

GENESIS_HASH = "0" * 64

_COLUMNS = "seq_id, tx_id, account, delta_micros, created_at_s, memo, prev_hash, entry_hash"


class UnbalancedJournalError(ValueError):
    """Raised when a transaction's postings do not sum to zero."""


class InsufficientFundsError(ValueError):
    """Raised when a posting would drive a non-exempt account below zero."""


@dataclass(frozen=True)
class JournalEntry:
    seq_id: int
    tx_id: str
    account: str
    delta_micros: int
    created_at_s: float
    memo: str
    prev_hash: str
    entry_hash: str


def _entry_hash(
    seq_id: int,
    tx_id: str,
    account: str,
    delta_micros: int,
    created_at_s: float,
    memo: str,
    prev_hash: str,
) -> str:
    payload = json.dumps(
        [seq_id, tx_id, account, delta_micros, repr(float(created_at_s)), memo, prev_hash],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_postings(postings: Sequence[tuple[str, int]]) -> list[tuple[str, int]]:
    if isinstance(postings, (str, bytes)):
        raise TypeError("postings must be a sequence of (account, delta_micros) pairs")
    checked: list[tuple[str, int]] = []
    for posting in postings:
        if not isinstance(posting, tuple) or len(posting) != 2:
            raise TypeError(f"posting must be an (account, delta_micros) tuple, got {posting!r}")
        account, delta = posting
        if not isinstance(account, str) or not account.strip():
            raise ValueError(f"account must be a non-empty string, got {account!r}")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise TypeError(f"delta_micros must be an int, got {delta!r}")
        if delta == 0:
            raise ValueError(f"delta_micros must be non-zero for account {account!r}")
        checked.append((account, delta))
    if len(checked) < 2:
        raise ValueError("a journal transaction needs at least two postings")
    return checked


class LedgerStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS journal_entries (
                seq_id INTEGER PRIMARY KEY,
                tx_id TEXT NOT NULL,
                account TEXT NOT NULL,
                delta_micros INTEGER NOT NULL,
                created_at_s REAL NOT NULL,
                memo TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL UNIQUE
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_entries_account ON journal_entries(account)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_entries_tx_id ON journal_entries(tx_id)"
        )
        self._conn.commit()

    def post_entries(
        self,
        tx_id: str,
        postings: Sequence[tuple[str, int]],
        now_s: float,
        memo: str = "",
        allow_negative_accounts: frozenset[str] = frozenset({"system:mint"}),
    ) -> list[JournalEntry]:
        if not isinstance(tx_id, str) or not tx_id.strip():
            raise ValueError(f"tx_id must be a non-empty string, got {tx_id!r}")
        if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s):
            raise ValueError(f"now_s must be a finite number, got {now_s!r}")
        if not isinstance(memo, str):
            raise TypeError(f"memo must be a string, got {memo!r}")
        checked = _validate_postings(postings)

        total = sum(delta for _, delta in checked)
        if total != 0:
            raise UnbalancedJournalError(f"postings for {tx_id!r} sum to {total}, expected 0")

        net: dict[str, int] = {}
        for account, delta in checked:
            net[account] = net.get(account, 0) + delta

        created_at_s = float(now_s)
        self._conn.execute("SAVEPOINT post_entries")
        try:
            if self._conn.execute(
                "SELECT 1 FROM journal_entries WHERE tx_id = ? LIMIT 1", (tx_id,)
            ).fetchone():
                raise ValueError(f"tx_id {tx_id!r} has already been posted")
            for account, change in net.items():
                if account in allow_negative_accounts:
                    continue
                resulting = self.balance_micros(account) + change
                if resulting < 0:
                    raise InsufficientFundsError(
                        f"account {account!r} would drop to {resulting} micros in {tx_id!r}"
                    )

            row = self._conn.execute(
                "SELECT seq_id, entry_hash FROM journal_entries ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            last_seq, prev_hash = (row[0], row[1]) if row else (0, GENESIS_HASH)

            entries: list[JournalEntry] = []
            for account, delta in checked:
                last_seq += 1
                entry_hash = _entry_hash(
                    last_seq, tx_id, account, delta, created_at_s, memo, prev_hash
                )
                entry = JournalEntry(
                    last_seq, tx_id, account, delta, created_at_s, memo, prev_hash, entry_hash
                )
                self._conn.execute(
                    f"INSERT INTO journal_entries ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        entry.seq_id,
                        entry.tx_id,
                        entry.account,
                        entry.delta_micros,
                        entry.created_at_s,
                        entry.memo,
                        entry.prev_hash,
                        entry.entry_hash,
                    ),
                )
                entries.append(entry)
                prev_hash = entry_hash
        except BaseException:
            self._conn.execute("ROLLBACK TO SAVEPOINT post_entries")
            self._conn.execute("RELEASE SAVEPOINT post_entries")
            raise
        self._conn.execute("RELEASE SAVEPOINT post_entries")
        return entries

    def balance_micros(self, account: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(delta_micros), 0) FROM journal_entries WHERE account = ?",
            (account,),
        ).fetchone()
        return int(row[0])

    def all_balances(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT account, SUM(delta_micros) FROM journal_entries"
            " GROUP BY account ORDER BY account"
        ).fetchall()
        return {account: int(total) for account, total in rows}

    def list_entries(self) -> list[JournalEntry]:
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM journal_entries ORDER BY seq_id"
        ).fetchall()
        return [JournalEntry(*row) for row in rows]

    def verify_chain(self) -> tuple[bool, str | None]:
        prev_hash = GENESIS_HASH
        for entry in self.list_entries():
            if entry.prev_hash != prev_hash:
                return False, f"seq_id {entry.seq_id}: prev_hash does not match previous entry"
            expected = _entry_hash(
                entry.seq_id,
                entry.tx_id,
                entry.account,
                entry.delta_micros,
                entry.created_at_s,
                entry.memo,
                entry.prev_hash,
            )
            if entry.entry_hash != expected:
                return False, f"seq_id {entry.seq_id}: entry_hash mismatch (row was modified)"
            prev_hash = entry.entry_hash
        return True, None
