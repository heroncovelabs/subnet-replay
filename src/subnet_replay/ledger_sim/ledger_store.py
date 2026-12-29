"""Append-only double-entry journal stored in SQLite.

Stdlib only. Every :meth:`LedgerStore.post_entries` call writes one row per
posting into ``ledger_entries``. The postings of a call must sum to zero, so
the sum of all account balances is always zero. Accounts outside
``allow_negative_accounts`` may never end up with a negative balance.

Each row carries ``prev_hash`` (the previous row's ``entry_hash``, or
:data:`GENESIS_HASH` for the first row) and ``entry_hash``, the SHA-256 of the
row's canonical JSON payload including ``prev_hash``. Editing any historical
row, or deleting one from the middle, breaks the chain and is reported by
:meth:`LedgerStore.verify_chain`.

Writes run inside a savepoint. When the caller already owns a transaction the
savepoint is nested in it and the caller decides when to commit; otherwise
releasing the savepoint commits the posting on its own. Either way a rejected
call leaves no rows behind.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "GENESIS_HASH",
    "InsufficientFundsError",
    "JournalEntry",
    "LedgerStore",
    "UnbalancedJournalError",
]

GENESIS_HASH = "0" * 64

_SAVEPOINT = "ledger_post_entries"

_MIN_SQLITE_INT = -(2**63)
_MAX_SQLITE_INT = 2**63 - 1

_COLUMNS = (
    "seq_id, tx_id, account, delta_micros, created_at_s, memo, prev_hash, entry_hash"
)


class UnbalancedJournalError(ValueError):
    """Raised when the postings of one call do not sum to zero."""


class InsufficientFundsError(ValueError):
    """Raised when a posting would leave a non-exempt account below zero."""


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
    prev_hash: str,
    tx_id: str,
    account: str,
    delta_micros: int,
    created_at_s: float,
    memo: str,
) -> str:
    payload = json.dumps(
        [prev_hash, tx_id, account, delta_micros, created_at_s, memo],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding whitespace")
    return value


class LedgerStore:
    """Double-entry journal over a caller-owned :class:`sqlite3.Connection`."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def init_schema(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS ledger_entries ("
            " seq_id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " tx_id TEXT NOT NULL,"
            " account TEXT NOT NULL,"
            " delta_micros INTEGER NOT NULL,"
            " created_at_s REAL NOT NULL,"
            " memo TEXT NOT NULL,"
            " prev_hash TEXT NOT NULL,"
            " entry_hash TEXT NOT NULL)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS ledger_entries_account"
            " ON ledger_entries (account)"
        )

    def post_entries(
        self,
        tx_id: str,
        postings: Sequence[tuple[str, int]],
        now_s: float,
        memo: str = "",
        allow_negative_accounts: frozenset[str] = frozenset({"system:mint"}),
    ) -> list[JournalEntry]:
        """Atomically append ``postings`` as one balanced transaction.

        Raises :class:`ValueError` for malformed arguments,
        :class:`UnbalancedJournalError` if the deltas do not sum to zero and
        :class:`InsufficientFundsError` if an account outside
        ``allow_negative_accounts`` would end below zero. Nothing is written
        when any of these is raised.
        """
        _require_text("tx_id", tx_id)
        if not isinstance(memo, str):
            raise ValueError("memo must be a string")
        if isinstance(now_s, bool) or not isinstance(now_s, (int, float)):
            raise ValueError("now_s must be a number")
        created_at_s = float(now_s)
        if not math.isfinite(created_at_s):
            raise ValueError("now_s must be finite")
        if not postings:
            raise ValueError("postings must not be empty")

        net_by_account: dict[str, int] = {}
        for posting in postings:
            if not isinstance(posting, tuple) or len(posting) != 2:
                raise ValueError(f"posting must be an (account, delta_micros) tuple: {posting!r}")
            account, delta = posting
            _require_text("account", account)
            if isinstance(delta, bool) or not isinstance(delta, int):
                raise ValueError(f"delta_micros must be an int: {delta!r}")
            if not _MIN_SQLITE_INT <= delta <= _MAX_SQLITE_INT:
                raise ValueError(f"delta_micros does not fit in a SQLite INTEGER: {delta!r}")
            net_by_account[account] = net_by_account.get(account, 0) + delta

        total = sum(net_by_account.values())
        if total != 0:
            raise UnbalancedJournalError(
                f"postings for tx {tx_id!r} sum to {total} micros, expected 0"
            )

        self._conn.execute(f"SAVEPOINT {_SAVEPOINT}")
        try:
            for account, net in net_by_account.items():
                if account in allow_negative_accounts:
                    continue
                resulting = self.balance_micros(account) + net
                if resulting < 0:
                    raise InsufficientFundsError(
                        f"account {account!r} would drop to {resulting} micros"
                    )
            entries = [
                self._append(tx_id, account, delta, created_at_s, memo)
                for account, delta in postings
            ]
        except BaseException:
            self._conn.execute(f"ROLLBACK TO {_SAVEPOINT}")
            self._conn.execute(f"RELEASE {_SAVEPOINT}")
            raise
        self._conn.execute(f"RELEASE {_SAVEPOINT}")
        return entries

    def balance_micros(self, account: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(delta_micros), 0) FROM ledger_entries WHERE account = ?",
            (account,),
        ).fetchone()
        return int(row[0])

    def all_balances(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT account, SUM(delta_micros) FROM ledger_entries"
            " GROUP BY account ORDER BY account"
        )
        return {account: int(total) for account, total in rows}

    def list_entries(self) -> list[JournalEntry]:
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM ledger_entries ORDER BY seq_id"
        )
        return [JournalEntry(*row) for row in rows]

    def verify_chain(self) -> tuple[bool, str | None]:
        """Return ``(True, None)`` if every row links to and hashes as expected.

        Otherwise return ``(False, reason)`` naming the first bad row.
        """
        expected_prev = GENESIS_HASH
        for entry in self.list_entries():
            if entry.prev_hash != expected_prev:
                return False, f"seq_id {entry.seq_id}: prev_hash does not match previous entry"
            recomputed = _entry_hash(
                entry.prev_hash,
                entry.tx_id,
                entry.account,
                entry.delta_micros,
                entry.created_at_s,
                entry.memo,
            )
            if recomputed != entry.entry_hash:
                return False, f"seq_id {entry.seq_id}: entry_hash does not match row contents"
            expected_prev = entry.entry_hash
        return True, None

    def _last_hash(self) -> str:
        row = self._conn.execute(
            "SELECT entry_hash FROM ledger_entries ORDER BY seq_id DESC LIMIT 1"
        ).fetchone()
        return GENESIS_HASH if row is None else row[0]

    def _append(
        self, tx_id: str, account: str, delta: int, created_at_s: float, memo: str
    ) -> JournalEntry:
        prev_hash = self._last_hash()
        entry_hash = _entry_hash(prev_hash, tx_id, account, delta, created_at_s, memo)
        cursor = self._conn.execute(
            "INSERT INTO ledger_entries"
            " (tx_id, account, delta_micros, created_at_s, memo, prev_hash, entry_hash)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (tx_id, account, delta, created_at_s, memo, prev_hash, entry_hash),
        )
        return JournalEntry(
            cursor.lastrowid, tx_id, account, delta, created_at_s, memo, prev_hash, entry_hash
        )
