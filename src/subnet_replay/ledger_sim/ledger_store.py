"""SQLite double-entry journal with SHA-256 tamper-evident hash chaining."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import hmac
import json
import sqlite3

GENESIS_HASH: str = "0" * 64


class UnbalancedJournalError(ValueError):
    """Raised when a transaction's postings do not sum to zero."""


class InsufficientFundsError(ValueError):
    """Raised when a posting would drive a restricted account balance below zero."""


@dataclass(frozen=True)
class JournalEntry:
    """Single immutable double-entry ledger line linked into the hash chain."""

    seq_id: int
    tx_id: str
    account: str
    delta_micros: int
    created_at_s: float
    memo: str
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(
    seq_id: int,
    tx_id: str,
    account: str,
    delta_micros: int,
    created_at_s: float,
    memo: str,
    prev_hash: str,
) -> str:
    payload = json.dumps(
        [
            seq_id,
            tx_id,
            account,
            delta_micros,
            float(created_at_s),
            memo,
            prev_hash,
        ],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class LedgerStore:
    """Append-only SQLite double-entry ledger with cryptographic hash chain verification."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def _maybe_commit(self) -> None:
        if self._conn.isolation_level is not None and self._conn.in_transaction:
            self._conn.commit()

    def init_schema(self) -> None:
        """Enable WAL mode and create the ledger_entries table and indexes."""
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger_entries (
                seq_id INTEGER PRIMARY KEY,
                tx_id TEXT NOT NULL,
                account TEXT NOT NULL,
                delta_micros INTEGER NOT NULL,
                created_at_s REAL NOT NULL,
                memo TEXT NOT NULL DEFAULT '',
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ledger_entries_account ON ledger_entries(account)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ledger_entries_tx_id ON ledger_entries(tx_id)"
        )
        self._maybe_commit()

    def post_entries(
        self,
        tx_id: str,
        postings: Sequence[tuple[str, int]],
        now_s: float,
        memo: str = "",
        allow_negative_accounts: frozenset[str] = frozenset({"system:mint"}),
    ) -> list[JournalEntry]:
        """Validate and atomically append a balanced set of double-entry postings."""
        if not isinstance(tx_id, str) or not tx_id.strip():
            raise ValueError("tx_id must be a non-empty string")
        if not postings:
            raise UnbalancedJournalError("postings must be non-empty")

        normalized: list[tuple[str, int]] = []
        net_by_account: dict[str, int] = {}
        total_delta = 0
        for account, delta in postings:
            if not isinstance(account, str) or not account.strip():
                raise ValueError("account must be a non-empty string")
            if isinstance(delta, bool) or not isinstance(delta, int):
                raise TypeError(
                    f"delta_micros must be an int, got {type(delta).__name__}"
                )
            normalized.append((account, delta))
            total_delta += delta
            net_by_account[account] = net_by_account.get(account, 0) + delta

        if total_delta != 0:
            raise UnbalancedJournalError(
                f"postings for tx {tx_id!r} do not sum to zero (sum={total_delta})"
            )

        for account, net_delta in net_by_account.items():
            if account not in allow_negative_accounts:
                resulting = self.balance_micros(account) + net_delta
                if resulting < 0:
                    raise InsufficientFundsError(
                        f"insufficient funds in account {account!r}: resulting balance {resulting}"
                    )

        tail = self._conn.execute(
            "SELECT seq_id, entry_hash FROM ledger_entries ORDER BY seq_id DESC LIMIT 1"
        ).fetchone()
        next_seq = 1 if tail is None else int(tail[0]) + 1
        prev_hash = GENESIS_HASH if tail is None else str(tail[1])
        ts = float(now_s)

        created: list[JournalEntry] = []
        for account, delta in normalized:
            entry_hash = _compute_entry_hash(
                seq_id=next_seq,
                tx_id=tx_id,
                account=account,
                delta_micros=delta,
                created_at_s=ts,
                memo=memo,
                prev_hash=prev_hash,
            )
            self._conn.execute(
                """
                INSERT INTO ledger_entries
                    (seq_id, tx_id, account, delta_micros, created_at_s, memo, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (next_seq, tx_id, account, delta, ts, memo, prev_hash, entry_hash),
            )
            created.append(
                JournalEntry(
                    seq_id=next_seq,
                    tx_id=tx_id,
                    account=account,
                    delta_micros=delta,
                    created_at_s=ts,
                    memo=memo,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                )
            )
            next_seq += 1
            prev_hash = entry_hash

        self._maybe_commit()
        return created

    def balance_micros(self, account: str) -> int:
        """Return the current microdollar balance for a single account."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(delta_micros), 0) FROM ledger_entries WHERE account = ?",
            (account,),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def all_balances(self) -> dict[str, int]:
        """Return a deterministic account -> balance_micros mapping."""
        rows = self._conn.execute(
            """
            SELECT account, SUM(delta_micros)
            FROM ledger_entries
            GROUP BY account
            ORDER BY account ASC
            """
        ).fetchall()
        return {str(row[0]): int(row[1]) for row in rows}

    def list_entries(
        self,
        *,
        account: str | None = None,
        tx_id: str | None = None,
    ) -> list[JournalEntry]:
        """Return journal entries in seq_id order, optionally filtered."""
        clauses: list[str] = []
        params: list[object] = []
        if account is not None:
            clauses.append("account = ?")
            params.append(account)
        if tx_id is not None:
            clauses.append("tx_id = ?")
            params.append(tx_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT seq_id, tx_id, account, delta_micros, created_at_s, memo, prev_hash, entry_hash
            FROM ledger_entries
            {where}
            ORDER BY seq_id ASC
            """,
            params,
        ).fetchall()
        return [
            JournalEntry(
                seq_id=int(r[0]),
                tx_id=str(r[1]),
                account=str(r[2]),
                delta_micros=int(r[3]),
                created_at_s=float(r[4]),
                memo=str(r[5]),
                prev_hash=str(r[6]),
                entry_hash=str(r[7]),
            )
            for r in rows
        ]

    def verify_chain(self) -> tuple[bool, str | None]:
        """Verify sequence continuity, SHA-256 hash links, and per-tx double-entry balance."""
        entries = self.list_entries()
        expected_seq = 1
        expected_prev = GENESIS_HASH
        tx_sums: dict[str, int] = {}

        for entry in entries:
            if entry.seq_id != expected_seq:
                return (
                    False,
                    f"sequence gap at seq_id={entry.seq_id}, expected {expected_seq}",
                )
            if not hmac.compare_digest(entry.prev_hash, expected_prev):
                return (
                    False,
                    f"prev_hash mismatch at seq_id={entry.seq_id}",
                )
            recomputed = _compute_entry_hash(
                seq_id=entry.seq_id,
                tx_id=entry.tx_id,
                account=entry.account,
                delta_micros=entry.delta_micros,
                created_at_s=entry.created_at_s,
                memo=entry.memo,
                prev_hash=entry.prev_hash,
            )
            if not hmac.compare_digest(entry.entry_hash, recomputed):
                return (
                    False,
                    f"entry_hash mismatch at seq_id={entry.seq_id}",
                )
            tx_sums[entry.tx_id] = tx_sums.get(entry.tx_id, 0) + entry.delta_micros
            expected_seq += 1
            expected_prev = entry.entry_hash

        for tx_id, tx_sum in tx_sums.items():
            if tx_sum != 0:
                return (
                    False,
                    f"unbalanced transaction {tx_id!r}: sum={tx_sum}",
                )

        return (True, None)
