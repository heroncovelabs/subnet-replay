"""SQLite-backed escrow service tying the ledger simulator pieces together.

Stdlib only. One SQLite database (WAL journaling) holds the ``escrows``
table, the :class:`LedgerStore` journal ``ledger_entries`` and the
:class:`IdempotencyStore` table ``idempotency_keys``. Every mutating call runs
under a thread lock inside one ``BEGIN IMMEDIATE`` transaction that covers the
idempotency lookup, the state change, the ledger postings and the recorded
response, so a call either fully happens or leaves nothing behind.

Funds for escrow ``X`` are held in the ledger account ``escrow:X``. Funding
moves ``amount_micros`` from the buyer into the hold; settling or resolving
moves the whole hold to the miner (paid) or back to the buyer (refunded).
Repeating a call with the same idempotency key and arguments returns the
original response without touching the database again.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from subnet_replay.ledger_sim.clock_and_retry import SystemClock, is_lease_expired
from subnet_replay.ledger_sim.idempotency import IdempotencyStore, payload_digest
from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.money import MAX_MICROS
from subnet_replay.ledger_sim.state_machine import EscrowState, require_transition

__all__ = ["MINT_ACCOUNT", "EscrowRecord", "EscrowService", "escrow_account"]

MINT_ACCOUNT = "system:mint"

_RESERVED_PREFIXES = ("escrow:", "system:")

_HOLDING_STATES = frozenset({
    EscrowState.FUNDED,
    EscrowState.LEASED,
    EscrowState.DELIVERED,
    EscrowState.DISPUTED,
})

_RESOLUTIONS = {
    "paid": EscrowState.RESOLVED_PAID,
    "refunded": EscrowState.RESOLVED_REFUNDED,
}

_CREATE_ESCROWS_SQL = """
CREATE TABLE IF NOT EXISTS escrows (
    escrow_id TEXT PRIMARY KEY,
    buyer_account TEXT NOT NULL,
    miner_account TEXT,
    amount_micros INTEGER NOT NULL,
    state TEXT NOT NULL,
    lease_expires_at_s REAL,
    delivery_ref TEXT,
    created_at_s REAL NOT NULL,
    updated_at_s REAL NOT NULL,
    settled_cost_micros INTEGER,
    cost_known INTEGER NOT NULL DEFAULT 0
)
"""

_COLUMNS = (
    "escrow_id, buyer_account, miner_account, amount_micros, state,"
    " lease_expires_at_s, delivery_ref, created_at_s, updated_at_s,"
    " settled_cost_micros, cost_known"
)


@dataclass(frozen=True)
class EscrowRecord:
    escrow_id: str
    buyer_account: str
    miner_account: str | None
    amount_micros: int
    state: str
    lease_expires_at_s: float | None
    delivery_ref: str | None
    created_at_s: float
    updated_at_s: float
    settled_cost_micros: int | None
    cost_known: bool

    @classmethod
    def _from_row(cls, row: tuple) -> EscrowRecord:
        *fields, cost_known = row
        return cls(*fields, bool(cost_known))


def escrow_account(escrow_id: str) -> str:
    """Ledger account holding the funds of ``escrow_id``."""
    return f"escrow:{escrow_id}"


class _NoCommitConnection:
    """Connection view whose ``with`` block leaves the transaction open.

    :class:`IdempotencyStore` wraps its statements in ``with conn:``, which
    would commit the service's transaction half-way through an operation.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
        return self._conn.execute(sql, parameters)

    def __enter__(self) -> _NoCommitConnection:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(
            f"{name} must be a non-empty string without surrounding whitespace, got {value!r}"
        )
    return value


def _require_user_account(name: str, value: object) -> str:
    _require_text(name, value)
    if value.startswith(_RESERVED_PREFIXES):
        raise ValueError(f"{name} must not use a reserved account prefix, got {value!r}")
    return value


def _require_micros(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not minimum <= value <= MAX_MICROS:
        raise ValueError(f"{name} must be in [{minimum}, {MAX_MICROS}], got {value!r}")
    return value


class EscrowService:
    """Escrow lifecycle over a single SQLite database file."""

    def __init__(self, db_path: str | Path, *, clock: Any = None) -> None:
        self.db_path = Path(db_path)
        self.clock = clock if clock is not None else SystemClock()
        self._lock = threading.RLock()
        # isolation_level=None: transactions are opened and closed explicitly.
        self._conn = sqlite3.connect(
            self.db_path, isolation_level=None, check_same_thread=False, timeout=30.0
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_ESCROWS_SQL)
        IdempotencyStore(self._conn).init_schema()
        self._ledger = LedgerStore(self._conn)
        self._ledger.init_schema()
        self._idempotency = IdempotencyStore(_NoCommitConnection(self._conn))

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- mutating operations -------------------------------------------------

    def credit_account(self, account: str, amount_micros: int, idempotency_key: str) -> int:
        """Mint ``amount_micros`` into ``account`` and return its new balance."""
        _require_user_account("account", account)
        _require_micros("amount_micros", amount_micros, minimum=1)

        def action(now_s: float) -> dict:
            self._ledger.post_entries(
                f"credit:{idempotency_key}",
                [(MINT_ACCOUNT, -amount_micros), (account, amount_micros)],
                now_s,
                memo="credit",
            )
            return {"balance_micros": self._ledger.balance_micros(account)}

        response = self._run_idempotent(
            "credit_account",
            idempotency_key,
            {"account": account, "amount_micros": amount_micros},
            action,
        )
        return response["balance_micros"]

    def create_and_fund(
        self, escrow_id: str, buyer_account: str, amount_micros: int, idempotency_key: str
    ) -> EscrowRecord:
        """Create ``escrow_id`` and move ``amount_micros`` from the buyer into its hold."""
        _require_text("escrow_id", escrow_id)
        _require_user_account("buyer_account", buyer_account)
        _require_micros("amount_micros", amount_micros, minimum=1)

        def action(now_s: float) -> dict:
            if self._load(escrow_id) is not None:
                raise ValueError(f"escrow {escrow_id!r} already exists")
            record = EscrowRecord(
                escrow_id=escrow_id,
                buyer_account=buyer_account,
                miner_account=None,
                amount_micros=amount_micros,
                state=require_transition(EscrowState.CREATED, EscrowState.FUNDED),
                lease_expires_at_s=None,
                delivery_ref=None,
                created_at_s=now_s,
                updated_at_s=now_s,
                settled_cost_micros=None,
                cost_known=False,
            )
            self._conn.execute(
                f"INSERT INTO escrows ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                dataclasses.astuple(record),
            )
            self._ledger.post_entries(
                f"fund:{escrow_id}",
                [(buyer_account, -amount_micros), (escrow_account(escrow_id), amount_micros)],
                now_s,
                memo="fund",
            )
            return dataclasses.asdict(record)

        return self._run_escrow_op(
            "create_and_fund",
            idempotency_key,
            {"escrow_id": escrow_id, "buyer_account": buyer_account, "amount_micros": amount_micros},
            action,
        )

    def lease(
        self, escrow_id: str, miner_account: str, lease_ttl_s: float, idempotency_key: str
    ) -> EscrowRecord:
        """Lease a funded escrow to ``miner_account`` for ``lease_ttl_s`` seconds."""
        _require_text("escrow_id", escrow_id)
        _require_user_account("miner_account", miner_account)
        if isinstance(lease_ttl_s, bool) or not isinstance(lease_ttl_s, (int, float)):
            raise TypeError(f"lease_ttl_s must be a number, got {type(lease_ttl_s).__name__}")
        if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
            raise ValueError(f"lease_ttl_s must be a finite positive number, got {lease_ttl_s!r}")

        def action(now_s: float) -> dict:
            return self._transition(
                escrow_id,
                EscrowState.LEASED,
                now_s,
                miner_account=miner_account,
                lease_expires_at_s=now_s + lease_ttl_s,
            )

        return self._run_escrow_op(
            "lease",
            idempotency_key,
            {"escrow_id": escrow_id, "miner_account": miner_account, "lease_ttl_s": lease_ttl_s},
            action,
        )

    def deliver(
        self,
        escrow_id: str,
        delivery_ref: str,
        idempotency_key: str,
        *,
        cost_micros: int | None = None,
        cost_known: bool = False,
    ) -> EscrowRecord:
        """Record delivery for a leased escrow; an expired lease raises ValueError."""
        _require_text("escrow_id", escrow_id)
        _require_text("delivery_ref", delivery_ref)
        if cost_micros is not None:
            _require_micros("cost_micros", cost_micros, minimum=0)
        if not isinstance(cost_known, bool):
            raise TypeError(f"cost_known must be a bool, got {type(cost_known).__name__}")
        if cost_known and cost_micros is None:
            raise ValueError("cost_known=True requires cost_micros")

        def action(now_s: float) -> dict:
            record = self._require_escrow(escrow_id)
            require_transition(record.state, EscrowState.DELIVERED)
            if is_lease_expired(record.lease_expires_at_s, now_s):
                raise ValueError(
                    f"lease on escrow {escrow_id!r} expired at {record.lease_expires_at_s}"
                )
            if cost_micros is not None and cost_micros > record.amount_micros:
                raise ValueError(
                    f"cost_micros {cost_micros} exceeds escrow amount {record.amount_micros}"
                )
            return self._transition(
                escrow_id,
                EscrowState.DELIVERED,
                now_s,
                delivery_ref=delivery_ref,
                settled_cost_micros=cost_micros,
                cost_known=cost_known,
            )

        return self._run_escrow_op(
            "deliver",
            idempotency_key,
            {
                "escrow_id": escrow_id,
                "delivery_ref": delivery_ref,
                "cost_micros": cost_micros,
                "cost_known": cost_known,
            },
            action,
        )

    def settle_paid(self, escrow_id: str, idempotency_key: str) -> EscrowRecord:
        """Release the hold of a delivered escrow to its miner."""
        _require_text("escrow_id", escrow_id)
        return self._run_escrow_op(
            "settle_paid",
            idempotency_key,
            {"escrow_id": escrow_id},
            lambda now_s: self._close(escrow_id, EscrowState.SETTLED_PAID, now_s, memo="settle_paid"),
        )

    def settle_refund(self, escrow_id: str, idempotency_key: str, *, reason: str = "") -> EscrowRecord:
        """Return the hold of an unsettled escrow to its buyer."""
        _require_text("escrow_id", escrow_id)
        if not isinstance(reason, str):
            raise TypeError(f"reason must be a str, got {type(reason).__name__}")
        return self._run_escrow_op(
            "settle_refund",
            idempotency_key,
            {"escrow_id": escrow_id, "reason": reason},
            lambda now_s: self._close(
                escrow_id, EscrowState.SETTLED_REFUNDED, now_s, memo=f"settle_refund:{reason}"
            ),
        )

    def open_dispute(self, escrow_id: str, idempotency_key: str, *, reason: str = "") -> EscrowRecord:
        """Move a delivered escrow into dispute; funds stay in the hold."""
        _require_text("escrow_id", escrow_id)
        if not isinstance(reason, str):
            raise TypeError(f"reason must be a str, got {type(reason).__name__}")
        return self._run_escrow_op(
            "open_dispute",
            idempotency_key,
            {"escrow_id": escrow_id, "reason": reason},
            lambda now_s: self._transition(escrow_id, EscrowState.DISPUTED, now_s),
        )

    def resolve_dispute(self, escrow_id: str, decision: str, idempotency_key: str) -> EscrowRecord:
        """Resolve a dispute by paying the miner (``'paid'``) or refunding the buyer."""
        _require_text("escrow_id", escrow_id)
        if not isinstance(decision, str) or decision not in _RESOLUTIONS:
            raise ValueError(f"decision must be 'paid' or 'refunded', got {decision!r}")
        target = _RESOLUTIONS[decision]
        return self._run_escrow_op(
            "resolve_dispute",
            idempotency_key,
            {"escrow_id": escrow_id, "decision": decision},
            lambda now_s: self._close(escrow_id, target, now_s, memo=f"resolve_dispute:{decision}"),
        )

    # -- queries ---------------------------------------------------------------

    def get_escrow(self, escrow_id: str) -> EscrowRecord | None:
        with self._lock:
            return self._load(escrow_id)

    def list_escrows(self) -> list[EscrowRecord]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM escrows ORDER BY created_at_s, escrow_id"
            ).fetchall()
        return [EscrowRecord._from_row(row) for row in rows]

    def balance_micros(self, account: str) -> int:
        with self._lock:
            return self._ledger.balance_micros(account)

    def verify_invariants(self) -> tuple[bool, list[str]]:
        """Check ledger conservation, the hash chain and every escrow hold.

        Returns ``(True, [])`` when consistent, else ``(False, problems)``.
        """
        problems: list[str] = []
        with self._lock:
            balances = self._ledger.all_balances()
            chain_ok, chain_reason = self._ledger.verify_chain()
            escrows = self.list_escrows()

        total = sum(balances.values())
        if total != 0:
            problems.append(f"ledger balances sum to {total} micros, expected 0")
        if not chain_ok:
            problems.append(f"ledger hash chain broken: {chain_reason}")
        for account, balance in balances.items():
            if account != MINT_ACCOUNT and balance < 0:
                problems.append(f"account {account!r} has negative balance {balance}")
        for record in escrows:
            try:
                state = EscrowState(record.state)
            except ValueError:
                problems.append(f"escrow {record.escrow_id!r} has unknown state {record.state!r}")
                continue
            expected = record.amount_micros if state in _HOLDING_STATES else 0
            held = balances.get(escrow_account(record.escrow_id), 0)
            if held != expected:
                problems.append(
                    f"escrow {record.escrow_id!r} in state {state.value!r} holds {held} micros,"
                    f" expected {expected}"
                )
        return not problems, problems

    # -- internals -------------------------------------------------------------

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def _run_idempotent(
        self, op: str, idempotency_key: str, params: dict, action: Callable[[float], dict]
    ) -> dict:
        """Run ``action`` once per idempotency key, replaying its stored response."""
        _require_text("idempotency_key", idempotency_key)
        digest = payload_digest({"op": op, **params})
        with self._transaction():
            now_s = float(self.clock.now())
            cached = self._idempotency.check_or_reserve(idempotency_key, digest, now_s)
            if cached is not None:
                return json.loads(cached.response_json)
            response = action(now_s)
            self._idempotency.record_response(idempotency_key, digest, response, now_s)
            return response

    def _run_escrow_op(
        self, op: str, idempotency_key: str, params: dict, action: Callable[[float], dict]
    ) -> EscrowRecord:
        return EscrowRecord(**self._run_idempotent(op, idempotency_key, params, action))

    def _load(self, escrow_id: str) -> EscrowRecord | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM escrows WHERE escrow_id = ?", (escrow_id,)
        ).fetchone()
        return None if row is None else EscrowRecord._from_row(row)

    def _require_escrow(self, escrow_id: str) -> EscrowRecord:
        record = self._load(escrow_id)
        if record is None:
            raise ValueError(f"unknown escrow {escrow_id!r}")
        return record

    def _transition(
        self, escrow_id: str, target: EscrowState, now_s: float, **changes: Any
    ) -> dict:
        """Move ``escrow_id`` to ``target`` and persist ``changes``; return the new row."""
        record = self._require_escrow(escrow_id)
        state = require_transition(record.state, target)
        updated = dataclasses.replace(record, state=state, updated_at_s=now_s, **changes)
        self._conn.execute(
            "UPDATE escrows SET miner_account = ?, state = ?, lease_expires_at_s = ?,"
            " delivery_ref = ?, updated_at_s = ?, settled_cost_micros = ?, cost_known = ?"
            " WHERE escrow_id = ?",
            (
                updated.miner_account,
                updated.state,
                updated.lease_expires_at_s,
                updated.delivery_ref,
                updated.updated_at_s,
                updated.settled_cost_micros,
                int(updated.cost_known),
                escrow_id,
            ),
        )
        return dataclasses.asdict(updated)

    def _close(self, escrow_id: str, target: EscrowState, now_s: float, *, memo: str) -> dict:
        """Move to terminal ``target`` and empty the hold to the miner or buyer."""
        updated = self._transition(escrow_id, target, now_s)
        paid = target in (EscrowState.SETTLED_PAID, EscrowState.RESOLVED_PAID)
        recipient = updated["miner_account"] if paid else updated["buyer_account"]
        amount = updated["amount_micros"]
        self._ledger.post_entries(
            f"{target.value}:{escrow_id}",
            [(escrow_account(escrow_id), -amount), (recipient, amount)],
            now_s,
            memo=memo,
        )
        return updated
