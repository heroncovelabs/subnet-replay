"""SQLite-backed escrow service for the ledger simulator (stdlib only).

Funds move through a double-entry journal (``LedgerStore``): credits are minted
from ``system:mint``, funding moves money from the buyer to ``escrow:<id>``, and
settlement moves it on to the miner (paid) or back to the buyer (refunded), so
the sum of all balances is always zero.

Every mutating call runs under a thread lock inside one ``BEGIN IMMEDIATE``
transaction that covers the idempotency lookup, the state change, the journal
postings, and the recorded response. Replaying an idempotency key with the same
arguments returns the original result without touching state again.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .clock_and_retry import SystemClock, is_lease_expired
from .idempotency import IdempotencyStore, payload_digest
from .ledger_store import LedgerStore
from .money import MAX_ABS_MICROS
from .state_machine import TERMINAL_STATES, EscrowState, require_transition

__all__ = [
    "EscrowRecord",
    "EscrowService",
    "LeaseExpiredError",
    "MINT_ACCOUNT",
]

MINT_ACCOUNT = "system:mint"
_RESERVED_PREFIXES = ("system:", "escrow:")

_ESCROW_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}")
_ACCOUNT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}")
# Printable ASCII without whitespace, used for idempotency keys and delivery refs.
_TOKEN_RE = re.compile(r"[\x21-\x7e]{1,256}")

_FUNDED_STATES = frozenset(
    {
        EscrowState.FUNDED.value,
        EscrowState.LEASED.value,
        EscrowState.DELIVERED.value,
        EscrowState.DISPUTED.value,
    }
)

_COLUMNS = (
    "escrow_id, buyer_account, miner_account, amount_micros, state, lease_expires_at_s,"
    " delivery_ref, created_at_s, updated_at_s, settled_cost_micros, cost_known"
)

_SCHEMA = """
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
    cost_known INTEGER NOT NULL
)
"""


class LeaseExpiredError(ValueError):
    """Raised when delivering against a lease whose expiry has been reached."""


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


def _row_to_record(row: tuple) -> EscrowRecord:
    values = list(row)
    values[10] = bool(values[10])
    return EscrowRecord(*values)


def _escrow_account(escrow_id: str) -> str:
    return f"escrow:{escrow_id}"


def _check_str(name: str, value: Any, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def _check_account(name: str, value: Any) -> str:
    _check_str(name, value, _ACCOUNT_RE)
    if value.startswith(_RESERVED_PREFIXES):
        raise ValueError(f"{name} uses a reserved prefix: {value!r}")
    return value


def _check_amount(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if not minimum <= value <= MAX_ABS_MICROS:
        raise ValueError(f"{name} must be within [{minimum}, {MAX_ABS_MICROS}], got {value!r}")
    return value


def _check_reason(reason: Any) -> str:
    if not isinstance(reason, str):
        raise TypeError(f"reason must be a string, got {reason!r}")
    return reason


class _JoinedTransaction:
    """Connection view whose ``with`` block is a no-op.

    ``IdempotencyStore`` wraps its statements in ``with conn:``, which would
    commit our ``BEGIN IMMEDIATE`` transaction early; through this view its
    reads and writes join the service's transaction instead.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, *args: Any) -> sqlite3.Cursor:
        return self._conn.execute(*args)

    def __enter__(self) -> _JoinedTransaction:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


class EscrowService:
    def __init__(self, db_path: str | Path, *, clock: Any = None) -> None:
        if not isinstance(db_path, (str, Path)) or not str(db_path):
            raise ValueError(f"db_path must be a non-empty str or Path, got {db_path!r}")
        self._clock = clock if clock is not None else SystemClock()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(db_path), isolation_level=None, check_same_thread=False, timeout=30.0
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._ledger = LedgerStore(self._conn)
        self._idempotency = IdempotencyStore(_JoinedTransaction(self._conn))
        self._ledger.init_schema()
        self._idempotency.init_schema()
        self._conn.execute(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- internals -----------------------------------------------------------

    def _now(self) -> float:
        now = self._clock.now()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError(f"clock returned a non-finite time: {now!r}")
        return float(now)

    def _run(
        self,
        op: str,
        idempotency_key: str,
        params: dict[str, Any],
        apply: Callable[[float], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run ``apply`` once per idempotency key, atomically, and return its response."""
        _check_str("idempotency_key", idempotency_key, _TOKEN_RE)
        digest = payload_digest({"op": op, **params})
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                now = self._now()
                cached = self._idempotency.check_or_reserve(idempotency_key, digest, now)
                if cached is not None:
                    response = json.loads(cached.response_json)
                else:
                    response = apply(now)
                    self._idempotency.record_response(idempotency_key, digest, response, now)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return response

    def _fetch(self, escrow_id: str) -> EscrowRecord | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM escrows WHERE escrow_id = ?", (escrow_id,)
        ).fetchone()
        return _row_to_record(row) if row is not None else None

    def _require(self, escrow_id: str) -> EscrowRecord:
        record = self._fetch(escrow_id)
        if record is None:
            raise KeyError(f"unknown escrow {escrow_id!r}")
        return record

    def _update(self, record: EscrowRecord, now: float, **changes: Any) -> dict[str, Any]:
        fields = {**changes, "updated_at_s": now}
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self._conn.execute(
            f"UPDATE escrows SET {assignments} WHERE escrow_id = ?",
            (*fields.values(), record.escrow_id),
        )
        return asdict(self._require(record.escrow_id))

    def _release(
        self, record: EscrowRecord, target: str, to_account: str, now: float, memo: str
    ) -> dict[str, Any]:
        """Move the escrowed amount to ``to_account`` and enter terminal state ``target``."""
        require_transition(record.state, target)
        self._ledger.post_entries(
            f"release:{record.escrow_id}",
            [(_escrow_account(record.escrow_id), -record.amount_micros),
             (to_account, record.amount_micros)],
            now,
            memo=memo,
        )
        return self._update(record, now, state=target)

    # -- public API ----------------------------------------------------------

    def credit_account(self, account: str, amount_micros: int, idempotency_key: str) -> int:
        """Mint ``amount_micros`` into ``account`` and return its new balance."""
        _check_account("account", account)
        _check_amount("amount_micros", amount_micros, minimum=1)

        def apply(now: float) -> dict[str, Any]:
            self._ledger.post_entries(
                f"credit:{uuid.uuid4().hex}",
                [(MINT_ACCOUNT, -amount_micros), (account, amount_micros)],
                now,
                memo="credit",
            )
            return {"balance_micros": self._ledger.balance_micros(account)}

        params = {"account": account, "amount_micros": amount_micros}
        return self._run("credit_account", idempotency_key, params, apply)["balance_micros"]

    def create_and_fund(
        self, escrow_id: str, buyer_account: str, amount_micros: int, idempotency_key: str
    ) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)
        _check_account("buyer_account", buyer_account)
        _check_amount("amount_micros", amount_micros, minimum=1)

        def apply(now: float) -> dict[str, Any]:
            if self._fetch(escrow_id) is not None:
                raise ValueError(f"escrow {escrow_id!r} already exists")
            state = require_transition(EscrowState.CREATED, EscrowState.FUNDED)
            self._ledger.post_entries(
                f"fund:{escrow_id}",
                [(buyer_account, -amount_micros), (_escrow_account(escrow_id), amount_micros)],
                now,
                memo="fund",
            )
            self._conn.execute(
                f"INSERT INTO escrows ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (escrow_id, buyer_account, None, amount_micros, state, None, None,
                 now, now, None, 0),
            )
            return asdict(self._require(escrow_id))

        params = {
            "escrow_id": escrow_id,
            "buyer_account": buyer_account,
            "amount_micros": amount_micros,
        }
        return EscrowRecord(**self._run("create_and_fund", idempotency_key, params, apply))

    def lease(
        self, escrow_id: str, miner_account: str, lease_ttl_s: float, idempotency_key: str
    ) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)
        _check_account("miner_account", miner_account)
        if isinstance(lease_ttl_s, bool) or not isinstance(lease_ttl_s, (int, float)):
            raise TypeError(f"lease_ttl_s must be a number, got {lease_ttl_s!r}")
        if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
            raise ValueError(f"lease_ttl_s must be a positive finite number, got {lease_ttl_s!r}")

        def apply(now: float) -> dict[str, Any]:
            record = self._require(escrow_id)
            if miner_account == record.buyer_account:
                raise ValueError("miner_account must differ from buyer_account")
            state = require_transition(record.state, EscrowState.LEASED)
            return self._update(
                record,
                now,
                state=state,
                miner_account=miner_account,
                lease_expires_at_s=now + float(lease_ttl_s),
            )

        params = {
            "escrow_id": escrow_id,
            "miner_account": miner_account,
            "lease_ttl_s": float(lease_ttl_s),
        }
        return EscrowRecord(**self._run("lease", idempotency_key, params, apply))

    def deliver(
        self,
        escrow_id: str,
        delivery_ref: str,
        idempotency_key: str,
        *,
        cost_micros: int | None = None,
        cost_known: bool = False,
    ) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)
        _check_str("delivery_ref", delivery_ref, _TOKEN_RE)
        if not isinstance(cost_known, bool):
            raise TypeError(f"cost_known must be a bool, got {cost_known!r}")
        if cost_micros is not None:
            _check_amount("cost_micros", cost_micros, minimum=0)
        elif cost_known:
            raise ValueError("cost_known=True requires cost_micros")

        def apply(now: float) -> dict[str, Any]:
            record = self._require(escrow_id)
            state = require_transition(record.state, EscrowState.DELIVERED)
            if is_lease_expired(record.lease_expires_at_s, now):
                raise LeaseExpiredError(
                    f"lease on escrow {escrow_id!r} expired at {record.lease_expires_at_s!r}"
                )
            if cost_micros is not None and cost_micros > record.amount_micros:
                raise ValueError(
                    f"cost_micros {cost_micros} exceeds escrowed {record.amount_micros}"
                )
            return self._update(
                record,
                now,
                state=state,
                delivery_ref=delivery_ref,
                settled_cost_micros=cost_micros,
                cost_known=int(cost_known),
            )

        params = {
            "escrow_id": escrow_id,
            "delivery_ref": delivery_ref,
            "cost_micros": cost_micros,
            "cost_known": cost_known,
        }
        return EscrowRecord(**self._run("deliver", idempotency_key, params, apply))

    def settle_paid(self, escrow_id: str, idempotency_key: str) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)

        def apply(now: float) -> dict[str, Any]:
            record = self._require(escrow_id)
            return self._release(
                record, EscrowState.SETTLED_PAID.value, record.miner_account, now, "settle_paid"
            )

        params = {"escrow_id": escrow_id}
        return EscrowRecord(**self._run("settle_paid", idempotency_key, params, apply))

    def settle_refund(
        self, escrow_id: str, idempotency_key: str, *, reason: str = ""
    ) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)
        _check_reason(reason)

        def apply(now: float) -> dict[str, Any]:
            record = self._require(escrow_id)
            return self._release(
                record,
                EscrowState.SETTLED_REFUNDED.value,
                record.buyer_account,
                now,
                f"settle_refund: {reason}" if reason else "settle_refund",
            )

        params = {"escrow_id": escrow_id, "reason": reason}
        return EscrowRecord(**self._run("settle_refund", idempotency_key, params, apply))

    def open_dispute(
        self, escrow_id: str, idempotency_key: str, *, reason: str = ""
    ) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)
        _check_reason(reason)

        def apply(now: float) -> dict[str, Any]:
            record = self._require(escrow_id)
            state = require_transition(record.state, EscrowState.DISPUTED)
            return self._update(record, now, state=state)

        params = {"escrow_id": escrow_id, "reason": reason}
        return EscrowRecord(**self._run("open_dispute", idempotency_key, params, apply))

    def resolve_dispute(self, escrow_id: str, decision: str, idempotency_key: str) -> EscrowRecord:
        _check_str("escrow_id", escrow_id, _ESCROW_ID_RE)
        if type(decision) is not str or decision not in ("paid", "refunded"):
            raise ValueError(f"decision must be 'paid' or 'refunded', got {decision!r}")

        def apply(now: float) -> dict[str, Any]:
            record = self._require(escrow_id)
            if decision == "paid":
                target, to_account = EscrowState.RESOLVED_PAID.value, record.miner_account
            else:
                target, to_account = EscrowState.RESOLVED_REFUNDED.value, record.buyer_account
            return self._release(record, target, to_account, now, f"resolve_dispute: {decision}")

        params = {"escrow_id": escrow_id, "decision": decision}
        return EscrowRecord(**self._run("resolve_dispute", idempotency_key, params, apply))

    def get_escrow(self, escrow_id: str) -> EscrowRecord | None:
        with self._lock:
            return self._fetch(escrow_id)

    def list_escrows(self) -> list[EscrowRecord]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM escrows ORDER BY created_at_s, escrow_id"
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def balance_micros(self, account: str) -> int:
        with self._lock:
            return self._ledger.balance_micros(account)

    def verify_invariants(self) -> tuple[bool, list[str]]:
        """Check conservation, the journal hash chain, and escrow account balances."""
        problems: list[str] = []
        with self._lock:
            balances = self._ledger.all_balances()
            chain_ok, chain_error = self._ledger.verify_chain()
            rows = self._conn.execute(f"SELECT {_COLUMNS} FROM escrows").fetchall()
        escrows = [_row_to_record(row) for row in rows]

        total = sum(balances.values())
        if total != 0:
            problems.append(f"balances sum to {total}, expected 0")
        if not chain_ok:
            problems.append(f"journal chain broken: {chain_error}")
        for account, balance in balances.items():
            if account != MINT_ACCOUNT and balance < 0:
                problems.append(f"account {account!r} is negative: {balance}")

        known_accounts = set()
        for record in escrows:
            account = _escrow_account(record.escrow_id)
            known_accounts.add(account)
            expected = record.amount_micros if record.state in _FUNDED_STATES else 0
            if record.state not in _FUNDED_STATES and record.state not in TERMINAL_STATES:
                problems.append(f"escrow {record.escrow_id!r} has unexpected state {record.state!r}")
            if balances.get(account, 0) != expected:
                problems.append(
                    f"{account} holds {balances.get(account, 0)}, expected {expected}"
                    f" for state {record.state!r}"
                )
        for account, balance in balances.items():
            if account.startswith("escrow:") and account not in known_accounts and balance:
                problems.append(f"{account} holds {balance} but has no escrow record")
        return not problems, problems
