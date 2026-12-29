"""Transactional escrow lifecycle service backed by SQLite WAL and double-entry ledger."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from .clock_and_retry import ManualClock, SystemClock, is_lease_expired
from .idempotency import IdempotencyStore, payload_digest
from .ledger_store import LedgerStore
from .money import MAX_MICROS
from .state_machine import (
    EscrowState,
    TERMINAL_STATES,
    VALID_TRANSITIONS,
    require_transition,
)

MINT_ACCOUNT: str = "system:mint"


def escrow_hold_account(escrow_id: str) -> str:
    """Return the canonical ledger hold account for an escrow."""
    return f"escrow:{escrow_id}"


class EscrowNotFoundError(KeyError):
    """Raised when an escrow_id does not exist in storage."""


class EscrowAlreadyExistsError(ValueError):
    """Raised when attempting to create an escrow with a duplicate escrow_id."""


class LeaseExpiredError(ValueError):
    """Raised when delivery is attempted after the escrow lease has expired."""


@dataclass(frozen=True)
class EscrowRecord:
    """Immutable snapshot of a single escrow row."""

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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the escrow record into a JSON-compatible dictionary."""
        return {
            "escrow_id": self.escrow_id,
            "buyer_account": self.buyer_account,
            "miner_account": self.miner_account,
            "amount_micros": self.amount_micros,
            "state": self.state,
            "lease_expires_at_s": self.lease_expires_at_s,
            "delivery_ref": self.delivery_ref,
            "created_at_s": self.created_at_s,
            "updated_at_s": self.updated_at_s,
            "settled_cost_micros": self.settled_cost_micros,
            "cost_known": self.cost_known,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EscrowRecord:
        """Reconstruct an EscrowRecord from its dictionary representation."""
        return cls(
            escrow_id=str(data["escrow_id"]),
            buyer_account=str(data["buyer_account"]),
            miner_account=(
                None if data["miner_account"] is None else str(data["miner_account"])
            ),
            amount_micros=int(data["amount_micros"]),
            state=str(data["state"]),
            lease_expires_at_s=(
                None
                if data["lease_expires_at_s"] is None
                else float(data["lease_expires_at_s"])
            ),
            delivery_ref=(
                None if data["delivery_ref"] is None else str(data["delivery_ref"])
            ),
            created_at_s=float(data["created_at_s"]),
            updated_at_s=float(data["updated_at_s"]),
            settled_cost_micros=(
                None
                if data["settled_cost_micros"] is None
                else int(data["settled_cost_micros"])
            ),
            cost_known=bool(data["cost_known"]),
        )


def _validate_positive_micros(amount_micros: int, label: str = "amount_micros") -> int:
    if isinstance(amount_micros, bool) or not isinstance(amount_micros, int):
        raise TypeError(f"{label} must be an int")
    if amount_micros <= 0:
        raise ValueError(f"{label} must be > 0, got {amount_micros}")
    if amount_micros > MAX_MICROS:
        raise OverflowError(f"{label} {amount_micros} exceeds {MAX_MICROS}")
    return amount_micros


def _resolve_cost_fields(
    settled_cost_micros: int | None,
    cost_known: bool | None,
) -> tuple[int | None, bool]:
    if settled_cost_micros is not None:
        if isinstance(settled_cost_micros, bool) or not isinstance(
            settled_cost_micros, int
        ):
            raise TypeError("settled_cost_micros must be an int")
        if settled_cost_micros < 0:
            raise ValueError("settled_cost_micros must be >= 0")
        if settled_cost_micros > MAX_MICROS:
            raise OverflowError(
                f"settled_cost_micros {settled_cost_micros} exceeds {MAX_MICROS}"
            )
        if cost_known is False:
            raise ValueError(
                "cannot supply settled_cost_micros when cost_known is False"
            )
        return settled_cost_micros, True

    if cost_known is True:
        raise ValueError("settled_cost_micros is required when cost_known is True")
    return None, False


class EscrowService:
    """Thread-safe, transactional escrow and ledger engine backed by SQLite WAL."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: ManualClock | SystemClock | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.clock: ManualClock | SystemClock = (
            clock if clock is not None else SystemClock()
        )
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._ledger = LedgerStore(self._conn)
        self._idempotency = IdempotencyStore(self._conn)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._ledger.init_schema()
            self._idempotency.init_schema()
            self._conn.execute(
                """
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
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_escrows_state ON escrows(state)"
            )

    @property
    def connection(self) -> sqlite3.Connection:
        """Expose the underlying SQLite connection for co-located stores."""
        return self._conn

    @property
    def ledger(self) -> LedgerStore:
        """Expose the underlying LedgerStore."""
        return self._ledger

    @property
    def idempotency(self) -> IdempotencyStore:
        """Expose the underlying IdempotencyStore."""
        return self._idempotency

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> EscrowService:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _row_to_record(self, row: tuple[Any, ...]) -> EscrowRecord:
        return EscrowRecord(
            escrow_id=str(row[0]),
            buyer_account=str(row[1]),
            miner_account=None if row[2] is None else str(row[2]),
            amount_micros=int(row[3]),
            state=str(row[4]),
            lease_expires_at_s=None if row[5] is None else float(row[5]),
            delivery_ref=None if row[6] is None else str(row[6]),
            created_at_s=float(row[7]),
            updated_at_s=float(row[8]),
            settled_cost_micros=None if row[9] is None else int(row[9]),
            cost_known=bool(row[10]),
        )

    def _fetch_escrow_unlocked(self, escrow_id: str) -> EscrowRecord:
        row = self._conn.execute(
            """
            SELECT escrow_id, buyer_account, miner_account, amount_micros, state,
                   lease_expires_at_s, delivery_ref, created_at_s, updated_at_s,
                   settled_cost_micros, cost_known
            FROM escrows
            WHERE escrow_id = ?
            """,
            (escrow_id,),
        ).fetchone()
        if row is None:
            raise EscrowNotFoundError(f"escrow {escrow_id!r} not found")
        return self._row_to_record(row)

    def credit_account(
        self,
        account: str,
        amount_micros: int,
        *,
        memo: str = "credit",
        idempotency_key: str | None = None,
    ) -> int:
        """Mint funds from system:mint into an account and return the new balance."""
        if not isinstance(account, str) or not account.strip():
            raise ValueError("account must be a non-empty string")
        if account == MINT_ACCOUNT:
            raise ValueError("cannot directly credit system:mint")
        _validate_positive_micros(amount_micros)

        req_digest = (
            payload_digest(
                {
                    "op": "credit_account",
                    "account": account,
                    "amount_micros": amount_micros,
                    "memo": memo,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return int(json.loads(cached.response_json)["balance_micros"])

            tx_id = f"credit:{account}:{now_s}:{self._next_tx_nonce()}"
            self._ledger.post_entries(
                tx_id=tx_id,
                postings=[(MINT_ACCOUNT, -amount_micros), (account, amount_micros)],
                now_s=now_s,
                memo=memo,
            )
            new_balance = self._ledger.balance_micros(account)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key,
                    req_digest,
                    {"account": account, "balance_micros": new_balance},
                    now_s,
                )
            return new_balance

    def _next_tx_nonce(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq_id), 0) + 1 FROM ledger_entries"
        ).fetchone()
        return int(row[0]) if row is not None else 1

    def create_and_fund(
        self,
        escrow_id: str,
        buyer_account: str,
        amount_micros: int,
        *,
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Create an escrow and atomically move funds from buyer into the hold account."""
        if not isinstance(escrow_id, str) or not escrow_id.strip():
            raise ValueError("escrow_id must be a non-empty string")
        if not isinstance(buyer_account, str) or not buyer_account.strip():
            raise ValueError("buyer_account must be a non-empty string")
        if buyer_account == MINT_ACCOUNT or buyer_account.startswith("escrow:"):
            raise ValueError(f"invalid buyer_account: {buyer_account!r}")
        _validate_positive_micros(amount_micros)

        req_digest = (
            payload_digest(
                {
                    "op": "create_and_fund",
                    "escrow_id": escrow_id,
                    "buyer_account": buyer_account,
                    "amount_micros": amount_micros,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            exists = self._conn.execute(
                "SELECT 1 FROM escrows WHERE escrow_id = ?",
                (escrow_id,),
            ).fetchone()
            if exists is not None:
                raise EscrowAlreadyExistsError(
                    f"escrow {escrow_id!r} already exists"
                )

            target_state = require_transition(EscrowState.CREATED, EscrowState.FUNDED)
            hold = escrow_hold_account(escrow_id)
            self._ledger.post_entries(
                tx_id=f"fund:{escrow_id}",
                postings=[(buyer_account, -amount_micros), (hold, amount_micros)],
                now_s=now_s,
                memo=f"fund escrow {escrow_id}",
            )
            self._conn.execute(
                """
                INSERT INTO escrows (
                    escrow_id, buyer_account, miner_account, amount_micros, state,
                    lease_expires_at_s, delivery_ref, created_at_s, updated_at_s,
                    settled_cost_micros, cost_known
                )
                VALUES (?, ?, NULL, ?, ?, NULL, NULL, ?, ?, NULL, 0)
                """,
                (escrow_id, buyer_account, amount_micros, target_state, now_s, now_s),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def lease(
        self,
        escrow_id: str,
        miner_account: str,
        lease_ttl_s: float = 300.0,
        *,
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Assign a funded escrow to a miner with an explicit lease deadline."""
        if not isinstance(miner_account, str) or not miner_account.strip():
            raise ValueError("miner_account must be a non-empty string")
        if miner_account == MINT_ACCOUNT or miner_account.startswith("escrow:"):
            raise ValueError(f"invalid miner_account: {miner_account!r}")
        if (
            isinstance(lease_ttl_s, bool)
            or not isinstance(lease_ttl_s, (int, float))
            or lease_ttl_s <= 0
        ):
            raise ValueError("lease_ttl_s must be > 0")

        req_digest = (
            payload_digest(
                {
                    "op": "lease",
                    "escrow_id": escrow_id,
                    "miner_account": miner_account,
                    "lease_ttl_s": float(lease_ttl_s),
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            escrow = self._fetch_escrow_unlocked(escrow_id)
            target_state = require_transition(escrow.state, EscrowState.LEASED)
            expires_at_s = now_s + float(lease_ttl_s)
            self._conn.execute(
                """
                UPDATE escrows
                SET miner_account = ?, state = ?, lease_expires_at_s = ?, updated_at_s = ?
                WHERE escrow_id = ?
                """,
                (miner_account, target_state, expires_at_s, now_s, escrow_id),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def deliver(
        self,
        escrow_id: str,
        delivery_ref: str,
        *,
        miner_account: str | None = None,
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Record delivery for a leased escrow, rejecting expired leases."""
        if not isinstance(delivery_ref, str) or not delivery_ref.strip():
            raise ValueError("delivery_ref must be a non-empty string")

        req_digest = (
            payload_digest(
                {
                    "op": "deliver",
                    "escrow_id": escrow_id,
                    "delivery_ref": delivery_ref,
                    "miner_account": miner_account,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            escrow = self._fetch_escrow_unlocked(escrow_id)
            target_state = require_transition(escrow.state, EscrowState.DELIVERED)
            if miner_account is not None and escrow.miner_account != miner_account:
                raise ValueError(
                    f"miner_account {miner_account!r} does not match lease holder {escrow.miner_account!r}"
                )
            if is_lease_expired(escrow.lease_expires_at_s, now_s):
                raise LeaseExpiredError(
                    f"lease for escrow {escrow_id!r} expired at {escrow.lease_expires_at_s} (now={now_s})"
                )

            self._conn.execute(
                """
                UPDATE escrows
                SET state = ?, delivery_ref = ?, updated_at_s = ?
                WHERE escrow_id = ?
                """,
                (target_state, delivery_ref, now_s, escrow_id),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def settle_paid(
        self,
        escrow_id: str,
        *,
        settled_cost_micros: int | None = None,
        cost_known: bool | None = None,
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Release escrow hold funds to the miner and mark settled_paid."""
        resolved_cost, resolved_cost_known = _resolve_cost_fields(
            settled_cost_micros, cost_known
        )
        req_digest = (
            payload_digest(
                {
                    "op": "settle_paid",
                    "escrow_id": escrow_id,
                    "settled_cost_micros": resolved_cost,
                    "cost_known": resolved_cost_known,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            escrow = self._fetch_escrow_unlocked(escrow_id)
            target_state = require_transition(escrow.state, EscrowState.SETTLED_PAID)
            if not escrow.miner_account:
                raise ValueError(f"escrow {escrow_id!r} has no assigned miner_account")

            hold = escrow_hold_account(escrow_id)
            self._ledger.post_entries(
                tx_id=f"settle_paid:{escrow_id}",
                postings=[
                    (hold, -escrow.amount_micros),
                    (escrow.miner_account, escrow.amount_micros),
                ],
                now_s=now_s,
                memo=f"settle paid escrow {escrow_id}",
            )
            self._conn.execute(
                """
                UPDATE escrows
                SET state = ?, settled_cost_micros = ?, cost_known = ?, updated_at_s = ?
                WHERE escrow_id = ?
                """,
                (
                    target_state,
                    resolved_cost,
                    1 if resolved_cost_known else 0,
                    now_s,
                    escrow_id,
                ),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def settle_refund(
        self,
        escrow_id: str,
        *,
        reason: str = "refund",
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Return escrow hold funds to the buyer and mark settled_refunded."""
        req_digest = (
            payload_digest(
                {
                    "op": "settle_refund",
                    "escrow_id": escrow_id,
                    "reason": reason,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            escrow = self._fetch_escrow_unlocked(escrow_id)
            target_state = require_transition(
                escrow.state, EscrowState.SETTLED_REFUNDED
            )
            hold = escrow_hold_account(escrow_id)
            self._ledger.post_entries(
                tx_id=f"settle_refund:{escrow_id}",
                postings=[
                    (hold, -escrow.amount_micros),
                    (escrow.buyer_account, escrow.amount_micros),
                ],
                now_s=now_s,
                memo=f"refund escrow {escrow_id}: {reason}",
            )
            self._conn.execute(
                """
                UPDATE escrows
                SET state = ?, updated_at_s = ?
                WHERE escrow_id = ?
                """,
                (target_state, now_s, escrow_id),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def open_dispute(
        self,
        escrow_id: str,
        *,
        reason: str = "dispute",
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Transition a delivered escrow into disputed status while holding funds."""
        req_digest = (
            payload_digest(
                {
                    "op": "open_dispute",
                    "escrow_id": escrow_id,
                    "reason": reason,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            escrow = self._fetch_escrow_unlocked(escrow_id)
            target_state = require_transition(escrow.state, EscrowState.DISPUTED)
            self._conn.execute(
                """
                UPDATE escrows
                SET state = ?, updated_at_s = ?
                WHERE escrow_id = ?
                """,
                (target_state, now_s, escrow_id),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def resolve_dispute(
        self,
        escrow_id: str,
        *,
        pay_miner: bool,
        settled_cost_micros: int | None = None,
        cost_known: bool | None = None,
        idempotency_key: str | None = None,
    ) -> EscrowRecord:
        """Resolve a disputed escrow by paying the miner or refunding the buyer."""
        if not isinstance(pay_miner, bool):
            raise TypeError("pay_miner must be a bool")

        if pay_miner:
            resolved_cost, resolved_cost_known = _resolve_cost_fields(
                settled_cost_micros, cost_known
            )
        else:
            resolved_cost, resolved_cost_known = None, False

        req_digest = (
            payload_digest(
                {
                    "op": "resolve_dispute",
                    "escrow_id": escrow_id,
                    "pay_miner": pay_miner,
                    "settled_cost_micros": resolved_cost,
                    "cost_known": resolved_cost_known,
                }
            )
            if idempotency_key is not None
            else None
        )

        with self._tx():
            now_s = float(self.clock.now())
            if idempotency_key is not None and req_digest is not None:
                cached = self._idempotency.check_or_reserve(
                    idempotency_key, req_digest, now_s
                )
                if cached is not None:
                    return EscrowRecord.from_dict(json.loads(cached.response_json))

            escrow = self._fetch_escrow_unlocked(escrow_id)
            desired = (
                EscrowState.RESOLVED_PAID
                if pay_miner
                else EscrowState.RESOLVED_REFUNDED
            )
            target_state = require_transition(escrow.state, desired)
            hold = escrow_hold_account(escrow_id)

            if pay_miner:
                if not escrow.miner_account:
                    raise ValueError(
                        f"escrow {escrow_id!r} has no assigned miner_account"
                    )
                recipient = escrow.miner_account
                memo = f"resolve dispute paid escrow {escrow_id}"
            else:
                recipient = escrow.buyer_account
                memo = f"resolve dispute refunded escrow {escrow_id}"

            self._ledger.post_entries(
                tx_id=f"resolve_dispute:{escrow_id}",
                postings=[
                    (hold, -escrow.amount_micros),
                    (recipient, escrow.amount_micros),
                ],
                now_s=now_s,
                memo=memo,
            )
            self._conn.execute(
                """
                UPDATE escrows
                SET state = ?, settled_cost_micros = ?, cost_known = ?, updated_at_s = ?
                WHERE escrow_id = ?
                """,
                (
                    target_state,
                    resolved_cost,
                    1 if resolved_cost_known else 0,
                    now_s,
                    escrow_id,
                ),
            )
            record = self._fetch_escrow_unlocked(escrow_id)
            if idempotency_key is not None and req_digest is not None:
                self._idempotency.record_response(
                    idempotency_key, req_digest, record.to_dict(), now_s
                )
            return record

    def get_escrow(self, escrow_id: str) -> EscrowRecord:
        """Fetch a single escrow by ID or raise EscrowNotFoundError."""
        with self._lock:
            return self._fetch_escrow_unlocked(escrow_id)

    def list_escrows(self, *, state: str | None = None) -> list[EscrowRecord]:
        """List all escrows ordered by creation time and ID, optionally filtered by state."""
        with self._lock:
            if state is not None:
                rows = self._conn.execute(
                    """
                    SELECT escrow_id, buyer_account, miner_account, amount_micros, state,
                           lease_expires_at_s, delivery_ref, created_at_s, updated_at_s,
                           settled_cost_micros, cost_known
                    FROM escrows
                    WHERE state = ?
                    ORDER BY created_at_s ASC, escrow_id ASC
                    """,
                    (str(state),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT escrow_id, buyer_account, miner_account, amount_micros, state,
                           lease_expires_at_s, delivery_ref, created_at_s, updated_at_s,
                           settled_cost_micros, cost_known
                    FROM escrows
                    ORDER BY created_at_s ASC, escrow_id ASC
                    """
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def balance_micros(self, account: str) -> int:
        """Return the current ledger balance in microdollars for an account."""
        with self._lock:
            return self._ledger.balance_micros(account)

    def all_balances(self) -> dict[str, int]:
        """Return all account balances from the double-entry journal."""
        with self._lock:
            return self._ledger.all_balances()

    def verify_invariants(self) -> tuple[bool, list[str]]:
        """Audit hash chain, conservation of funds, non-negative balances, and escrow holds."""
        with self._lock:
            violations: list[str] = []

            chain_ok, chain_err = self._ledger.verify_chain()
            if not chain_ok:
                violations.append(f"ledger_chain: {chain_err}")

            balances = self._ledger.all_balances()
            total_balance = sum(balances.values())
            if total_balance != 0:
                violations.append(
                    f"double_entry_conservation: sum of all balances is {total_balance}, expected 0"
                )

            for account, bal in balances.items():
                if account != MINT_ACCOUNT and bal < 0:
                    violations.append(
                        f"negative_balance: account {account!r} has balance {bal}"
                    )

            escrows = self.list_escrows()
            known_hold_accounts: set[str] = set()
            for escrow in escrows:
                if escrow.state not in VALID_TRANSITIONS:
                    violations.append(
                        f"invalid_state: escrow {escrow.escrow_id!r} has unknown state {escrow.state!r}"
                    )
                if escrow.cost_known and escrow.settled_cost_micros is None:
                    violations.append(
                        f"cost_honesty: escrow {escrow.escrow_id!r} has cost_known=True but settled_cost_micros=None"
                    )

                hold = escrow_hold_account(escrow.escrow_id)
                known_hold_accounts.add(hold)
                hold_bal = balances.get(hold, 0)
                if escrow.state in TERMINAL_STATES:
                    if hold_bal != 0:
                        violations.append(
                            f"terminal_hold_nonzero: escrow {escrow.escrow_id!r} ({escrow.state}) has hold balance {hold_bal}"
                        )
                elif escrow.state != EscrowState.CREATED.value:
                    if hold_bal != escrow.amount_micros:
                        violations.append(
                            f"active_hold_mismatch: escrow {escrow.escrow_id!r} ({escrow.state}) hold={hold_bal}, expected {escrow.amount_micros}"
                        )

            for account, bal in balances.items():
                if (
                    account.startswith("escrow:")
                    and account not in known_hold_accounts
                    and bal != 0
                ):
                    violations.append(
                        f"orphan_hold_account: {account!r} has non-zero balance {bal}"
                    )

            return (len(violations) == 0, violations)
