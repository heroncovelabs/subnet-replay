"""Crash-recovery reconciler for the ledger simulator database (pure stdlib).

:func:`reconcile_database` opens an existing SQLite database and:

1. refunds every ``leased`` escrow whose lease has expired, moving the whole
   ``escrow:<escrow_id>`` hold back to ``buyer_account`` and marking the escrow
   ``settled_refunded``;
2. enqueues a ``pending`` ``escrow.<state>`` event in ``webhook_outbox`` (when
   that table exists) for every terminal escrow that has none;
3. audits the ledger: balances must sum to zero, the journal hash chain must
   verify, and terminal escrows must hold no funds.

Every fix runs in its own ``BEGIN IMMEDIATE`` transaction guarded by the
current row state, so re-running the reconciler never repeats a refund or
duplicates an event.

Expected tables::

    escrows(escrow_id TEXT PRIMARY KEY, state TEXT NOT NULL,
            buyer_account TEXT NOT NULL, lease_expires_at_s REAL, ...)
    ledger_entries(...)  -- see :mod:`subnet_replay.ledger_sim.ledger_store`
    webhook_outbox(escrow_id TEXT NOT NULL, event_type TEXT NOT NULL, ...,
                   UNIQUE(escrow_id, event_type))  -- optional

``webhook_outbox`` columns ``event_id``, ``status``, ``payload_json``,
``next_attempt_at_s`` and ``created_at_s`` are filled in when present; the
``event_id`` matches the one :class:`WebhookQueue` would assign.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .clock_and_retry import is_lease_expired
from .ledger_store import LedgerStore
from .state_machine import TERMINAL_STATES, EscrowState, require_transition
from .webhook_queue import webhook_event_id

__all__ = ["ReconcileReport", "reconcile_database"]

_TERMINAL_VALUES = tuple(sorted(state.value for state in TERMINAL_STATES))


@dataclass(frozen=True)
class ReconcileReport:
    expired_leases_refunded: tuple[str, ...]
    webhooks_enqueued: tuple[str, ...]
    invariants_ok: bool
    violations: tuple[str, ...]


def _escrow_account(escrow_id: str) -> str:
    return f"escrow:{escrow_id}"


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _refund_expired_leases(
    conn: sqlite3.Connection, ledger: LedgerStore, now_s: float
) -> list[str]:
    candidates = conn.execute(
        "SELECT escrow_id, lease_expires_at_s FROM escrows"
        " WHERE state = ? ORDER BY escrow_id",
        (EscrowState.LEASED.value,),
    ).fetchall()
    refunded = []
    for escrow_id, expires_at_s in candidates:
        if not is_lease_expired(expires_at_s, now_s):
            continue
        target = require_transition(EscrowState.LEASED, EscrowState.SETTLED_REFUNDED)
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-read under the write lock so a concurrent settle wins cleanly.
            row = conn.execute(
                "SELECT buyer_account FROM escrows WHERE escrow_id = ? AND state = ?",
                (escrow_id, EscrowState.LEASED.value),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                continue
            hold = _escrow_account(escrow_id)
            held = ledger.balance_micros(hold)
            if held > 0:
                ledger.post_entries(
                    f"reconcile-refund:{escrow_id}",
                    [(hold, -held), (row[0], held)],
                    now_s,
                    memo=f"refund expired lease for escrow {escrow_id}",
                )
            conn.execute(
                "UPDATE escrows SET state = ? WHERE escrow_id = ? AND state = ?",
                (target, escrow_id, EscrowState.LEASED.value),
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        refunded.append(str(escrow_id))
    return refunded


def _enqueue_missing_webhooks(conn: sqlite3.Connection, now_s: float) -> list[str]:
    columns = _table_columns(conn, "webhook_outbox")
    if not columns:
        return []
    placeholders = ", ".join("?" for _ in _TERMINAL_VALUES)
    missing = conn.execute(
        "SELECT e.escrow_id, e.state FROM escrows e"
        f" WHERE e.state IN ({placeholders}) AND NOT EXISTS ("
        "  SELECT 1 FROM webhook_outbox w"
        "  WHERE w.escrow_id = e.escrow_id AND w.event_type = 'escrow.' || e.state)"
        " ORDER BY e.escrow_id",
        _TERMINAL_VALUES,
    ).fetchall()
    enqueued = []
    for escrow_id, state in missing:
        event_type = f"escrow.{state}"
        optional = {
            "event_id": webhook_event_id(escrow_id, event_type),
            "status": "pending",
            "payload_json": json.dumps(
                {"escrow_id": escrow_id, "event_type": event_type, "state": state},
                sort_keys=True,
                separators=(",", ":"),
            ),
            "next_attempt_at_s": now_s,
            "created_at_s": now_s,
        }
        values = {"escrow_id": escrow_id, "event_type": event_type}
        values.update({name: value for name, value in optional.items() if name in columns})
        names = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Only the (escrow_id, event_type) conflict is ignored; any other
            # constraint failure must surface instead of silently dropping the event.
            cursor = conn.execute(
                f"INSERT INTO webhook_outbox ({names}) VALUES ({marks})"
                " ON CONFLICT (escrow_id, event_type) DO NOTHING",
                tuple(values.values()),
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        if cursor.rowcount == 1:
            enqueued.append(str(escrow_id))
    return enqueued


def _audit(conn: sqlite3.Connection, ledger: LedgerStore) -> list[str]:
    violations = []
    balances = ledger.all_balances()
    total = sum(balances.values())
    if total != 0:
        violations.append(f"ledger balances sum to {total} micros, expected 0")
    chain_ok, reason = ledger.verify_chain()
    if not chain_ok:
        violations.append(f"journal hash chain broken: {reason}")
    placeholders = ", ".join("?" for _ in _TERMINAL_VALUES)
    terminal = conn.execute(
        f"SELECT escrow_id, state FROM escrows WHERE state IN ({placeholders})"
        " ORDER BY escrow_id",
        _TERMINAL_VALUES,
    )
    for escrow_id, state in terminal:
        held = balances.get(_escrow_account(escrow_id), 0)
        if held != 0:
            violations.append(
                f"escrow {escrow_id} is {state} but {_escrow_account(escrow_id)}"
                f" holds {held} micros"
            )
    return violations


def reconcile_database(db_path: str | Path, *, now_s: float) -> ReconcileReport:
    """Repair expired leases and missing webhooks in ``db_path``, then audit it.

    The database must already exist; it is never created.
    """
    if not isinstance(db_path, (str, Path)):
        raise TypeError(f"db_path must be a str or Path, got {type(db_path).__name__}")
    if isinstance(now_s, bool) or not isinstance(now_s, (int, float)):
        raise TypeError(f"now_s must be a number, got {type(now_s).__name__}")
    if not math.isfinite(now_s):
        raise ValueError(f"now_s must be finite, got {now_s!r}")
    now_s = float(now_s)

    uri = Path(db_path).resolve().as_uri() + "?mode=rw"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    try:
        ledger = LedgerStore(conn)
        refunded = _refund_expired_leases(conn, ledger, now_s)
        enqueued = _enqueue_missing_webhooks(conn, now_s)
        violations = _audit(conn, ledger)
    finally:
        conn.close()
    return ReconcileReport(
        expired_leases_refunded=tuple(refunded),
        webhooks_enqueued=tuple(enqueued),
        invariants_ok=not violations,
        violations=tuple(violations),
    )
