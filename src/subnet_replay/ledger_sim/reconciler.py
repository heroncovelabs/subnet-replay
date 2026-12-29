"""Crash-recovery reconciler for the ledger simulator database (stdlib only).

``reconcile_database`` runs in one ``BEGIN IMMEDIATE`` transaction and:

1. refunds every ``leased`` escrow whose lease has expired, moving the full
   ``escrow:<escrow_id>`` hold back to the buyer account;
2. enqueues a ``pending`` webhook for every terminal escrow that has no
   matching ``webhook_outbox`` row (skipped if that table does not exist);
3. audits double-entry conservation, the journal hash chain and that terminal
   escrows hold no funds.

Expected tables (beyond ``journal_entries`` from ``LedgerStore``)::

    escrows(escrow_id TEXT PRIMARY KEY, state TEXT, buyer_account TEXT,
            lease_expires_at_s REAL)
    webhook_outbox(event_id TEXT PRIMARY KEY, escrow_id TEXT, event_type TEXT,
                   payload_json TEXT, status TEXT, created_at_s REAL)

Refund journal transactions and webhook event ids are derived from the escrow
id, so re-running the reconciler never refunds or enqueues twice.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.state_machine import (
    TERMINAL_STATES,
    EscrowState,
    require_transition,
)

__all__ = ["ReconcileReport", "reconcile_database"]


@dataclass(frozen=True)
class ReconcileReport:
    expired_leases_refunded: tuple[str, ...]
    webhooks_enqueued: tuple[str, ...]
    invariants_ok: bool
    violations: tuple[str, ...]


def _escrow_account(escrow_id: str) -> str:
    return f"escrow:{escrow_id}"


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _terminal_escrows(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    placeholders = ", ".join("?" for _ in TERMINAL_STATES)
    return conn.execute(
        f"SELECT escrow_id, state FROM escrows WHERE state IN ({placeholders})"
        " ORDER BY escrow_id",
        sorted(TERMINAL_STATES),
    ).fetchall()


def _refund_expired_leases(
    conn: sqlite3.Connection, ledger: LedgerStore, now_s: float
) -> list[str]:
    rows = conn.execute(
        "SELECT escrow_id, buyer_account FROM escrows"
        " WHERE state = ? AND lease_expires_at_s <= ? ORDER BY escrow_id",
        (EscrowState.LEASED.value, now_s),
    ).fetchall()
    target = require_transition(EscrowState.LEASED, EscrowState.SETTLED_REFUNDED)
    refunded: list[str] = []
    for escrow_id, buyer_account in rows:
        tx_id = f"reconcile:lease_expired_refund:{escrow_id}"
        already_posted = conn.execute(
            "SELECT 1 FROM journal_entries WHERE tx_id = ? LIMIT 1", (tx_id,)
        ).fetchone()
        held = ledger.balance_micros(_escrow_account(escrow_id))
        if not already_posted and held > 0:
            ledger.post_entries(
                tx_id,
                [(_escrow_account(escrow_id), -held), (buyer_account, held)],
                now_s=now_s,
                memo=f"lease expired: refund escrow {escrow_id}",
            )
        conn.execute(
            "UPDATE escrows SET state = ? WHERE escrow_id = ? AND state = ?",
            (target, escrow_id, EscrowState.LEASED.value),
        )
        refunded.append(escrow_id)
    return refunded


def _enqueue_missing_webhooks(conn: sqlite3.Connection, now_s: float) -> list[str]:
    if not _table_exists(conn, "webhook_outbox"):
        return []
    enqueued: list[str] = []
    for escrow_id, state in _terminal_escrows(conn):
        event_type = f"escrow.{state}"
        exists = conn.execute(
            "SELECT 1 FROM webhook_outbox WHERE escrow_id = ? AND event_type = ? LIMIT 1",
            (escrow_id, event_type),
        ).fetchone()
        if exists:
            continue
        event_id = f"{event_type}:{escrow_id}"
        payload = json.dumps(
            {"escrow_id": escrow_id, "event_type": event_type, "state": state},
            sort_keys=True,
            separators=(",", ":"),
        )
        conn.execute(
            "INSERT INTO webhook_outbox"
            " (event_id, escrow_id, event_type, payload_json, status, created_at_s)"
            " VALUES (?, ?, ?, ?, 'pending', ?)",
            (event_id, escrow_id, event_type, payload, float(now_s)),
        )
        enqueued.append(event_id)
    return enqueued


def _audit(conn: sqlite3.Connection, ledger: LedgerStore) -> list[str]:
    violations: list[str] = []
    balances = ledger.all_balances()
    total = sum(balances.values())
    if total != 0:
        violations.append(f"conservation: account balances sum to {total} micros, expected 0")
    chain_ok, chain_error = ledger.verify_chain()
    if not chain_ok:
        violations.append(f"hash_chain: {chain_error}")
    for escrow_id, state in _terminal_escrows(conn):
        held = balances.get(_escrow_account(escrow_id), 0)
        if held != 0:
            violations.append(
                f"escrow_hold: {_escrow_account(escrow_id)} holds {held} micros"
                f" in terminal state {state!r}"
            )
    return violations


def reconcile_database(db_path: str | Path, *, now_s: float) -> ReconcileReport:
    """Repair expired leases and missing webhooks, then audit ledger invariants."""
    if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s):
        raise ValueError(f"now_s must be a finite number, got {now_s!r}")
    # mode=rw refuses to create a database that does not already exist.
    uri = Path(db_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as conn:
        ledger = LedgerStore(conn)
        conn.execute("BEGIN IMMEDIATE")
        try:
            refunded = _refund_expired_leases(conn, ledger, now_s)
            enqueued = _enqueue_missing_webhooks(conn, now_s)
            violations = _audit(conn, ledger)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    return ReconcileReport(
        expired_leases_refunded=tuple(refunded),
        webhooks_enqueued=tuple(enqueued),
        invariants_ok=not violations,
        violations=tuple(violations),
    )
