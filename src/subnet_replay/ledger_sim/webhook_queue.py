"""SQLite-backed outbox of signed escrow webhooks with retry and dead-lettering.

Stdlib only. Each ``(escrow_id, event_type)`` pair maps to exactly one row, so
re-enqueueing after a crash returns the existing event instead of emitting a
duplicate. :meth:`WebhookQueue.deliver_due` signs each due payload with
:func:`sign_webhook` and hands it to the caller's sender. A failed delivery
(``False`` or an exception) is rescheduled with :func:`next_retry_delay_s`
until ``policy.max_attempts`` attempts have failed, after which the event is
moved to ``dead_letter`` and never picked up again.

Schema::

    webhook_outbox(event_id TEXT PRIMARY KEY, escrow_id TEXT NOT NULL,
                   event_type TEXT NOT NULL, payload_json TEXT NOT NULL,
                   status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                   next_attempt_at_s REAL NOT NULL, last_error TEXT,
                   created_at_s REAL NOT NULL, UNIQUE(escrow_id, event_type))
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable

from subnet_replay.ledger_sim.clock_and_retry import RetryPolicy, next_retry_delay_s
from subnet_replay.ledger_sim.webhook_signer import sign_webhook

__all__ = [
    "SIGNATURE_HEADER",
    "STATUS_DEAD_LETTER",
    "STATUS_DELIVERED",
    "STATUS_PENDING",
    "WebhookEvent",
    "WebhookQueue",
    "webhook_event_id",
]

SIGNATURE_HEADER = "X-Ormas-Signature"

STATUS_PENDING = "pending"
STATUS_DELIVERED = "delivered"
STATUS_DEAD_LETTER = "dead_letter"
_STATUSES = frozenset({STATUS_PENDING, STATUS_DELIVERED, STATUS_DEAD_LETTER})

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS webhook_outbox (
    event_id TEXT PRIMARY KEY,
    escrow_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at_s REAL NOT NULL,
    last_error TEXT,
    created_at_s REAL NOT NULL,
    UNIQUE(escrow_id, event_type)
)
"""

_COLUMNS = (
    "event_id, escrow_id, event_type, payload_json, status, attempts,"
    " next_attempt_at_s, last_error, created_at_s"
)


@dataclass(frozen=True)
class WebhookEvent:
    event_id: str
    escrow_id: str
    event_type: str
    payload_json: str
    status: str
    attempts: int
    next_attempt_at_s: float
    last_error: str | None
    created_at_s: float


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def webhook_event_id(escrow_id: str, event_type: str) -> str:
    """Deterministic id so a replayed enqueue maps to the same row."""
    key = _canonical_json([escrow_id, event_type])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _check_name(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")


def _check_time(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


class WebhookQueue:
    """Webhook outbox persisted in the ``webhook_outbox`` table of ``conn``."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        secret: str,
        policy: RetryPolicy | None = None,
    ) -> None:
        _check_name("secret", secret)
        self._conn = conn
        self._secret = secret
        self._policy = policy if policy is not None else RetryPolicy()

    def init_schema(self) -> None:
        """Enable WAL journaling and create the table if it does not exist."""
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.execute(_CREATE_TABLE_SQL)

    def enqueue(
        self, escrow_id: str, event_type: str, payload: dict, now_s: float
    ) -> WebhookEvent:
        """Queue ``payload`` for delivery and return the stored event.

        If an event for ``(escrow_id, event_type)`` already exists it is
        returned unchanged, whatever its status or payload.
        """
        _check_name("escrow_id", escrow_id)
        _check_name("event_type", event_type)
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        payload_json = _canonical_json(payload)
        now_s = _check_time("now_s", now_s)
        with self._conn:
            self._conn.execute(
                f"INSERT OR IGNORE INTO webhook_outbox ({_COLUMNS})"
                " VALUES (?, ?, ?, ?, ?, 0, ?, NULL, ?)",
                (
                    webhook_event_id(escrow_id, event_type),
                    escrow_id,
                    event_type,
                    payload_json,
                    STATUS_PENDING,
                    now_s,
                    now_s,
                ),
            )
            row = self._conn.execute(
                f"SELECT {_COLUMNS} FROM webhook_outbox"
                " WHERE escrow_id = ? AND event_type = ?",
                (escrow_id, event_type),
            ).fetchone()
        return WebhookEvent(*row)

    def deliver_due(
        self, now_s: float, sender: Callable[[str, bytes, dict[str, str]], bool]
    ) -> dict[str, int]:
        """Attempt every pending event whose ``next_attempt_at_s <= now_s``.

        ``sender(event_id, payload_bytes, headers)`` must return ``True`` once
        the receiver has accepted the webhook. Each outcome is committed
        before the next event is sent. Returns counts keyed by ``attempted``,
        ``delivered``, ``retried`` and ``dead_lettered``.
        """
        now_s = _check_time("now_s", now_s)
        due = self._conn.execute(
            f"SELECT {_COLUMNS} FROM webhook_outbox"
            " WHERE status = ? AND next_attempt_at_s <= ?"
            " ORDER BY next_attempt_at_s, created_at_s, event_id",
            (STATUS_PENDING, now_s),
        ).fetchall()
        counts = {"attempted": 0, "delivered": 0, "retried": 0, "dead_lettered": 0}
        for row in due:
            event = WebhookEvent(*row)
            payload_bytes = event.payload_json.encode("utf-8")
            headers = {
                SIGNATURE_HEADER: sign_webhook(
                    self._secret, math.floor(now_s), payload_bytes
                ),
                "Content-Type": "application/json",
            }
            try:
                accepted = sender(event.event_id, payload_bytes, headers) is True
                error = None if accepted else "sender returned False"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            counts["attempted"] += 1
            counts[self._record_attempt(event, now_s, error)] += 1
        return counts

    def list_events(self, status: str | None = None) -> list[WebhookEvent]:
        """Return all events, or only those with ``status``, oldest first."""
        query = f"SELECT {_COLUMNS} FROM webhook_outbox"
        params: tuple[str, ...] = ()
        if status is not None:
            if status not in _STATUSES:
                raise ValueError(
                    f"status must be one of {sorted(_STATUSES)}, got {status!r}"
                )
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at_s, event_id"
        return [WebhookEvent(*row) for row in self._conn.execute(query, params)]

    def _record_attempt(
        self, event: WebhookEvent, now_s: float, error: str | None
    ) -> str:
        """Persist one attempt (``error is None`` means success); return its counts key."""
        attempts = event.attempts + 1
        next_attempt_at_s = event.next_attempt_at_s
        if error is None:
            status, outcome = STATUS_DELIVERED, "delivered"
        elif attempts >= self._policy.max_attempts:
            status, outcome = STATUS_DEAD_LETTER, "dead_lettered"
        else:
            status, outcome = STATUS_PENDING, "retried"
            next_attempt_at_s = now_s + next_retry_delay_s(
                attempts, self._policy, seed=event.event_id
            )
        with self._conn:
            self._conn.execute(
                "UPDATE webhook_outbox SET status = ?, attempts = ?,"
                " next_attempt_at_s = ?, last_error = ? WHERE event_id = ?",
                (status, attempts, next_attempt_at_s, error, event.event_id),
            )
        return outcome
