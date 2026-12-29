"""SQLite-backed outbound webhook queue with signed delivery and retries (stdlib only).

Events are unique per ``(escrow_id, event_type)``, so re-enqueueing after a crash
returns the existing row instead of creating a duplicate. ``deliver_due`` sends
every pending event whose ``next_attempt_at_s`` has been reached, signing the
canonical JSON payload with ``sign_webhook`` in the ``X-Ormas-Signature`` header.
Failed sends are rescheduled with ``next_retry_delay_s``; once an event has
failed ``policy.max_attempts`` times it is moved to ``dead_letter`` for good.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Callable

from subnet_replay.ledger_sim.clock_and_retry import RetryPolicy, next_retry_delay_s
from subnet_replay.ledger_sim.webhook_signer import sign_webhook

__all__ = ["SIGNATURE_HEADER", "WebhookEvent", "WebhookQueue"]

SIGNATURE_HEADER = "X-Ormas-Signature"

STATUS_PENDING = "pending"
STATUS_DELIVERED = "delivered"
STATUS_DEAD_LETTER = "dead_letter"
_STATUSES = (STATUS_PENDING, STATUS_DELIVERED, STATUS_DEAD_LETTER)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS webhook_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    escrow_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at_s REAL NOT NULL,
    last_error TEXT,
    created_at_s REAL NOT NULL,
    UNIQUE (escrow_id, event_type)
)
"""

_COLUMNS = (
    "event_id, escrow_id, event_type, payload_json, status, attempts,"
    " next_attempt_at_s, last_error, created_at_s"
)


@dataclass(frozen=True)
class WebhookEvent:
    event_id: int
    escrow_id: str
    event_type: str
    payload_json: str
    status: str
    attempts: int
    next_attempt_at_s: float
    last_error: str | None
    created_at_s: float


def _require_non_empty_str(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_time(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number, got {value!r}")


class WebhookQueue:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        secret: str,
        policy: RetryPolicy | None = None,
    ) -> None:
        _require_non_empty_str("secret", secret)
        self._conn = conn
        self._secret = secret
        self._policy = policy if policy is not None else RetryPolicy()

    def init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.execute(_SCHEMA)

    def _fetch_one(self, where: str, params: tuple) -> WebhookEvent | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM webhook_events WHERE {where}", params
        ).fetchone()
        return WebhookEvent(*row) if row is not None else None

    def enqueue(
        self, escrow_id: str, event_type: str, payload: dict, now_s: float
    ) -> WebhookEvent:
        """Queue an event; an existing ``(escrow_id, event_type)`` row is returned unchanged."""
        _require_non_empty_str("escrow_id", escrow_id)
        _require_non_empty_str("event_type", event_type)
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        _require_time("now_s", now_s)
        payload_json = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO webhook_events"
                " (escrow_id, event_type, payload_json, status, attempts,"
                " next_attempt_at_s, last_error, created_at_s)"
                " VALUES (?, ?, ?, ?, 0, ?, NULL, ?)",
                (escrow_id, event_type, payload_json, STATUS_PENDING, now_s, now_s),
            )
        event = self._fetch_one("escrow_id = ? AND event_type = ?", (escrow_id, event_type))
        assert event is not None
        return event

    def deliver_due(
        self,
        now_s: float,
        sender: Callable[[str, bytes, dict[str, str]], bool],
    ) -> dict[str, int]:
        """Send every due pending event as ``sender(event_type, body, headers)``.

        Returns counts of events ``delivered``, ``retried`` and ``dead_lettered``.
        A sender that returns anything other than ``True`` or raises counts as a failure.
        """
        _require_time("now_s", now_s)
        due = [
            WebhookEvent(*row)
            for row in self._conn.execute(
                f"SELECT {_COLUMNS} FROM webhook_events"
                " WHERE status = ? AND next_attempt_at_s <= ?"
                " ORDER BY next_attempt_at_s, event_id",
                (STATUS_PENDING, now_s),
            ).fetchall()
        ]
        counts = {"delivered": 0, "retried": 0, "dead_lettered": 0}
        for event in due:
            body = event.payload_json.encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                SIGNATURE_HEADER: sign_webhook(self._secret, int(now_s), body),
            }
            try:
                ok = sender(event.event_type, body, headers) is True
                error = None if ok else "sender returned False"
            except Exception as exc:  # any sender failure is retried
                ok = False
                error = f"{type(exc).__name__}: {exc}"
            if ok:
                self._update(event.event_id, STATUS_DELIVERED, event.attempts + 1,
                             event.next_attempt_at_s, None)
                counts["delivered"] += 1
                continue
            attempts = event.attempts + 1
            if attempts >= self._policy.max_attempts:
                self._update(event.event_id, STATUS_DEAD_LETTER, attempts,
                             event.next_attempt_at_s, error)
                counts["dead_lettered"] += 1
            else:
                delay = next_retry_delay_s(attempts, self._policy, seed=str(event.event_id))
                self._update(event.event_id, STATUS_PENDING, attempts, now_s + delay, error)
                counts["retried"] += 1
        return counts

    def _update(
        self,
        event_id: int,
        status: str,
        attempts: int,
        next_attempt_at_s: float,
        last_error: str | None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE webhook_events"
                " SET status = ?, attempts = ?, next_attempt_at_s = ?, last_error = ?"
                " WHERE event_id = ?",
                (status, attempts, next_attempt_at_s, last_error, event_id),
            )

    def list_events(self, status: str | None = None) -> list[WebhookEvent]:
        """Return events (optionally filtered by ``status``) in insertion order."""
        if status is None:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM webhook_events ORDER BY event_id"
            ).fetchall()
        elif status in _STATUSES:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM webhook_events WHERE status = ? ORDER BY event_id",
                (status,),
            ).fetchall()
        else:
            raise ValueError(f"unknown status {status!r}; expected one of {_STATUSES}")
        return [WebhookEvent(*row) for row in rows]
