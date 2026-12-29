"""SQLite transactional webhook outbox with HMAC signing, backoff retry, and dead-lettering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import sqlite3
from typing import Any

from .clock_and_retry import RetryPolicy, next_retry_delay_s
from .webhook_signer import sign_webhook


@dataclass(frozen=True)
class WebhookEvent:
    """Immutable snapshot of a webhook outbox event."""

    event_id: str
    escrow_id: str
    event_type: str
    payload_json: str
    status: str
    attempts: int
    next_attempt_at_s: float
    last_error: str | None
    created_at_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the webhook event to a JSON-compatible dictionary."""
        return {
            "event_id": self.event_id,
            "escrow_id": self.escrow_id,
            "event_type": self.event_type,
            "payload_json": self.payload_json,
            "status": self.status,
            "attempts": self.attempts,
            "next_attempt_at_s": self.next_attempt_at_s,
            "last_error": self.last_error,
            "created_at_s": self.created_at_s,
        }


def _deterministic_event_id(escrow_id: str, event_type: str) -> str:
    digest = hashlib.sha256(f"{escrow_id}:{event_type}".encode("utf-8")).hexdigest()
    return f"evt_{digest[:16]}"


class WebhookQueue:
    """Persistent idempotent webhook outbox with signed delivery and dead-letter quarantine."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        secret: str,
        policy: RetryPolicy | None = None,
    ) -> None:
        self._conn = conn
        self._secret = secret
        self.policy = policy if policy is not None else RetryPolicy()

    def _maybe_commit(self) -> None:
        if self._conn.isolation_level is not None and self._conn.in_transaction:
            self._conn.commit()

    def init_schema(self) -> None:
        """Enable WAL mode and create the webhook_outbox table."""
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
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
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_webhook_outbox_status_due ON webhook_outbox(status, next_attempt_at_s)"
        )
        self._maybe_commit()

    def _row_to_event(self, row: tuple[Any, ...]) -> WebhookEvent:
        return WebhookEvent(
            event_id=str(row[0]),
            escrow_id=str(row[1]),
            event_type=str(row[2]),
            payload_json=str(row[3]),
            status=str(row[4]),
            attempts=int(row[5]),
            next_attempt_at_s=float(row[6]),
            last_error=None if row[7] is None else str(row[7]),
            created_at_s=float(row[8]),
        )

    def enqueue(
        self,
        escrow_id: str,
        event_type: str,
        payload: dict[str, Any],
        now_s: float,
    ) -> WebhookEvent:
        """Idempotently enqueue a webhook event keyed by (escrow_id, event_type)."""
        if not isinstance(escrow_id, str) or not escrow_id.strip():
            raise ValueError("escrow_id must be a non-empty string")
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        existing = self._conn.execute(
            """
            SELECT event_id, escrow_id, event_type, payload_json, status,
                   attempts, next_attempt_at_s, last_error, created_at_s
            FROM webhook_outbox
            WHERE escrow_id = ? AND event_type = ?
            """,
            (escrow_id, event_type),
        ).fetchone()
        if existing is not None:
            return self._row_to_event(existing)

        event_id = _deterministic_event_id(escrow_id, event_type)
        payload_json = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        ts = float(now_s)
        self._conn.execute(
            """
            INSERT INTO webhook_outbox (
                event_id, escrow_id, event_type, payload_json, status,
                attempts, next_attempt_at_s, last_error, created_at_s
            )
            VALUES (?, ?, ?, ?, 'pending', 0, ?, NULL, ?)
            """,
            (event_id, escrow_id, event_type, payload_json, ts, ts),
        )
        self._maybe_commit()
        return WebhookEvent(
            event_id=event_id,
            escrow_id=escrow_id,
            event_type=event_type,
            payload_json=payload_json,
            status="pending",
            attempts=0,
            next_attempt_at_s=ts,
            last_error=None,
            created_at_s=ts,
        )

    def deliver_due(
        self,
        now_s: float,
        sender: Callable[[WebhookEvent, dict[str, str], bytes], Any],
    ) -> list[WebhookEvent]:
        """Attempt delivery of all pending events due at or before now_s."""
        ts = float(now_s)
        rows = self._conn.execute(
            """
            SELECT event_id, escrow_id, event_type, payload_json, status,
                   attempts, next_attempt_at_s, last_error, created_at_s
            FROM webhook_outbox
            WHERE status = 'pending' AND next_attempt_at_s <= ?
            ORDER BY next_attempt_at_s ASC, created_at_s ASC, event_id ASC
            """,
            (ts,),
        ).fetchall()

        results: list[WebhookEvent] = []
        for row in rows:
            event = self._row_to_event(row)
            payload_bytes = event.payload_json.encode("utf-8")
            signature = sign_webhook(self._secret, int(ts), payload_bytes)
            headers = {
                "Content-Type": "application/json",
                "X-Ormas-Signature": signature,
                "X-Ormas-Event-Id": event.event_id,
                "X-Ormas-Event-Type": event.event_type,
            }

            error_msg: str | None = None
            try:
                outcome = sender(event, headers, payload_bytes)
                if outcome is False:
                    error_msg = "sender returned False"
                elif isinstance(outcome, int) and not isinstance(outcome, bool):
                    if not (200 <= outcome < 300):
                        error_msg = f"sender returned HTTP status {outcome}"
            except Exception as exc:  # noqa: BLE001
                error_msg = f"{type(exc).__name__}: {exc}"

            new_attempts = event.attempts + 1
            if error_msg is None:
                new_status = "delivered"
                new_next_attempt = event.next_attempt_at_s
                new_last_error = None
            elif new_attempts >= self.policy.max_attempts:
                new_status = "dead_letter"
                new_next_attempt = event.next_attempt_at_s
                new_last_error = error_msg
            else:
                new_status = "pending"
                delay = next_retry_delay_s(
                    new_attempts, self.policy, seed=event.event_id
                )
                new_next_attempt = ts + delay
                new_last_error = error_msg

            self._conn.execute(
                """
                UPDATE webhook_outbox
                SET status = ?, attempts = ?, next_attempt_at_s = ?, last_error = ?
                WHERE event_id = ?
                """,
                (
                    new_status,
                    new_attempts,
                    new_next_attempt,
                    new_last_error,
                    event.event_id,
                ),
            )
            results.append(
                WebhookEvent(
                    event_id=event.event_id,
                    escrow_id=event.escrow_id,
                    event_type=event.event_type,
                    payload_json=event.payload_json,
                    status=new_status,
                    attempts=new_attempts,
                    next_attempt_at_s=new_next_attempt,
                    last_error=new_last_error,
                    created_at_s=event.created_at_s,
                )
            )

        self._maybe_commit()
        return results

    def list_events(self, status: str | None = None) -> list[WebhookEvent]:
        """List webhook outbox events, optionally filtered by status."""
        if status is not None:
            rows = self._conn.execute(
                """
                SELECT event_id, escrow_id, event_type, payload_json, status,
                       attempts, next_attempt_at_s, last_error, created_at_s
                FROM webhook_outbox
                WHERE status = ?
                ORDER BY created_at_s ASC, event_id ASC
                """,
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT event_id, escrow_id, event_type, payload_json, status,
                       attempts, next_attempt_at_s, last_error, created_at_s
                FROM webhook_outbox
                ORDER BY created_at_s ASC, event_id ASC
                """
            ).fetchall()
        return [self._row_to_event(r) for r in rows]
