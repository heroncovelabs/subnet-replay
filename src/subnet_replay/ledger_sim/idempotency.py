"""SQLite WAL idempotency key store with payload digest conflict detection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import sqlite3
from typing import Any


class IdempotencyConflictError(ValueError):
    """Raised when an unexpired idempotency key is reused with a different payload."""


@dataclass(frozen=True)
class IdempotencyRecord:
    """Stored response for a previously executed idempotent request."""

    key: str
    payload_digest: str
    response_json: str
    created_at_s: float
    expires_at_s: float


def payload_digest(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over a JSON-serializable payload dict."""
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class IdempotencyStore:
    """Persistent SQLite idempotency table supporting TTL expiration and conflict checks."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def _maybe_commit(self) -> None:
        if self._conn.isolation_level is not None and self._conn.in_transaction:
            self._conn.commit()

    def init_schema(self) -> None:
        """Enable WAL mode and create the idempotency_keys table."""
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                key TEXT PRIMARY KEY,
                payload_digest TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at_s REAL NOT NULL,
                expires_at_s REAL NOT NULL
            )
            """
        )
        self._maybe_commit()

    def check_or_reserve(
        self,
        key: str,
        digest: str,
        now_s: float,
        ttl_s: float = 86400.0,
    ) -> IdempotencyRecord | None:
        """Look up an idempotency key; evict expired entries and reject payload mismatches."""
        if not isinstance(key, str) or not key:
            raise ValueError("idempotency key must be a non-empty string")
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")

        row = self._conn.execute(
            """
            SELECT key, payload_digest, response_json, created_at_s, expires_at_s
            FROM idempotency_keys
            WHERE key = ?
            """,
            (key,),
        ).fetchone()
        if row is None:
            return None

        record = IdempotencyRecord(
            key=row[0],
            payload_digest=row[1],
            response_json=row[2],
            created_at_s=float(row[3]),
            expires_at_s=float(row[4]),
        )
        if record.expires_at_s <= float(now_s):
            self._conn.execute(
                "DELETE FROM idempotency_keys WHERE key = ?",
                (key,),
            )
            self._maybe_commit()
            return None

        if record.payload_digest != digest:
            raise IdempotencyConflictError(
                f"idempotency key {key!r} reused with mismatched payload digest"
            )
        return record

    def record_response(
        self,
        key: str,
        digest: str,
        response_dict: dict[str, Any],
        now_s: float,
        ttl_s: float = 86400.0,
    ) -> IdempotencyRecord:
        """Store or overwrite an expired idempotency response record."""
        if not isinstance(key, str) or not key:
            raise ValueError("idempotency key must be a non-empty string")
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")

        existing = self.check_or_reserve(key, digest, now_s, ttl_s=ttl_s)
        if existing is not None:
            return existing

        created = float(now_s)
        expires = created + float(ttl_s)
        response_json = json.dumps(
            response_dict,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        self._conn.execute(
            """
            INSERT OR REPLACE INTO idempotency_keys
                (key, payload_digest, response_json, created_at_s, expires_at_s)
            VALUES (?, ?, ?, ?, ?)
            """,
            (key, digest, response_json, created, expires),
        )
        self._maybe_commit()
        return IdempotencyRecord(
            key=key,
            payload_digest=digest,
            response_json=response_json,
            created_at_s=created,
            expires_at_s=expires,
        )
