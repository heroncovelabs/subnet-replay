"""SQLite (WAL) idempotency store for ledger simulation requests.

A request is identified by an idempotency key plus a digest of its payload.
Replaying the same key with the same payload returns the cached response;
replaying it with a different payload is a conflict until the entry expires.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass

DEFAULT_TTL_S = 86400.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    payload_digest TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at_s REAL NOT NULL,
    expires_at_s REAL NOT NULL
)
"""


class IdempotencyConflictError(ValueError):
    """Raised when an unexpired key is reused with a different payload digest."""


@dataclass(frozen=True)
class IdempotencyRecord:
    key: str
    payload_digest: str
    response_json: str
    created_at_s: float
    expires_at_s: float


def payload_digest(payload: dict) -> str:
    """Return the SHA-256 hex digest of the canonical (sorted-key) JSON of ``payload``."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_ttl(ttl_s: float) -> None:
    if not math.isfinite(ttl_s) or ttl_s <= 0:
        raise ValueError(f"ttl_s must be a positive finite number, got {ttl_s!r}")


class IdempotencyStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.execute(_SCHEMA)

    def _fetch(self, key: str) -> IdempotencyRecord | None:
        row = self._conn.execute(
            "SELECT key, payload_digest, response_json, created_at_s, expires_at_s"
            " FROM idempotency_keys WHERE key = ?",
            (key,),
        ).fetchone()
        return IdempotencyRecord(*row) if row is not None else None

    def _check(self, key: str, digest: str, now_s: float) -> IdempotencyRecord | None:
        record = self._fetch(key)
        if record is None:
            return None
        if now_s >= record.expires_at_s:
            self._conn.execute("DELETE FROM idempotency_keys WHERE key = ?", (key,))
            return None
        if record.payload_digest != digest:
            raise IdempotencyConflictError(
                f"idempotency key {key!r} already used with a different payload"
            )
        return record

    def check_or_reserve(
        self, key: str, digest: str, now_s: float, ttl_s: float = DEFAULT_TTL_S
    ) -> IdempotencyRecord | None:
        """Return the cached record for ``key``, or None if the key is free.

        Raises IdempotencyConflictError if the key is held, unexpired, by a
        different payload digest. Expired entries are deleted.
        """
        _validate_ttl(ttl_s)
        with self._conn:
            return self._check(key, digest, now_s)

    def record_response(
        self,
        key: str,
        digest: str,
        response_dict: dict,
        now_s: float,
        ttl_s: float = DEFAULT_TTL_S,
    ) -> IdempotencyRecord:
        """Store the response for ``key``; an existing matching entry is returned unchanged."""
        _validate_ttl(ttl_s)
        with self._conn:
            existing = self._check(key, digest, now_s)
            if existing is not None:
                return existing
            record = IdempotencyRecord(
                key=key,
                payload_digest=digest,
                response_json=json.dumps(response_dict, sort_keys=True),
                created_at_s=now_s,
                expires_at_s=now_s + ttl_s,
            )
            self._conn.execute(
                "INSERT INTO idempotency_keys"
                " (key, payload_digest, response_json, created_at_s, expires_at_s)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    record.key,
                    record.payload_digest,
                    record.response_json,
                    record.created_at_s,
                    record.expires_at_s,
                ),
            )
            return record
