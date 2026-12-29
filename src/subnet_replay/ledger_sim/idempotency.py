"""SQLite-backed idempotency key store for the ledger simulator.

Stdlib only. Each idempotency key maps to the SHA-256 digest of the request
payload it was first used with and the JSON response recorded for it. Within
the TTL window a repeat request with the same digest gets the cached record
back; a repeat with a different digest raises
:class:`IdempotencyConflictError` and leaves the stored row untouched. A row
is expired once ``now_s >= expires_at_s``; expired rows are deleted on lookup
so the key can be reused.

Schema::

    idempotency_keys(key TEXT PRIMARY KEY, payload_digest TEXT NOT NULL,
                     response_json TEXT NOT NULL, created_at_s REAL NOT NULL,
                     expires_at_s REAL NOT NULL)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_TTL_S",
    "IdempotencyConflictError",
    "IdempotencyRecord",
    "IdempotencyStore",
    "payload_digest",
]

DEFAULT_TTL_S = 86400.0

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    payload_digest TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at_s REAL NOT NULL,
    expires_at_s REAL NOT NULL
)
"""


class IdempotencyConflictError(ValueError):
    """An unexpired key was reused with a different payload digest."""


@dataclass(frozen=True)
class IdempotencyRecord:
    key: str
    payload_digest: str
    response_json: str
    created_at_s: float
    expires_at_s: float


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def payload_digest(payload: dict) -> str:
    """Return the SHA-256 hex digest of ``payload`` as canonical JSON."""
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _check_key(key: Any) -> None:
    if not isinstance(key, str) or not key:
        raise ValueError(f"key must be a non-empty string, got {key!r}")


def _check_digest(digest: Any) -> None:
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise ValueError(f"digest must be 64 lowercase hex characters, got {digest!r}")


def _check_time(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or (positive and value <= 0):
        qualifier = "finite positive" if positive else "finite"
        raise ValueError(f"{name} must be a {qualifier} number, got {value!r}")
    return float(value)


class IdempotencyStore:
    """Idempotency keys persisted in the ``idempotency_keys`` table of ``conn``."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def init_schema(self) -> None:
        """Enable WAL journaling and create the table if it does not exist."""
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.execute(_CREATE_TABLE_SQL)

    def check_or_reserve(
        self, key: str, digest: str, now_s: float, ttl_s: float = DEFAULT_TTL_S
    ) -> IdempotencyRecord | None:
        """Return the cached record for ``key``, or ``None`` if the key is free.

        Raises :class:`IdempotencyConflictError` if ``key`` is unexpired and
        was recorded with a different digest. An expired row is deleted.
        ``ttl_s`` is validated for symmetry with :meth:`record_response`.
        """
        _check_key(key)
        _check_digest(digest)
        now_s = _check_time("now_s", now_s)
        _check_time("ttl_s", ttl_s, positive=True)
        with self._conn:
            return self._lookup(key, digest, now_s)

    def record_response(
        self,
        key: str,
        digest: str,
        response_dict: dict,
        now_s: float,
        ttl_s: float = DEFAULT_TTL_S,
    ) -> IdempotencyRecord:
        """Store ``response_dict`` for ``key`` and return the stored record.

        If an unexpired record with the same digest already exists it is
        returned unchanged; one with a different digest raises
        :class:`IdempotencyConflictError` without modifying it.
        """
        _check_key(key)
        _check_digest(digest)
        if not isinstance(response_dict, dict):
            raise TypeError(
                f"response_dict must be a dict, got {type(response_dict).__name__}"
            )
        now_s = _check_time("now_s", now_s)
        ttl_s = _check_time("ttl_s", ttl_s, positive=True)
        record = IdempotencyRecord(
            key=key,
            payload_digest=digest,
            response_json=_canonical_json(response_dict),
            created_at_s=now_s,
            expires_at_s=now_s + ttl_s,
        )
        with self._conn:
            existing = self._lookup(key, digest, now_s)
            if existing is not None:
                return existing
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

    def _lookup(self, key: str, digest: str, now_s: float) -> IdempotencyRecord | None:
        row = self._conn.execute(
            "SELECT key, payload_digest, response_json, created_at_s, expires_at_s"
            " FROM idempotency_keys WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        record = IdempotencyRecord(*row)
        if now_s >= record.expires_at_s:
            self._conn.execute("DELETE FROM idempotency_keys WHERE key = ?", (key,))
            return None
        if record.payload_digest != digest:
            raise IdempotencyConflictError(
                f"idempotency key {key!r} was already used with a different payload"
            )
        return record
