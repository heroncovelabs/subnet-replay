"""Unit tests for SQLite WAL IdempotencyStore (P8-03)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import pytest

from subnet_replay.ledger_sim.idempotency import (
    IdempotencyConflictError,
    IdempotencyRecord,
    IdempotencyStore,
    payload_digest,
)


def test_payload_digest_canonical_key_order() -> None:
    d1 = payload_digest({"b": 2, "a": 1, "nested": {"y": True, "x": [1, 2]}})
    d2 = payload_digest({"nested": {"x": [1, 2], "y": True}, "a": 1, "b": 2})
    d3 = payload_digest({"a": 1, "b": 3})
    assert d1 == d2
    assert len(d1) == 64
    assert d1 != d3


def test_idempotency_store_replay_conflict_and_expiry(tmp_path: Path) -> None:
    db_file = tmp_path / "idem.db"
    conn = sqlite3.connect(db_file)
    try:
        store = IdempotencyStore(conn)
        store.init_schema()

        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        digest_a = payload_digest({"escrow_id": "e1", "amount": 100})
        digest_b = payload_digest({"escrow_id": "e1", "amount": 200})

        assert store.check_or_reserve("k1", digest_a, now_s=1000.0, ttl_s=60.0) is None

        rec = store.record_response(
            "k1", digest_a, {"status": "ok", "id": "e1"}, now_s=1000.0, ttl_s=60.0
        )
        assert isinstance(rec, IdempotencyRecord)
        assert rec.key == "k1"
        assert rec.payload_digest == digest_a
        assert rec.expires_at_s == 1060.0
        assert json.loads(rec.response_json) == {"id": "e1", "status": "ok"}

        # Matching digest before expiry returns cached record
        cached = store.check_or_reserve("k1", digest_a, now_s=1059.0, ttl_s=60.0)
        assert cached == rec

        # Different digest before expiry raises conflict
        with pytest.raises(IdempotencyConflictError):
            store.check_or_reserve("k1", digest_b, now_s=1059.0, ttl_s=60.0)

        with pytest.raises(IdempotencyConflictError):
            store.record_response(
                "k1", digest_b, {"status": "bad"}, now_s=1059.0, ttl_s=60.0
            )

        # At/after expiry, old row is deleted and returns None
        assert store.check_or_reserve("k1", digest_b, now_s=1060.0, ttl_s=60.0) is None
        row = conn.execute(
            "SELECT * FROM idempotency_keys WHERE key = 'k1'"
        ).fetchone()
        assert row is None

        # Key can now be reused with new payload
        rec2 = store.record_response(
            "k1", digest_b, {"status": "replaced"}, now_s=1060.0, ttl_s=60.0
        )
        assert rec2.payload_digest == digest_b
        assert json.loads(rec2.response_json) == {"status": "replaced"}
    finally:
        conn.close()
