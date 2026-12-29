import json
import sqlite3

import pytest

from subnet_replay.ledger_sim.idempotency import (
    IdempotencyConflictError,
    IdempotencyRecord,
    IdempotencyStore,
    payload_digest,
)


@pytest.fixture
def store(tmp_path):
    conn = sqlite3.connect(tmp_path / "idem.db")
    s = IdempotencyStore(conn)
    s.init_schema()
    yield s
    conn.close()


def test_init_schema_enables_wal(tmp_path):
    conn = sqlite3.connect(tmp_path / "wal.db")
    IdempotencyStore(conn).init_schema()
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()


def test_payload_digest_is_order_independent_sha256():
    d1 = payload_digest({"a": 1, "b": [1, 2]})
    d2 = payload_digest({"b": [1, 2], "a": 1})
    assert d1 == d2 and len(d1) == 64
    assert payload_digest({"a": 2, "b": [1, 2]}) != d1


def test_unknown_key_returns_none(store):
    assert store.check_or_reserve("k1", payload_digest({"x": 1}), now_s=0.0) is None


def test_same_key_same_digest_returns_cached_record(store):
    digest = payload_digest({"amount": 5})
    stored = store.record_response("k1", digest, {"ok": True}, now_s=100.0, ttl_s=60.0)
    assert stored == IdempotencyRecord("k1", digest, json.dumps({"ok": True}), 100.0, 160.0)

    cached = store.check_or_reserve("k1", digest, now_s=159.9)
    assert cached == stored
    assert json.loads(cached.response_json) == {"ok": True}
    assert store.record_response("k1", digest, {"ok": False}, now_s=120.0) == stored


def test_mutated_digest_raises_without_overwriting(store):
    digest = payload_digest({"amount": 5})
    stored = store.record_response("k1", digest, {"ok": True}, now_s=0.0, ttl_s=60.0)
    mutated = payload_digest({"amount": 6})

    with pytest.raises(IdempotencyConflictError):
        store.check_or_reserve("k1", mutated, now_s=10.0)
    with pytest.raises(IdempotencyConflictError):
        store.record_response("k1", mutated, {"ok": False}, now_s=10.0)

    assert store.check_or_reserve("k1", digest, now_s=10.0) == stored


def test_conflict_error_is_value_error():
    assert issubclass(IdempotencyConflictError, ValueError)


def test_expired_entry_is_deleted_and_replaceable(store):
    digest = payload_digest({"amount": 5})
    store.record_response("k1", digest, {"ok": True}, now_s=0.0, ttl_s=60.0)
    mutated = payload_digest({"amount": 6})

    assert store.check_or_reserve("k1", mutated, now_s=60.0) is None
    assert store.check_or_reserve("k1", digest, now_s=60.0) is None

    replaced = store.record_response("k1", mutated, {"ok": False}, now_s=61.0, ttl_s=30.0)
    assert replaced.payload_digest == mutated
    assert replaced.expires_at_s == 91.0
    assert store.check_or_reserve("k1", mutated, now_s=62.0) == replaced


def test_record_response_replaces_expired_entry_directly(store):
    digest = payload_digest({"amount": 5})
    store.record_response("k1", digest, {"ok": True}, now_s=0.0, ttl_s=60.0)
    mutated = payload_digest({"amount": 6})
    replaced = store.record_response("k1", mutated, {"ok": False}, now_s=60.0)
    assert replaced.created_at_s == 60.0
    assert store.check_or_reserve("k1", mutated, now_s=61.0) == replaced


@pytest.mark.parametrize("ttl_s", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_ttl_rejected(store, ttl_s):
    digest = payload_digest({})
    with pytest.raises(ValueError):
        store.check_or_reserve("k1", digest, now_s=0.0, ttl_s=ttl_s)
    with pytest.raises(ValueError):
        store.record_response("k1", digest, {}, now_s=0.0, ttl_s=ttl_s)
