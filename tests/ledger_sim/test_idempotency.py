import hashlib
import json
import sqlite3
from dataclasses import FrozenInstanceError

import pytest

from subnet_replay.ledger_sim.idempotency import (
    IdempotencyConflictError,
    IdempotencyRecord,
    IdempotencyStore,
    payload_digest,
)

DIGEST_A = payload_digest({"amount": 10, "to": "alice"})
DIGEST_B = payload_digest({"amount": 11, "to": "alice"})


@pytest.fixture
def conn(tmp_path):
    connection = sqlite3.connect(tmp_path / "ledger.db")
    yield connection
    connection.close()


@pytest.fixture
def store(conn):
    s = IdempotencyStore(conn)
    s.init_schema()
    return s


def _rows(conn):
    return conn.execute("SELECT * FROM idempotency_keys").fetchall()


def test_payload_digest_is_canonical_sha256():
    assert payload_digest({"b": 2, "a": 1}) == payload_digest({"a": 1, "b": 2})
    expected = hashlib.sha256(
        json.dumps({"a": 1}, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert payload_digest({"a": 1}) == expected
    assert DIGEST_A != DIGEST_B


def test_payload_digest_rejects_non_dict_and_nan():
    with pytest.raises(TypeError):
        payload_digest([("a", 1)])
    with pytest.raises(ValueError):
        payload_digest({"a": float("nan")})


def test_init_schema_uses_wal_and_expected_table(conn, store):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    columns = [
        (name, col_type, notnull, pk)
        for _, name, col_type, notnull, _, pk in conn.execute(
            "PRAGMA table_info(idempotency_keys)"
        )
    ]
    assert columns == [
        ("key", "TEXT", 0, 1),
        ("payload_digest", "TEXT", 1, 0),
        ("response_json", "TEXT", 1, 0),
        ("created_at_s", "REAL", 1, 0),
        ("expires_at_s", "REAL", 1, 0),
    ]
    store.init_schema()  # idempotent


def test_unknown_key_returns_none(store):
    assert store.check_or_reserve("k1", DIGEST_A, now_s=100.0) is None


def test_record_response_returns_frozen_record(store):
    rec = store.record_response("k1", DIGEST_A, {"ok": True, "id": 7}, now_s=100.0, ttl_s=60.0)
    assert rec == IdempotencyRecord("k1", DIGEST_A, '{"id":7,"ok":true}', 100.0, 160.0)
    with pytest.raises(FrozenInstanceError):
        rec.key = "other"


def test_same_key_same_digest_returns_cached_record(store):
    rec = store.record_response("k1", DIGEST_A, {"ok": True}, now_s=100.0)
    assert store.check_or_reserve("k1", DIGEST_A, now_s=200.0) == rec
    assert store.record_response("k1", DIGEST_A, {"ok": False}, now_s=200.0) == rec


def test_same_key_different_digest_conflicts_without_overwrite(conn, store):
    store.record_response("k1", DIGEST_A, {"ok": True}, now_s=100.0, ttl_s=60.0)
    before = _rows(conn)
    with pytest.raises(IdempotencyConflictError):
        store.check_or_reserve("k1", DIGEST_B, now_s=159.9)
    with pytest.raises(IdempotencyConflictError):
        store.record_response("k1", DIGEST_B, {"ok": False}, now_s=159.9)
    assert _rows(conn) == before
    assert issubclass(IdempotencyConflictError, ValueError)


def test_expired_entry_is_deleted_and_replaceable(conn, store):
    store.record_response("k1", DIGEST_A, {"ok": True}, now_s=100.0, ttl_s=60.0)
    # Expiry is inclusive: now_s == expires_at_s counts as expired.
    assert store.check_or_reserve("k1", DIGEST_B, now_s=160.0) is None
    assert _rows(conn) == []
    rec = store.record_response("k1", DIGEST_B, {"ok": False}, now_s=160.0, ttl_s=60.0)
    assert store.check_or_reserve("k1", DIGEST_B, now_s=161.0) == rec


def test_record_response_replaces_expired_entry_directly(store):
    store.record_response("k1", DIGEST_A, {"ok": True}, now_s=100.0, ttl_s=60.0)
    rec = store.record_response("k1", DIGEST_B, {"ok": False}, now_s=500.0, ttl_s=60.0)
    assert rec.payload_digest == DIGEST_B
    assert store.check_or_reserve("k1", DIGEST_B, now_s=501.0) == rec


def test_records_persist_across_connections(tmp_path):
    path = tmp_path / "ledger.db"
    first = sqlite3.connect(path)
    store = IdempotencyStore(first)
    store.init_schema()
    rec = store.record_response("k1", DIGEST_A, {"ok": True}, now_s=100.0)
    first.close()
    second = sqlite3.connect(path)
    try:
        assert IdempotencyStore(second).check_or_reserve("k1", DIGEST_A, now_s=101.0) == rec
    finally:
        second.close()


@pytest.mark.parametrize(
    "key, digest",
    [
        ("", DIGEST_A),
        (None, DIGEST_A),
        ("k1", ""),
        ("k1", DIGEST_A.upper()),
        ("k1", DIGEST_A[:-1]),
        ("k1", DIGEST_A + "\n"),
        ("k1", DIGEST_A + "0"),
    ],
)
def test_invalid_key_or_digest_rejected(store, key, digest):
    with pytest.raises(ValueError):
        store.check_or_reserve(key, digest, now_s=100.0)
    with pytest.raises(ValueError):
        store.record_response(key, digest, {}, now_s=100.0)


@pytest.mark.parametrize("ttl_s", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_ttl_rejected(store, ttl_s):
    with pytest.raises(ValueError):
        store.record_response("k1", DIGEST_A, {}, now_s=100.0, ttl_s=ttl_s)
    with pytest.raises(ValueError):
        store.check_or_reserve("k1", DIGEST_A, now_s=100.0, ttl_s=ttl_s)


@pytest.mark.parametrize("now_s", [float("inf"), float("nan")])
def test_invalid_now_rejected(store, now_s):
    with pytest.raises(ValueError):
        store.record_response("k1", DIGEST_A, {}, now_s=now_s)


@pytest.mark.parametrize("now_s", ["100", None, True])
def test_non_numeric_now_rejected(store, now_s):
    with pytest.raises(TypeError):
        store.check_or_reserve("k1", DIGEST_A, now_s=now_s)


def test_non_dict_response_rejected(store):
    with pytest.raises(TypeError):
        store.record_response("k1", DIGEST_A, [1, 2], now_s=100.0)
    with pytest.raises(ValueError):
        store.record_response("k1", DIGEST_A, {"x": float("nan")}, now_s=100.0)
