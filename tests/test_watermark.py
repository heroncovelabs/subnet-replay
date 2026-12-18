import pytest

from subnet_replay import TraceRecord
from subnet_replay.watermark import (
    ALGORITHM,
    compute_corpus_watermark,
    verify_corpus_watermark,
)


def _recs():
    return [
        {"subnet_uid": 1, "operation": "quote", "timestamp": 100.0},
        {"subnet_uid": 2, "operation": "swap", "timestamp": 50.5},
        {"subnet_uid": 1, "operation": "quote", "timestamp": 200},
    ]


def test_watermark_fields():
    wm = compute_corpus_watermark(_recs(), corpus_name="c1")
    assert wm["algorithm"] == ALGORITHM
    assert wm["corpus_name"] == "c1"
    assert wm["record_count"] == 3
    assert wm["min_timestamp"] == 50.5
    assert wm["max_timestamp"] == 200.0
    assert len(wm["checksum"]) == 64


def test_checksum_is_order_independent():
    a = compute_corpus_watermark(_recs(), corpus_name="c")
    b = compute_corpus_watermark(list(reversed(_recs())), corpus_name="c")
    assert a == b


def test_checksum_is_deterministic_across_key_order():
    r1 = [{"subnet_uid": 1, "timestamp": 1.0, "operation": "x"}]
    r2 = [{"operation": "x", "timestamp": 1.0, "subnet_uid": 1}]
    assert compute_corpus_watermark(r1, corpus_name="c") == compute_corpus_watermark(r2, corpus_name="c")


def test_duplicates_change_checksum():
    base = compute_corpus_watermark(_recs(), corpus_name="c")
    dup = compute_corpus_watermark(_recs() + [_recs()[0]], corpus_name="c")
    assert dup["record_count"] == 4
    assert dup["checksum"] != base["checksum"]


def test_content_change_changes_checksum():
    base = compute_corpus_watermark(_recs(), corpus_name="c")
    changed = _recs()
    changed[1] = {**changed[1], "operation": "other"}
    assert compute_corpus_watermark(changed, corpus_name="c")["checksum"] != base["checksum"]


def test_empty_corpus():
    wm = compute_corpus_watermark([], corpus_name="empty")
    assert wm["record_count"] == 0
    assert wm["min_timestamp"] is None and wm["max_timestamp"] is None
    assert verify_corpus_watermark([], wm)["ok"] is True


def test_records_without_timestamps():
    wm = compute_corpus_watermark([{"a": 1}, {"a": 2}], corpus_name="nots")
    assert wm["record_count"] == 2
    assert wm["min_timestamp"] is None and wm["max_timestamp"] is None


def test_ts_alias_is_used():
    wm = compute_corpus_watermark([{"ts": 5}, {"ts": 3}], corpus_name="c")
    assert wm["min_timestamp"] == 3.0 and wm["max_timestamp"] == 5.0


def test_dataclass_records_supported():
    recs = [TraceRecord(76, "quote", "d" * 64, 200, 1.0, 0.0)]
    wm = compute_corpus_watermark(recs, corpus_name="dc")
    assert wm["record_count"] == 1
    assert wm["min_timestamp"] is None
    assert verify_corpus_watermark(recs, wm)["ok"] is True


def test_verify_success():
    wm = compute_corpus_watermark(_recs(), corpus_name="c")
    res = verify_corpus_watermark(list(reversed(_recs())), wm)
    assert res["ok"] is True
    assert res["mismatches"] == []


def test_verify_detects_mismatches():
    wm = compute_corpus_watermark(_recs(), corpus_name="c")
    res = verify_corpus_watermark(_recs()[:2], wm)
    assert res["ok"] is False
    assert "record_count" in res["mismatches"]
    assert "checksum" in res["mismatches"]
    assert "max_timestamp" in res["mismatches"]


def test_verify_rejects_unknown_algorithm():
    wm = compute_corpus_watermark(_recs(), corpus_name="c")
    wm["algorithm"] = "md5-nope"
    with pytest.raises(ValueError):
        verify_corpus_watermark(_recs(), wm)


def test_invalid_corpus_name():
    with pytest.raises(ValueError):
        compute_corpus_watermark([], corpus_name="")


def test_non_numeric_timestamp_rejected():
    with pytest.raises(TypeError):
        compute_corpus_watermark([{"timestamp": "yesterday"}], corpus_name="c")


def test_unsupported_record_type():
    with pytest.raises(TypeError):
        compute_corpus_watermark([42], corpus_name="c")
