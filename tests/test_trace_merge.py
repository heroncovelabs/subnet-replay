import pytest

from subnet_replay.trace_merge import MERGE_KEY_FIELDS, merge_trace_streams


def _span(ts, trace_id, span_id, **extra):
    return {"timestamp_utc": ts, "trace_id": trace_id, "span_id": span_id, **extra}


def _keys(records):
    return [tuple(r[f] for f in MERGE_KEY_FIELDS) for r in records]


def test_merges_streams_by_timestamp():
    a = [_span("2024-01-01T00:00:01Z", "t1", "a1"), _span("2024-01-01T00:00:03Z", "t1", "a2")]
    b = [_span("2024-01-01T00:00:02Z", "t2", "b1"), _span("2024-01-01T00:00:04Z", "t2", "b2")]
    merged = merge_trace_streams([a, b])
    assert [r["span_id"] for r in merged] == ["a1", "b1", "a2", "b2"]


def test_equal_timestamps_ordered_by_trace_id_then_span_id():
    ts = "2024-01-01T00:00:00Z"
    a = [_span(ts, "t2", "s1"), _span(ts, "t2", "s3")]
    b = [_span(ts, "t1", "s9"), _span(ts, "t2", "s2")]
    merged = merge_trace_streams([a, b])
    assert _keys(merged) == [(ts, "t1", "s9"), (ts, "t2", "s1"), (ts, "t2", "s2"), (ts, "t2", "s3")]


def test_output_is_independent_of_stream_order_for_distinct_keys():
    a = [_span("2024-01-01T00:00:01Z", "t1", "a"), _span("2024-01-01T00:00:05Z", "t1", "c")]
    b = [_span("2024-01-01T00:00:03Z", "t2", "b")]
    c = [_span("2024-01-01T00:00:00Z", "t3", "z")]
    expected = merge_trace_streams([a, b, c])
    assert merge_trace_streams([c, b, a]) == expected
    assert merge_trace_streams([b, a, c]) == expected
    assert [r["span_id"] for r in expected] == ["z", "a", "b", "c"]


def test_dedup_keeps_first_occurrence_in_merged_order():
    a = [_span("2024-01-01T00:00:02Z", "t1", "dup", source="a")]
    b = [_span("2024-01-01T00:00:01Z", "t1", "dup", source="b")]
    merged = merge_trace_streams([a, b])
    assert merged == [_span("2024-01-01T00:00:01Z", "t1", "dup", source="b")]


def test_dedup_identical_keys_prefers_earlier_stream():
    rec = ("2024-01-01T00:00:01Z", "t1", "s1")
    a = [_span(*rec, source="a")]
    b = [_span(*rec, source="b")]
    assert [r["source"] for r in merge_trace_streams([a, b])] == ["a"]
    assert [r["source"] for r in merge_trace_streams([b, a])] == ["b"]


def test_dedup_within_single_stream():
    stream = [
        _span("2024-01-01T00:00:01Z", "t1", "s1", n=1),
        _span("2024-01-01T00:00:01Z", "t1", "s1", n=2),
        _span("2024-01-01T00:00:02Z", "t1", "s2", n=3),
    ]
    assert [r["n"] for r in merge_trace_streams([stream])] == [1, 3]


def test_dedup_disabled_keeps_all_records_stably():
    rec = ("2024-01-01T00:00:01Z", "t1", "s1")
    a = [_span(*rec, source="a1"), _span(*rec, source="a2")]
    b = [_span(*rec, source="b1")]
    merged = merge_trace_streams([a, b], dedup_by_span_id=False)
    assert [r["source"] for r in merged] == ["a1", "a2", "b1"]


def test_empty_inputs():
    assert merge_trace_streams([]) == []
    assert merge_trace_streams([[], []]) == []
    only = [_span("2024-01-01T00:00:00Z", "t", "s")]
    assert merge_trace_streams([[], only, []]) == only


def test_accepts_generators_and_tuples():
    a = (_span("2024-01-01T00:00:0%dZ" % i, "t", "a%d" % i) for i in (1, 3))
    b = (_span("2024-01-01T00:00:02Z", "t", "b"),)
    merged = merge_trace_streams(iter([a, b]))
    assert [r["span_id"] for r in merged] == ["a1", "b", "a3"]


def test_returns_copies_and_preserves_extra_fields():
    original = _span("2024-01-01T00:00:00Z", "t", "s", attrs={"k": "v"})
    merged = merge_trace_streams([[original]])
    assert merged == [original]
    assert merged[0] is not original
    merged[0]["span_id"] = "changed"
    assert original["span_id"] == "s"


def test_is_deterministic_across_calls():
    a = [_span("2024-01-01T00:00:0%dZ" % i, "t%d" % (i % 2), "a%d" % i) for i in range(5)]
    b = [_span("2024-01-01T00:00:0%dZ" % i, "t%d" % (i % 3), "b%d" % i) for i in range(5)]
    assert merge_trace_streams([a, b]) == merge_trace_streams([a, b])


def test_unsorted_stream_raises():
    stream = [_span("2024-01-01T00:00:02Z", "t", "a"), _span("2024-01-01T00:00:01Z", "t", "b")]
    with pytest.raises(ValueError, match="stream 0 record 1: out of order"):
        merge_trace_streams([stream])


def test_unsorted_tie_break_raises():
    ts = "2024-01-01T00:00:00Z"
    stream = [_span(ts, "t", "s2"), _span(ts, "t", "s1")]
    with pytest.raises(ValueError, match="out of order"):
        merge_trace_streams([[], stream])


@pytest.mark.parametrize("field", MERGE_KEY_FIELDS)
def test_missing_key_field_raises(field):
    record = _span("2024-01-01T00:00:00Z", "t", "s")
    del record[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        merge_trace_streams([[record]])


@pytest.mark.parametrize("field", MERGE_KEY_FIELDS)
@pytest.mark.parametrize("value", [None, 1, 1.5, True])
def test_non_string_key_field_raises(field, value):
    record = _span("2024-01-01T00:00:00Z", "t", "s")
    record[field] = value
    with pytest.raises(ValueError, match=f"field '{field}' must be a string"):
        merge_trace_streams([[record]])


def test_non_mapping_record_raises():
    with pytest.raises(TypeError, match="stream 1 record 0: expected a mapping"):
        merge_trace_streams([[], [("2024-01-01T00:00:00Z", "t", "s")]])
