import json
import math

import pytest

from subnet_replay.trace_merger import ROLES, TraceSource, merge_trace_files, merge_trace_records


def _event(digest, ts, **extra):
    return {"request_digest": digest, "timestamp_ms": ts, **extra}


def _jsonl(records):
    return [json.dumps(record) + "\n" for record in records]


def _summary(timeline):
    return [(e["timestamp_ms"], e["role"], e["host"]) for e in timeline["events"]]


def test_merges_validator_and_miner_into_one_timeline():
    validator = TraceSource("val-1", "validator", [_event("d1", 100, step="send"), _event("d1", 160, step="recv")])
    miner = TraceSource("miner-1", "miner", [_event("d1", 120, step="handle")])
    [timeline] = merge_trace_records([miner, validator])
    assert timeline["request_digest"] == "d1"
    assert [e["step"] for e in timeline["events"]] == ["send", "handle", "recv"]
    assert timeline["event_count"] == 3
    assert timeline["duplicates_dropped"] == 0
    assert timeline["hosts"] == ["miner-1", "val-1"]
    assert timeline["roles"] == ["validator", "miner"]
    assert timeline["complete"] is True
    assert (timeline["start_ms"], timeline["end_ms"], timeline["duration_ms"]) == (100, 160, 60)


def test_events_are_annotated_with_source_host_and_role():
    [timeline] = merge_trace_records([TraceSource("m-a", "miner", [_event("d1", 5, x=1)])])
    assert timeline["events"] == [{"request_digest": "d1", "timestamp_ms": 5, "x": 1, "host": "m-a", "role": "miner"}]


def test_multiple_hosts_and_requests_are_grouped_and_ordered_by_start():
    sources = [
        TraceSource("val-1", "validator", [_event("d2", 50), _event("d1", 10)]),
        TraceSource("miner-a", "miner", [_event("d1", 20)]),
        TraceSource("miner-b", "miner", [_event("d2", 55), _event("d3", 1)]),
    ]
    timelines = merge_trace_records(sources)
    assert [t["request_digest"] for t in timelines] == ["d3", "d1", "d2"]
    assert timelines[0]["complete"] is False
    assert timelines[0]["roles"] == ["miner"]
    assert timelines[2]["hosts"] == ["miner-b", "val-1"]


def test_equal_start_times_ordered_by_digest():
    sources = [TraceSource("v", "validator", [_event("zz", 1), _event("aa", 1)])]
    assert [t["request_digest"] for t in merge_trace_records(sources)] == ["aa", "zz"]


def test_identical_events_are_deduplicated_and_counted():
    records = [_event("d1", 10, step="send"), _event("d1", 20, step="recv")]
    sources = [TraceSource("val-1", "validator", records), TraceSource("val-1", "validator", records)]
    [timeline] = merge_trace_records(sources)
    assert timeline["event_count"] == 2
    assert timeline["duplicates_dropped"] == 2


def test_dedup_ignores_key_order_but_keeps_distinct_hosts():
    a = {"request_digest": "d1", "timestamp_ms": 10, "x": 1}
    b = {"x": 1, "timestamp_ms": 10, "request_digest": "d1"}
    sources = [
        TraceSource("m1", "miner", [a]),
        TraceSource("m1", "miner", [b]),
        TraceSource("m2", "miner", [a]),
    ]
    [timeline] = merge_trace_records(sources)
    assert _summary(timeline) == [(10, "miner", "m1"), (10, "miner", "m2")]
    assert timeline["duplicates_dropped"] == 1


def test_tie_break_validator_before_miner_then_host():
    sources = [
        TraceSource("m-b", "miner", [_event("d1", 7)]),
        TraceSource("m-a", "miner", [_event("d1", 7)]),
        TraceSource("v-z", "validator", [_event("d1", 7)]),
    ]
    [timeline] = merge_trace_records(sources)
    assert _summary(timeline) == [(7, "validator", "v-z"), (7, "miner", "m-a"), (7, "miner", "m-b")]


def test_output_is_independent_of_source_and_record_order():
    sources = [
        TraceSource("v", "validator", [_event("d1", 1, n=1), _event("d2", 3, n=2), _event("d1", 1, n=0)]),
        TraceSource("m", "miner", [_event("d2", 4), _event("d1", 2)]),
    ]
    expected = merge_trace_records(sources)
    reversed_sources = [source._replace(records=source.records[::-1]) for source in reversed(sources)]
    assert merge_trace_records(reversed_sources) == expected
    assert [e.get("n") for e in expected[0]["events"]] == [0, 1, None]


def test_plain_tuples_are_accepted_and_inputs_not_mutated():
    record = _event("d1", 1.5)
    [timeline] = merge_trace_records([("v", "validator", [record])])
    timeline["events"][0]["timestamp_ms"] = 99
    assert record == _event("d1", 1.5)
    assert timeline["start_ms"] == timeline["end_ms"] == 1.5
    assert timeline["duration_ms"] == 0


def test_empty_sources_yield_no_timelines():
    assert merge_trace_records([]) == []
    assert merge_trace_records([TraceSource("v", "validator", [])]) == []
    assert merge_trace_files([]) == []


def test_matching_host_and_role_fields_are_allowed():
    [timeline] = merge_trace_records([TraceSource("v", "validator", [_event("d1", 1, host="v", role="validator")])])
    assert timeline["events"][0]["host"] == "v"


@pytest.mark.parametrize(
    "record, message",
    [
        ("not a mapping", "must be a mapping"),
        ({"timestamp_ms": 1}, "request_digest"),
        (_event("", 1), "request_digest"),
        (_event(5, 1), "request_digest"),
        ({"request_digest": "d1"}, "timestamp_ms"),
        (_event("d1", "1"), "timestamp_ms"),
        (_event("d1", True), "timestamp_ms"),
        (_event("d1", math.nan), "timestamp_ms"),
        (_event("d1", math.inf), "timestamp_ms"),
        (_event("d1", 1, host="other"), "host 'other' conflicts"),
        (_event("d1", 1, role="miner"), "role 'miner' conflicts"),
    ],
)
def test_malformed_records_raise(record, message):
    with pytest.raises(ValueError, match=message) as excinfo:
        merge_trace_records([TraceSource("v", "validator", [_event("ok", 0), record])])
    assert "source 0 record 1" in str(excinfo.value)


@pytest.mark.parametrize(
    "source, message",
    [
        (("", "miner", []), "host must be"),
        ((3, "miner", []), "host must be"),
        (("h", "relay", []), "role must be one of"),
        (("h", None, []), "role must be one of"),
    ],
)
def test_invalid_sources_raise(source, message):
    with pytest.raises(ValueError, match=message):
        merge_trace_records([source])


def test_roles_constant():
    assert ROLES == ("validator", "miner")


def test_merge_trace_files_reads_jsonl_paths(tmp_path):
    validator_path = tmp_path / "validator.jsonl"
    miner_path = tmp_path / "miner.jsonl"
    validator_path.write_text("".join(_jsonl([_event("d1", 10), _event("d1", 30)])) + "\n", encoding="utf-8")
    miner_path.write_text("".join(_jsonl([_event("d1", 20), _event("d1", 20)])), encoding="utf-8")
    [timeline] = merge_trace_files(
        [TraceSource("v", "validator", validator_path), TraceSource("m", "miner", str(miner_path))]
    )
    assert _summary(timeline) == [(10, "validator", "v"), (20, "miner", "m"), (30, "validator", "v")]
    assert timeline["duplicates_dropped"] == 1
    assert timeline["complete"] is True


def test_merge_trace_files_accepts_lines_and_matches_record_merge():
    records = [_event("d1", 1, a=1), _event("d2", 2)]
    from_lines = merge_trace_files([TraceSource("m", "miner", _jsonl(records))])
    assert from_lines == merge_trace_records([TraceSource("m", "miner", records)])


def test_merge_trace_files_strict_and_lenient_parsing():
    lines = _jsonl([_event("d1", 1)]) + ["{not json\n", "[1, 2]\n"]
    with pytest.raises(ValueError, match="line 2"):
        merge_trace_files([TraceSource("m", "miner", lines)])
    [timeline] = merge_trace_files([TraceSource("m", "miner", lines)], strict=False)
    assert timeline["event_count"] == 1


def test_merge_trace_files_validates_sources_before_reading(tmp_path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ValueError, match="role must be one of"):
        merge_trace_files([TraceSource("v", "validator", missing), TraceSource("m", "bogus", [])])
    with pytest.raises(FileNotFoundError):
        merge_trace_files([TraceSource("v", "validator", missing)])
