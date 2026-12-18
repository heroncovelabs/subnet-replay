import copy

import pytest

from subnet_replay.jsonl_io import filter_traces
from subnet_replay.replay_index import build_trace_index, lookup_trace

_MISSING = object()
_TABLE_NAMES = ("by_trace_id", "by_netuid", "by_method")


def _record(i, *, trace_id=_MISSING, netuid=_MISSING, method=_MISSING, **extra):
    record = {"id": i}
    for field, value in (
        ("trace_id", trace_id),
        ("netuid", netuid),
        ("method", method),
    ):
        if value is not _MISSING:
            record[field] = value
    record.update(extra)
    return record


def test_empty_input_builds_empty_index():
    index = build_trace_index([])
    assert index == {
        "records": [],
        "by_trace_id": {},
        "by_netuid": {},
        "by_method": {},
    }
    assert lookup_trace(index) == []
    assert lookup_trace(index, trace_id="missing") == []
    assert lookup_trace(index, netuid=0) == []
    assert lookup_trace(index, method="") == []


def test_index_schema_and_bucket_contents():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 1, "method": "commit"},
        {"trace_id": "t1", "netuid": 2, "method": "quote"},
    ]
    index = build_trace_index(records)

    assert set(index) == {"records", "by_trace_id", "by_netuid", "by_method"}
    assert isinstance(index["records"], list)
    assert all(isinstance(index[name], dict) for name in _TABLE_NAMES)
    assert index["records"] == records
    assert index["records"] is not records
    assert index["by_trace_id"] == {"t1": [records[0], records[2]], "t2": [records[1]]}
    assert index["by_netuid"] == {1: [records[0], records[1]], 2: [records[2]]}
    assert index["by_method"] == {
        "quote": [records[0], records[2]],
        "commit": [records[1]],
    }


def test_no_filters_returns_all_records_in_input_order():
    records = [{"trace_id": "b"}, {"trace_id": "a"}, {"trace_id": "c"}]
    index = build_trace_index(records)

    out = lookup_trace(index)
    assert out == records
    assert out is not records
    assert out is not index["records"]
    assert all(actual is original for actual, original in zip(out, records))


def test_each_filter_independently():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 2, "method": "commit"},
        {"trace_id": "t3", "netuid": 1, "method": "commit"},
    ]
    index = build_trace_index(records)

    assert lookup_trace(index, trace_id="t2") == [records[1]]
    assert lookup_trace(index, netuid=1) == [records[0], records[2]]
    assert lookup_trace(index, method="commit") == [records[1], records[2]]


def test_combined_filters_are_anded():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 1, "method": "commit"},
        {"trace_id": "t3", "netuid": 2, "method": "quote"},
        {"trace_id": "t4", "netuid": 1, "method": "quote"},
    ]
    index = build_trace_index(records)

    assert lookup_trace(index, netuid=1, method="quote") == [records[0], records[3]]
    assert lookup_trace(index, trace_id="t1", netuid=1, method="quote") == [records[0]]
    assert lookup_trace(index, trace_id="t2", netuid=1, method="quote") == []


def test_combined_filters_with_disjoint_matches_return_empty():
    records = [
        {"trace_id": "a", "netuid": 1, "method": "quote"},
        {"trace_id": "b", "netuid": 2, "method": "commit"},
    ]
    index = build_trace_index(records)

    assert lookup_trace(index, netuid=1, method="commit") == []
    assert lookup_trace(index, trace_id="a", method="commit") == []
    assert lookup_trace(index, trace_id="b", netuid=1) == []


def test_duplicate_records_and_duplicate_keys_are_preserved():
    payload = {"trace_id": "dup", "netuid": 1, "method": "quote"}
    records = [dict(payload), dict(payload), {"trace_id": "dup", "netuid": 1}, payload]
    index = build_trace_index(records)

    out = lookup_trace(index, trace_id="dup")
    assert out == records
    assert [record is original for record, original in zip(out, records)] == [
        True,
        True,
        True,
        True,
    ]
    assert lookup_trace(index, trace_id="dup", netuid=1, method="quote") == [
        records[0],
        records[1],
        records[3],
    ]
    assert len(index["by_trace_id"]["dup"]) == 4


def test_input_order_is_preserved_not_sorted():
    records = [
        {"trace_id": "z", "netuid": 2, "method": "m2"},
        {"trace_id": "a", "netuid": 1, "method": "m1"},
        {"trace_id": "m", "netuid": 2, "method": "m1"},
        {"trace_id": "b", "netuid": 1, "method": "m2"},
    ]
    index = build_trace_index(records)

    assert [record["trace_id"] for record in lookup_trace(index)] == ["z", "a", "m", "b"]
    assert [record["trace_id"] for record in lookup_trace(index, netuid=2)] == ["z", "m"]
    assert [record["trace_id"] for record in lookup_trace(index, method="m1")] == [
        "a",
        "m",
    ]
    assert [record["trace_id"] for record in lookup_trace(index, netuid=1, method="m2")] == [
        "b"
    ]


def test_repeated_lookups_are_deterministic():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 1, "method": "quote"},
        {"trace_id": "t3", "netuid": 2, "method": "quote"},
    ]
    index = build_trace_index(records)

    first = lookup_trace(index, netuid=1, method="quote")
    second = lookup_trace(index, netuid=1, method="quote")
    assert first == second == [records[0], records[1]]
    assert first is not second

    first.append({"trace_id": "junk"})
    assert lookup_trace(index, netuid=1, method="quote") == [records[0], records[1]]


def test_independent_repeated_builds():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 2, "method": "commit"},
    ]
    index_a = build_trace_index(records)
    index_b = build_trace_index(records)

    assert index_a == index_b
    assert index_a is not index_b
    assert index_a["records"] is not index_b["records"]
    assert index_a["by_netuid"] is not index_b["by_netuid"]

    lookup_trace(index_a, netuid=1).append("junk")
    assert lookup_trace(index_b, netuid=1) == [records[0]]


def test_unknown_keys_return_empty_list():
    records = [{"trace_id": "t1", "netuid": 1, "method": "quote"}]
    index = build_trace_index(records)

    assert lookup_trace(index, trace_id="missing") == []
    assert lookup_trace(index, netuid=999) == []
    assert lookup_trace(index, method="missing") == []
    assert lookup_trace(index, trace_id="t1", netuid=999) == []
    assert lookup_trace(index, trace_id="missing", method="quote") == []


def test_missing_and_none_fields_do_not_match_active_filters():
    records = [
        {"trace_id": "a"},
        {"trace_id": "b", "netuid": None},
        {"trace_id": "c", "method": None},
        {"trace_id": "d", "netuid": 1, "method": None},
    ]
    index = build_trace_index(records)

    assert lookup_trace(index, netuid=1) == [records[3]]
    assert lookup_trace(index, method="quote") == []
    assert lookup_trace(index, trace_id="a", netuid=1) == []
    assert lookup_trace(index, trace_id="b") == [records[1]]
    assert lookup_trace(index) == records


def test_falsy_filter_values_are_active():
    records = [
        {"trace_id": "", "netuid": 0, "method": ""},
        {"trace_id": "x", "netuid": 1, "method": "quote"},
        {"trace_id": 0, "netuid": False, "method": "commit"},
    ]
    index = build_trace_index(records)

    assert lookup_trace(index, trace_id="") == [records[0]]
    assert lookup_trace(index, trace_id=0) == [records[2]]
    assert lookup_trace(index, netuid=0) == [records[0], records[2]]
    assert lookup_trace(index, netuid=False) == [records[0], records[2]]
    assert lookup_trace(index, netuid=0.0) == [records[0], records[2]]
    assert lookup_trace(index, method="") == [records[0]]
    assert lookup_trace(index, netuid=0, method="") == [records[0]]


def test_generator_input_is_consumed_once():
    records = [
        {"trace_id": f"t{i}", "netuid": i % 2, "method": "m"} for i in range(5)
    ]
    index = build_trace_index(record for record in records)

    assert index["records"] == records
    assert lookup_trace(index, netuid=1) == [records[1], records[3]]
    assert lookup_trace(index, trace_id="t4") == [records[4]]


def test_build_and_lookup_do_not_mutate_input():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote", "nested": {"x": [1]}},
        {"trace_id": "t2", "netuid": 2, "method": "commit", "nested": {"x": [2]}},
    ]
    snapshot = copy.deepcopy(records)

    index = build_trace_index(records)
    lookup_trace(index)
    lookup_trace(index, netuid=1)
    lookup_trace(index, trace_id="t2", method="commit")

    assert records == snapshot
    assert index["records"][0] is records[0]
    assert index["records"][1] is records[1]


def test_lookup_returns_fresh_lists():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 1, "method": "commit"},
    ]
    index = build_trace_index(records)

    all_records = lookup_trace(index)
    all_records.append({"trace_id": "junk"})
    assert lookup_trace(index) == records

    filtered = lookup_trace(index, netuid=1)
    assert filtered == records
    assert filtered is not index["by_netuid"][1]
    filtered.pop()
    assert lookup_trace(index, netuid=1) == records

    single = lookup_trace(index, trace_id="t1")
    single.clear()
    assert lookup_trace(index, trace_id="t1") == [records[0]]

    combined = lookup_trace(index, netuid=1, method="commit")
    combined.reverse()
    assert lookup_trace(index, netuid=1, method="commit") == [records[1]]


def test_lookup_filters_are_keyword_only():
    index = build_trace_index([{"trace_id": "t1", "netuid": 1, "method": "quote"}])

    with pytest.raises(TypeError):
        lookup_trace(index, "t1")
    with pytest.raises(TypeError):
        lookup_trace(index, "t1", 1, "quote")


def test_unicode_keys():
    records = [
        {"trace_id": "trace-☃", "netuid": "子网-1", "method": "报价"},
        {"trace_id": "trace-é", "netuid": "子网-2", "method": "commit"},
        {"trace_id": "trace-☃", "netuid": "子网-1", "method": "commit"},
    ]
    index = build_trace_index(records)

    assert lookup_trace(index, trace_id="trace-☃") == [records[0], records[2]]
    assert lookup_trace(index, trace_id="trace-é") == [records[1]]
    assert lookup_trace(index, netuid="子网-1") == [records[0], records[2]]
    assert lookup_trace(index, method="报价") == [records[0]]
    assert lookup_trace(index, trace_id="trace-☃", method="commit") == [records[2]]


def test_python_equality_semantics_match_filter_traces():
    records = [
        {"id": 1, "netuid": 1},
        {"id": 2, "netuid": True},
        {"id": 3, "netuid": 1.0},
        {"id": 4, "netuid": 0},
        {"id": 5, "netuid": False},
        {"id": 6, "netuid": "1"},
        {"id": 7, "netuid": None},
        {"id": 8},
    ]
    index = build_trace_index(records)

    for value in (1, True, 1.0, 0, False, 0.0, "1", 2):
        assert lookup_trace(index, netuid=value) == filter_traces(records, netuid=value)

    assert lookup_trace(index, netuid=1) == records[0:3]
    assert lookup_trace(index, netuid=0) == records[3:5]


def test_non_mapping_records_and_unhashable_values_raise_type_error():
    with pytest.raises(TypeError) as excinfo:
        build_trace_index([{"trace_id": "ok"}, 7])
    assert "index 1" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        build_trace_index([{"trace_id": "ok", "method": ["unhashable"]}])
    assert "method" in str(excinfo.value)

    index = build_trace_index([{"trace_id": "ok", "netuid": 1}])
    with pytest.raises(TypeError):
        lookup_trace(index, netuid=[1])


def test_filtered_lookup_uses_precomputed_buckets_not_full_scan():
    records = [
        {"trace_id": "t1", "netuid": 1, "method": "quote"},
        {"trace_id": "t2", "netuid": 1, "method": "commit"},
    ]
    index = build_trace_index(records)
    index["records"].clear()

    assert lookup_trace(index) == []
    assert lookup_trace(index, netuid=1) == records
    assert lookup_trace(index, trace_id="t2", method="commit") == [records[1]]


def test_large_corpus_correctness_and_table_structure():
    records = [
        {
            "trace_id": f"trace-{i % 1000}",
            "netuid": i % 7,
            "method": ("quote", "commit", "reveal")[i % 3],
            "seq": i,
        }
        for i in range(5000)
    ]
    index = build_trace_index(records)

    assert len(index["records"]) == 5000
    assert index["records"] == records
    assert len(index["by_trace_id"]) == 1000
    assert len(index["by_netuid"]) == 7
    assert set(index["by_method"]) == {"quote", "commit", "reveal"}
    assert sum(len(bucket) for bucket in index["by_netuid"].values()) == 5000
    assert sum(len(bucket) for bucket in index["by_trace_id"].values()) == 5000
    assert sum(len(bucket) for bucket in index["by_method"].values()) == 5000
    assert [record["seq"] for record in index["by_netuid"][0]] == list(
        range(0, 5000, 7)
    )
    assert [record["seq"] for record in index["by_trace_id"]["trace-42"]] == list(
        range(42, 5000, 1000)
    )

    assert lookup_trace(index, netuid=3) == [
        record for record in records if record["netuid"] == 3
    ]
    assert lookup_trace(index, netuid=3, method="commit") == [
        record
        for record in records
        if record["netuid"] == 3 and record["method"] == "commit"
    ]
    assert lookup_trace(index, trace_id="trace-42") == [
        record for record in records if record["trace_id"] == "trace-42"
    ]
    assert lookup_trace(index, trace_id="trace-42", netuid=42 % 7) == [
        record
        for record in records
        if record["trace_id"] == "trace-42" and record["netuid"] == 42 % 7
    ]
    assert lookup_trace(index, trace_id="trace-42", method="reveal", netuid=42 % 7) == [
        record
        for record in records
        if record["trace_id"] == "trace-42"
        and record["netuid"] == 42 % 7
        and record["method"] == "reveal"
    ]
    assert lookup_trace(index, netuid=3, method="missing") == []
    assert lookup_trace(index, trace_id="trace-9999") == []