import csv
import io
import json

import pytest

from subnet_replay import TraceRecord
from subnet_replay.csv_exporter import (
    CORE_COLUMNS,
    export_records_csv,
    export_summary_json,
    flatten_record,
    neutralize_formula,
)


def parse(text):
    return list(csv.reader(io.StringIO(text)))


def sample_records():
    return [
        TraceRecord(76, "quote", "d1", 200, 42.5, 0.001),
        {"subnet_uid": 3, "operation": "infer", "status_code": 503, "latency_ms": 10, "meta": {"hotkey": "hk1"}},
        TraceRecord(76, "quote", "d2", 404, 7.5, 0.002),
    ]


# -- neutralize_formula -----------------------------------------------------


@pytest.mark.parametrize("value", ["=SUM(A1)", "+1", "-1+2", "@cmd", "\tx", "\rx"])
def test_neutralize_formula_prefixes_dangerous_cells(value):
    assert neutralize_formula(value) == "'" + value


@pytest.mark.parametrize("value", ["", "quote", "1=1", "'already", " =x"])
def test_neutralize_formula_leaves_safe_cells(value):
    assert neutralize_formula(value) == value


# -- flatten_record ---------------------------------------------------------


def test_flatten_trace_record_uses_dataclass_fields():
    rec = TraceRecord(76, "quote", "d1", 200, 42.5, 0.0)
    assert flatten_record(rec) == {
        "subnet_uid": 76,
        "operation": "quote",
        "request_digest": "d1",
        "status_code": 200,
        "latency_ms": 42.5,
        "cost_usd": 0.0,
    }


def test_flatten_nested_mapping_and_sequences():
    flat = flatten_record({"a": {"b": {"c": 1}, "d": [1, 2]}, "e": (3,), "f": {}})
    assert flat == {"a.b.c": 1, "a.d": [1, 2], "e": [3], "f": {}}


def test_flatten_rejects_colliding_columns():
    with pytest.raises(ValueError, match="duplicate column"):
        flatten_record({"a.b": 1, "a": {"b": 2}})


@pytest.mark.parametrize("record", [{1: "x"}, {"": "x"}, {"a": {2: "x"}}])
def test_flatten_rejects_bad_keys(record):
    with pytest.raises(TypeError, match="keys"):
        flatten_record(record)


@pytest.mark.parametrize("record", [None, 5, "text", ["a"], TraceRecord])
def test_flatten_rejects_unsupported_records(record):
    with pytest.raises(TypeError, match="mapping or dataclass"):
        flatten_record(record)


# -- export_records_csv -----------------------------------------------------


def test_csv_happy_path_column_order_and_values():
    rows = parse(export_records_csv(sample_records()))
    assert rows[0] == list(CORE_COLUMNS) + ["meta.hotkey"]
    assert rows[1] == ["76", "quote", "d1", "200", "42.5", "0.001", ""]
    assert rows[2] == ["3", "infer", "", "503", "10", "", "hk1"]
    assert rows[3] == ["76", "quote", "d2", "404", "7.5", "0.002", ""]


def test_csv_is_byte_identical_and_uses_lf():
    first = export_records_csv(sample_records())
    second = export_records_csv(sample_records())
    assert first == second
    assert "\r" not in first and first.endswith("\n")


def test_csv_columns_independent_of_key_order():
    a = export_records_csv([{"z": 1, "a": 2, "operation": "q"}])
    b = export_records_csv([{"operation": "q", "a": 2, "z": 1}])
    assert a == b
    assert parse(a)[0] == ["operation", "a", "z"]


def test_csv_empty_input():
    assert export_records_csv([]) == ""


def test_csv_accepts_generators():
    text = export_records_csv(r for r in sample_records())
    assert text == export_records_csv(sample_records())


def test_csv_neutralizes_formula_injection_in_values_and_headers():
    text = export_records_csv([{"operation": "=HYPERLINK(\"http://x\")", "@evil": "+1", "note": "-cmd|calc"}])
    rows = parse(text)
    assert rows[0] == ["operation", "'@evil", "note"]
    assert rows[1] == ["'=HYPERLINK(\"http://x\")", "'+1", "'-cmd|calc"]


def test_csv_neutralizes_nested_and_list_values():
    rows = parse(export_records_csv([{"meta": {"tag": "=1+1"}, "items": []}]))
    assert rows[0] == ["items", "meta.tag"]
    assert rows[1] == ["[]", "'=1+1"]


def test_csv_numbers_are_not_escaped():
    rows = parse(export_records_csv([{"latency_ms": -1.5, "status_code": -1}]))
    assert rows[1] == ["-1", "-1.5"]


def test_csv_renders_scalars_deterministically():
    record = {"ok": True, "bad": False, "none": None, "big": 1e20, "tiny": 0.1, "lst": [{"b": 1, "a": 2}]}
    rows = parse(export_records_csv([record]))
    assert dict(zip(rows[0], rows[1])) == {
        "ok": "true",
        "bad": "false",
        "none": "",
        "big": "1e+20",
        "tiny": "0.1",
        "lst": '[{"a":2,"b":1}]',
    }


def test_csv_quotes_commas_quotes_and_newlines():
    value = 'a,b "c"\nd'
    text = export_records_csv([{"operation": value}])
    assert parse(text)[1] == [value]


def test_csv_preserves_unicode():
    rows = parse(export_records_csv([{"operation": "τ-quote ✓"}]))
    assert rows[1] == ["τ-quote ✓"]


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"a": 1}])
def test_csv_rejects_non_iterable_of_records(records):
    with pytest.raises(TypeError):
        export_records_csv(records)


def test_csv_reports_failing_record_index():
    with pytest.raises(TypeError, match="record 1"):
        export_records_csv([{"a": 1}, 42])


# -- export_summary_json ----------------------------------------------------


def test_summary_happy_path():
    summary = json.loads(export_summary_json(sample_records()))
    assert summary == {
        "record_count": 3,
        "columns": list(CORE_COLUMNS) + ["meta.hotkey"],
        "subnets": [
            {"subnet_uid": 3, "records": 1, "errors": 1, "total_latency_ms": 10.0, "total_cost_usd": 0.0},
            {"subnet_uid": 76, "records": 2, "errors": 1, "total_latency_ms": 50.0, "total_cost_usd": 0.003},
        ],
        "status_codes": {"200": 1, "404": 1, "503": 1},
    }


def test_summary_is_canonical_and_order_independent():
    records = sample_records()
    text = export_summary_json(records)
    assert text == export_summary_json(list(reversed(records)))
    assert text.endswith("\n")
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"


def test_summary_empty_input():
    assert json.loads(export_summary_json([])) == {
        "record_count": 0,
        "columns": [],
        "subnets": [],
        "status_codes": {},
    }


def test_summary_skips_breakdown_without_int_subnet_uid():
    records = [{"operation": "x", "status_code": 200}, {"subnet_uid": True, "status_code": 500}]
    summary = json.loads(export_summary_json(records))
    assert summary["record_count"] == 2
    assert summary["subnets"] == []
    assert summary["status_codes"] == {"200": 1, "500": 1}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "12", True])
def test_summary_rejects_invalid_numeric_fields(bad):
    with pytest.raises(ValueError, match="record 0: latency_ms"):
        export_summary_json([{"subnet_uid": 1, "latency_ms": bad}])
    with pytest.raises(ValueError, match="record 0: cost_usd"):
        export_summary_json([{"subnet_uid": 1, "cost_usd": bad}])


def test_summary_does_not_neutralize_values():
    summary = json.loads(export_summary_json([{"subnet_uid": 1, "=cmd": 1}]))
    assert summary["columns"] == ["subnet_uid", "=cmd"]
