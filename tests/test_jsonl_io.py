import copy
import io
import json
from types import MappingProxyType

import pytest

from subnet_replay.jsonl_io import filter_traces, load_trace_jsonl, write_trace_jsonl


def test_load_empty_input_returns_empty_list():
    assert load_trace_jsonl([]) == []


def test_load_path_utf8_and_blank_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('\n{"name": "café"}\n   \n', encoding="utf-8")
    assert load_trace_jsonl(path) == [{"name": "café"}]
    assert load_trace_jsonl(str(path)) == [{"name": "café"}]


def test_load_line_iterable_variants():
    lines = ['{"a": 1}\n', "  \n", '{"b": 2}\n']
    expected = [{"a": 1}, {"b": 2}]
    assert load_trace_jsonl(lines) == expected
    assert load_trace_jsonl(tuple(lines)) == expected
    assert load_trace_jsonl(iter(lines)) == expected
    assert load_trace_jsonl(io.StringIO("".join(lines))) == expected


def test_load_strict_malformed_reports_physical_line_and_decoder_message():
    secret = '{"password": "hunter2"'
    lines = ["\n", '{"ok": true}\n', "   \n", secret + "\n"]
    with pytest.raises(ValueError) as excinfo:
        load_trace_jsonl(lines)
    message = str(excinfo.value)
    try:
        json.loads(secret)
    except json.JSONDecodeError as exc:
        decoder_message = exc.msg
    assert "line 4" in message
    assert decoder_message in message
    assert secret not in message
    assert "hunter2" not in message


@pytest.mark.parametrize(
    "payload",
    ["null", "true", "false", "0", "1.5", '"text"', "[]", "[1, 2]"],
)
def test_load_strict_rejects_every_non_object_json_type(payload):
    with pytest.raises(ValueError) as excinfo:
        load_trace_jsonl(["\n", payload])
    message = str(excinfo.value)
    assert "line 2" in message
    assert "object" in message
    if payload != "null":  # the kind label for null is also its JSON text
        assert payload not in message


def test_load_lenient_skips_malformed_and_non_objects():
    lines = [
        '{"a": 1}\n',
        "{bad\n",
        "[1, 2]\n",
        "null\n",
        '"text"\n',
        "true\n",
        "  \n",
        '{"b": 2}\n',
    ]
    assert load_trace_jsonl(lines, strict=False) == [{"a": 1}, {"b": 2}]


@pytest.mark.parametrize(
    "source",
    [None, 42, b'{"a": 1}', bytearray(b'{"a": 1}'), {"a": 1}],
)
def test_load_rejects_invalid_line_containers(source):
    with pytest.raises(TypeError):
        load_trace_jsonl(source)


@pytest.mark.parametrize("lines", [[b'{"a": 1}'], [1], [{"a": 1}], [None]])
def test_load_rejects_non_text_lines_even_when_lenient(lines):
    with pytest.raises(TypeError):
        load_trace_jsonl(lines, strict=False)


def test_load_missing_file_propagates(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_trace_jsonl(tmp_path / "missing.jsonl")


def test_load_invalid_utf8_propagates(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b'\xff{"a": 1}\n')
    with pytest.raises(UnicodeDecodeError):
        load_trace_jsonl(path)


def test_write_compact_recursive_sorted_keys_and_unicode(tmp_path):
    path = tmp_path / "out.jsonl"
    record = {"b": {"z": 1, "a": "café"}, "a": [3, {"d": 4, "c": "☃"}], "emoji": "⛄"}
    original = copy.deepcopy(record)
    assert write_trace_jsonl([record], path) == 1
    expected = '{"a":[3,{"c":"☃","d":4}],"b":{"a":"café","z":1},"emoji":"⛄"}\n'
    assert path.read_text(encoding="utf-8") == expected
    assert record == original


def test_write_trailing_newline_after_every_record(tmp_path):
    path = tmp_path / "out.jsonl"
    records = [{"i": 1}, {"i": 2}, {"i": 3}]
    assert write_trace_jsonl(records, path) == 3
    data = path.read_bytes()
    assert data == b'{"i":1}\n{"i":2}\n{"i":3}\n'
    assert data.count(b"\n") == 3


def test_write_empty_creates_or_truncates(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text("junk", encoding="utf-8")
    assert write_trace_jsonl([], path) == 0
    assert path.read_bytes() == b""

    other = tmp_path / "new.jsonl"
    assert write_trace_jsonl(iter([]), other) == 0
    assert other.read_bytes() == b""


def test_write_generator_input_and_count(tmp_path):
    path = tmp_path / "out.jsonl"

    def records():
        yield {"b": 1}
        yield {"a": 2}

    assert write_trace_jsonl(records(), path) == 2
    assert path.read_text(encoding="utf-8") == '{"b":1}\n{"a":2}\n'


def test_write_accepts_mapping_records(tmp_path):
    path = tmp_path / "out.jsonl"
    assert write_trace_jsonl([MappingProxyType({"b": 1, "a": 2})], path) == 1
    assert path.read_text(encoding="utf-8") == '{"a":2,"b":1}\n'


@pytest.mark.parametrize(
    "records",
    [{"a": 1}, "abc", b"abc", bytearray(b"abc"), memoryview(b"abc"), None, 5],
)
def test_write_rejects_bare_record_collections(records, tmp_path):
    with pytest.raises(TypeError):
        write_trace_jsonl(records, tmp_path / "out.jsonl")


@pytest.mark.parametrize("index,bad", [(1, [1]), (2, "x")])
def test_write_rejects_non_mapping_records_with_index(tmp_path, index, bad):
    records = [{"ok": 1}, {"ok": 2}, {"ok": 3}]
    records[index] = bad
    with pytest.raises(TypeError) as excinfo:
        write_trace_jsonl(records, tmp_path / "out.jsonl")
    assert f"index {index}" in str(excinfo.value)


def test_write_rejects_non_path_destination():
    with pytest.raises(TypeError):
        write_trace_jsonl([], b"out.jsonl")
    with pytest.raises(TypeError):
        write_trace_jsonl([], 123)


def test_write_does_not_create_parent_dirs(tmp_path):
    target = tmp_path / "missing" / "out.jsonl"
    with pytest.raises(FileNotFoundError):
        write_trace_jsonl([{"a": 1}], target)
    assert not target.parent.exists()


def test_write_load_round_trip(tmp_path):
    records = [
        {"netuid": 1, "status": "ok", "duration_ms": 1.5, "note": "héllo"},
        {"netuid": 2, "status": "error", "duration_ms": 0, "note": "☃"},
    ]
    path = tmp_path / "roundtrip.jsonl"
    assert write_trace_jsonl(records, path) == len(records)
    assert load_trace_jsonl(path) == records


def test_filter_no_filters_returns_new_shallow_list():
    records = [{"netuid": 1}, {"status": "ok"}]
    snapshot = copy.deepcopy(records)
    out = filter_traces(records)
    assert out == records
    assert out is not records
    assert all(a is b for a, b in zip(out, records))
    assert records == snapshot


def test_filter_accepts_generator_and_preserves_order():
    records = [{"i": 1}, {"i": 2}, {"i": 3}]
    out = filter_traces((record for record in records))
    assert [record["i"] for record in out] == [1, 2, 3]


def test_filter_netuid_exact_and_zero_active():
    records = [{"netuid": 0}, {"netuid": 1}, {"netuid": "1"}, {"netuid": None}, {}]
    assert filter_traces(records, netuid=0) == [{"netuid": 0}]
    assert filter_traces(records, netuid=1) == [{"netuid": 1}]
    assert filter_traces(records, netuid="1") == [{"netuid": "1"}]


def test_filter_status_exact_and_zero_active():
    records = [{"status": "ok"}, {"status": "error"}, {"status": 0}, {"status": None}, {}]
    assert filter_traces(records, status="ok") == [{"status": "ok"}]
    assert filter_traces(records, status=0) == [{"status": 0}]


def test_filter_min_duration_inclusive_and_zero_active():
    records = [
        {"id": "zero", "duration_ms": 0},
        {"id": "five", "duration_ms": 5},
        {"id": "five-float", "duration_ms": 5.0},
        {"id": "ten", "duration_ms": 10},
        {"id": "missing"},
        {"id": "none", "duration_ms": None},
    ]
    out = filter_traces(records, min_duration_ms=5)
    assert [record["id"] for record in out] == ["five", "five-float", "ten"]
    out = filter_traces(records, min_duration_ms=0)
    assert [record["id"] for record in out] == ["zero", "five", "five-float", "ten"]


def test_filter_combined_filters_are_anded():
    records = [
        {"netuid": 1, "status": "ok", "duration_ms": 10},
        {"netuid": 1, "status": "ok", "duration_ms": 4},
        {"netuid": 1, "status": "error", "duration_ms": 10},
        {"netuid": 2, "status": "ok", "duration_ms": 10},
        {"netuid": 1, "status": "ok"},
    ]
    out = filter_traces(records, netuid=1, status="ok", min_duration_ms=5)
    assert out == [{"netuid": 1, "status": "ok", "duration_ms": 10}]


@pytest.mark.parametrize(
    "duration",
    ["5", "5.0", True, False, None, float("nan"), float("inf"), float("-inf"), [5], {"ms": 5}],
)
def test_filter_excludes_invalid_durations(duration):
    records = [{"id": "bad", "duration_ms": duration}, {"id": "good", "duration_ms": 5}]
    assert filter_traces(records, min_duration_ms=0) == [{"id": "good", "duration_ms": 5}]


@pytest.mark.parametrize("threshold", ["5", b"5", True, False, [5], object()])
def test_filter_rejects_non_real_threshold(threshold):
    with pytest.raises(TypeError):
        filter_traces([], min_duration_ms=threshold)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf")])
def test_filter_rejects_non_finite_threshold(threshold):
    with pytest.raises(ValueError):
        filter_traces([], min_duration_ms=threshold)


def test_filter_none_threshold_disables_duration_filter():
    records = [{"duration_ms": "not-a-number"}]
    assert filter_traces(records, min_duration_ms=None) == records


@pytest.mark.parametrize("records", [{"netuid": 1}, "abc", b"abc", None, 5])
def test_filter_rejects_invalid_record_containers(records):
    with pytest.raises(TypeError):
        filter_traces(records)


def test_filter_rejects_non_mapping_items_with_index():
    with pytest.raises(TypeError) as excinfo:
        filter_traces([{"a": 1}, 7])
    assert "index 1" in str(excinfo.value)


def test_filter_missing_and_none_fields_fail_active_filters():
    records = [{}, {"netuid": None}, {"status": None}, {"duration_ms": None}]
    assert filter_traces(records, netuid=1) == []
    assert filter_traces(records, status="ok") == []
    assert filter_traces(records, min_duration_ms=0) == []


def test_filter_does_not_mutate_records():
    records = [{"netuid": 1, "status": "ok", "duration_ms": 5, "nested": {"x": 1}}]
    snapshot = copy.deepcopy(records)
    out = filter_traces(records, netuid=1, status="ok", min_duration_ms=5)
    assert out[0] is records[0]
    assert records == snapshot