import dataclasses
import json

import pytest

from subnet_replay.swarm_eval.trace_loader import LoadResult, TraceEvent, load_trace_jsonl


def _row(**overrides):
    base = {
        "event_id": "e1",
        "job_id": "j1",
        "miner_id": "m1",
        "phase": "quote",
        "timestamp_s": 1.5,
        "duration_s": 0.25,
        "status": "ok",
        "cost_usd": 0.01,
        "cost_known": True,
        "lease_ttl_s": 30,
    }
    base.update(overrides)
    return base


def _line(**overrides):
    return json.dumps(_row(**overrides))


def _load_one(**overrides):
    result = load_trace_jsonl(_line(**overrides))
    assert result.quarantined == ()
    assert len(result.events) == 1
    return result.events[0]


def _reason(line):
    result = load_trace_jsonl(line)
    assert result.events == ()
    assert len(result.quarantined) == 1
    assert result.quarantined[0][0] == 1
    return result.quarantined[0][1]


def test_valid_row_parses_to_trace_event():
    ev = _load_one()
    assert ev == TraceEvent("e1", "j1", "m1", "quote", 1.5, 0.25, "ok", 0.01, True, 30.0)
    assert isinstance(ev.lease_ttl_s, float)


def test_dataclasses_are_frozen():
    ev = _load_one()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.status = "x"
    result = load_trace_jsonl(_line())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.events = ()
    assert isinstance(result, LoadResult)


def test_empty_text_yields_empty_result():
    assert load_trace_jsonl("") == LoadResult(events=(), quarantined=())


def test_blank_and_whitespace_lines_skipped_and_line_numbers_are_physical():
    text = "\n   \n\t\n" + _line(event_id="a") + "\n\n" + "{bad\n" + _line(event_id="b")
    result = load_trace_jsonl(text)
    assert [e.event_id for e in result.events] == ["a", "b"]
    assert len(result.quarantined) == 1
    assert result.quarantined[0][0] == 6


def test_crlf_lines_parse():
    result = load_trace_jsonl(_line() + "\r\n" + _line(event_id="e2") + "\r\n")
    assert [e.event_id for e in result.events] == ["e1", "e2"]


def test_invalid_json_quarantined_without_aborting():
    text = _line(event_id="a") + "\nnot json\n" + _line(event_id="c")
    result = load_trace_jsonl(text)
    assert [e.event_id for e in result.events] == ["a", "c"]
    assert result.quarantined[0][0] == 2
    assert result.quarantined[0][1].startswith("invalid JSON")


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_json_non_finite_literals_rejected(literal):
    line = _line().replace('"duration_s": 0.25', f'"duration_s": {literal}')
    assert "invalid JSON constant" in _reason(line)


@pytest.mark.parametrize("payload", ["[1, 2]", '"text"', "3", "null", "true"])
def test_non_object_records_rejected(payload):
    assert _reason(payload) == "record must be a JSON object"


@pytest.mark.parametrize("field", [
    "event_id", "job_id", "miner_id", "phase", "timestamp_s", "duration_s",
    "status", "cost_usd", "cost_known", "lease_ttl_s",
])
def test_missing_required_field_rejected(field):
    row = _row()
    del row[field]
    assert _reason(json.dumps(row)) == f"missing required field {field!r}"


@pytest.mark.parametrize("field", ["event_id", "job_id", "miner_id", "phase", "status"])
@pytest.mark.parametrize("value", [None, 5, "", "   ", ["x"]])
def test_string_fields_must_be_non_empty_strings(field, value):
    assert _reason(_line(**{field: value})) == f"field {field!r} must be a non-empty string"


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
@pytest.mark.parametrize("value", [True, False, "1.0", [1], {}])
def test_bool_and_non_numeric_values_rejected(field, value):
    if field in ("cost_usd", "lease_ttl_s") and value is None:
        pytest.skip("None is allowed")
    assert _reason(_line(**{field: value})) == f"field {field!r} must be a finite non-negative number"


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
def test_negative_numbers_rejected(field):
    assert _reason(_line(**{field: -0.5})) == f"field {field!r} must be a finite non-negative number"


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s"])
def test_huge_integer_overflow_rejected(field):
    line = _line().replace(f'"{field}": ', f'"{field}": 1' + "0" * 400 + " , \"_x\": ")
    result = load_trace_jsonl(line)
    assert result.events == ()
    assert result.quarantined[0][1] == f"field {field!r} must be a finite non-negative number"


def test_zero_values_are_allowed():
    ev = _load_one(timestamp_s=0, duration_s=0, cost_usd=0, lease_ttl_s=0)
    assert (ev.timestamp_s, ev.duration_s, ev.cost_usd, ev.lease_ttl_s) == (0.0, 0.0, 0.0, 0.0)
    assert ev.cost_known is True


def test_cost_known_must_be_boolean():
    assert _reason(_line(cost_known="yes")) == "field 'cost_known' must be a boolean"
    assert _reason(_line(cost_known=None)) == "field 'cost_known' must be a boolean"


def test_cost_known_false_forces_cost_usd_none():
    ev = _load_one(cost_known=False, cost_usd=2.5)
    assert ev.cost_known is False
    assert ev.cost_usd is None


def test_cost_usd_none_forces_cost_known_false():
    ev = _load_one(cost_known=True, cost_usd=None)
    assert ev.cost_usd is None
    assert ev.cost_known is False


def test_cost_unknown_with_null_cost_stays_unknown():
    ev = _load_one(cost_known=False, cost_usd=None)
    assert (ev.cost_usd, ev.cost_known) == (None, False)


def test_lease_ttl_null_allowed():
    assert _load_one(lease_ttl_s=None).lease_ttl_s is None


def test_trace_event_post_init_enforces_cost_honesty():
    ev = TraceEvent("e", "j", "m", "p", 0.0, 0.0, "ok", 1.0, False)
    assert ev.cost_usd is None
    ev2 = TraceEvent("e", "j", "m", "p", 0.0, 0.0, "ok", None, True)
    assert ev2.cost_known is False


def test_mixed_trace_keeps_order_and_quarantines_bad_rows():
    lines = [
        _line(event_id="a"),
        _line(event_id="b", duration_s=-1),
        "",
        _line(event_id="c", cost_known=False, cost_usd=3),
        "{",
        _line(event_id="d", status=""),
    ]
    result = load_trace_jsonl("\n".join(lines))
    assert [e.event_id for e in result.events] == ["a", "c"]
    assert result.events[1].cost_usd is None
    assert [n for n, _ in result.quarantined] == [2, 5, 6]


def test_load_is_deterministic():
    text = _line(event_id="a") + "\nbad\n" + _line(event_id="b")
    assert load_trace_jsonl(text) == load_trace_jsonl(text)
