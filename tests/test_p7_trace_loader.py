"""Deterministic unit tests for the P7-01 swarm eval trace loader."""
from __future__ import annotations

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
    }
    base.update(overrides)
    return base


def _line(row) -> str:
    return json.dumps(row)


def _one(row) -> TraceEvent:
    result = load_trace_jsonl(_line(row))
    assert result.quarantined == ()
    assert len(result.events) == 1
    return result.events[0]


def _quarantine_reason(row_text: str) -> str:
    result = load_trace_jsonl(row_text)
    assert result.events == ()
    assert len(result.quarantined) == 1
    assert result.quarantined[0][0] == 1
    return result.quarantined[0][1]


# --- C1: public surface ---------------------------------------------------

def test_trace_event_is_frozen_dataclass_with_expected_fields():
    names = [f.name for f in dataclasses.fields(TraceEvent)]
    assert names == [
        "event_id", "job_id", "miner_id", "phase", "timestamp_s", "duration_s",
        "status", "cost_usd", "cost_known", "lease_ttl_s",
    ]
    event = _one(_row())
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.phase = "other"  # type: ignore[misc]


def test_load_result_is_frozen_dataclass_with_tuples():
    result = load_trace_jsonl(_line(_row()))
    assert isinstance(result, LoadResult)
    assert isinstance(result.events, tuple)
    assert isinstance(result.quarantined, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.events = ()  # type: ignore[misc]


def test_valid_row_maps_all_fields():
    event = _one(_row(lease_ttl_s=30))
    assert event == TraceEvent(
        event_id="e1", job_id="j1", miner_id="m1", phase="quote",
        timestamp_s=1.5, duration_s=0.25, status="ok",
        cost_usd=0.01, cost_known=True, lease_ttl_s=30.0,
    )
    assert isinstance(event.timestamp_s, float)
    assert isinstance(event.lease_ttl_s, float)


def test_non_str_text_raises_type_error():
    with pytest.raises(TypeError):
        load_trace_jsonl(b"{}")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        load_trace_jsonl(None)  # type: ignore[arg-type]


def test_empty_and_blank_input_yields_nothing():
    assert load_trace_jsonl("") == LoadResult(events=(), quarantined=())
    assert load_trace_jsonl("  \n\t\n\r\n   ") == LoadResult(events=(), quarantined=())


def test_blank_lines_are_skipped_but_still_counted_for_line_numbers():
    text = "\n   \n" + _line(_row()) + "\n\n" + "not json"
    result = load_trace_jsonl(text)
    assert len(result.events) == 1
    assert result.quarantined == ((5, result.quarantined[0][1]),)


def test_crlf_line_endings_are_accepted():
    text = _line(_row()) + "\r\n" + _line(_row(event_id="e2")) + "\r\n"
    result = load_trace_jsonl(text)
    assert [e.event_id for e in result.events] == ["e1", "e2"]
    assert result.quarantined == ()


# --- C2: required fields --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["event_id", "job_id", "miner_id", "phase", "timestamp_s",
     "duration_s", "status", "cost_usd", "cost_known"],
)
def test_each_required_field_is_required(field):
    row = _row()
    del row[field]
    assert "missing required field" in _quarantine_reason(_line(row))


@pytest.mark.parametrize("field", ["event_id", "job_id", "miner_id", "phase", "status"])
def test_required_string_must_be_string(field):
    assert "must be a string" in _quarantine_reason(_line(_row(**{field: 7})))


@pytest.mark.parametrize("field", ["event_id", "job_id", "miner_id", "phase", "status"])
def test_required_string_must_not_be_empty(field):
    assert "non-empty" in _quarantine_reason(_line(_row(**{field: "   "})))


@pytest.mark.parametrize("field", ["event_id", "job_id", "miner_id", "phase", "status"])
def test_required_string_null_is_rejected(field):
    assert "must be a string" in _quarantine_reason(_line(_row(**{field: None})))


def test_lease_ttl_is_optional_and_defaults_to_none():
    row = _row()
    assert "lease_ttl_s" not in row
    assert _one(row).lease_ttl_s is None


def test_lease_ttl_null_is_none():
    assert _one(_row(lease_ttl_s=None)).lease_ttl_s is None


def test_lease_ttl_zero_is_allowed():
    assert _one(_row(lease_ttl_s=0)).lease_ttl_s == 0.0


def test_lease_ttl_negative_is_quarantined():
    assert "non-negative" in _quarantine_reason(_line(_row(lease_ttl_s=-1)))


def test_lease_ttl_bool_is_quarantined():
    assert "lease_ttl_s must be a number" in _quarantine_reason(_line(_row(lease_ttl_s=True)))


def test_lease_ttl_nan_is_quarantined():
    text = _line(_row()).replace("}", ', "lease_ttl_s": NaN}')
    assert "invalid JSON" in _quarantine_reason(text)


def test_integers_are_accepted_as_numbers_and_converted_to_float():
    event = _one(_row(timestamp_s=3, duration_s=0, cost_usd=2))
    assert event.timestamp_s == 3.0 and isinstance(event.timestamp_s, float)
    assert event.duration_s == 0.0
    assert event.cost_usd == 2.0 and isinstance(event.cost_usd, float)


def test_huge_integer_is_quarantined_not_raised():
    reason = _quarantine_reason(_line(_row(timestamp_s=10 ** 400)))
    assert "timestamp_s" in reason


def test_huge_float_literal_is_quarantined_not_raised():
    text = _line(_row()).replace('"duration_s": 0.25', '"duration_s": 1e999')
    assert "duration_s must be finite" in _quarantine_reason(text)


def test_deeply_nested_json_is_quarantined_not_raised():
    text = "[" * 100000
    reason = _quarantine_reason(text)
    assert reason.startswith("invalid JSON")


# --- C2: bool / NaN / Inf / negative / type rejection --------------------

@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd"])
def test_bool_is_not_a_number(field):
    assert f"{field} must be a number" in _quarantine_reason(_line(_row(**{field: True})))
    assert f"{field} must be a number" in _quarantine_reason(_line(_row(**{field: False})))


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd"])
def test_numeric_string_is_not_a_number(field):
    assert f"{field} must be a number" in _quarantine_reason(_line(_row(**{field: "1.0"})))


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd"])
def test_list_is_not_a_number(field):
    assert f"{field} must be a number" in _quarantine_reason(_line(_row(**{field: [1]})))


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd"])
def test_nan_literal_is_rejected(field):
    text = _line(_row()).replace(f'"{field}": ', f'"{field}": NaN, "_x": ')
    assert "invalid JSON" in _quarantine_reason(text)


@pytest.mark.parametrize("token", ["Infinity", "-Infinity"])
def test_infinity_literal_is_rejected(token):
    text = _line(_row()).replace('"duration_s": 0.25', f'"duration_s": {token}')
    assert "invalid JSON" in _quarantine_reason(text)


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd"])
def test_negative_value_is_rejected(field):
    assert "must be non-negative" in _quarantine_reason(_line(_row(**{field: -0.5})))


def test_negative_zero_is_accepted_as_zero():
    assert _one(_row(duration_s=-0.0)).duration_s == 0.0


def test_negative_cost_is_rejected_even_when_cost_unknown():
    reason = _quarantine_reason(_line(_row(cost_usd=-1, cost_known=False)))
    assert "cost_usd must be non-negative" in reason


def test_cost_known_must_be_bool_not_int():
    assert "cost_known must be a boolean" in _quarantine_reason(_line(_row(cost_known=1)))
    assert "cost_known must be a boolean" in _quarantine_reason(_line(_row(cost_known="true")))


def test_row_that_is_not_an_object_is_quarantined():
    assert _quarantine_reason("[1, 2]") == "row must be a JSON object"
    assert _quarantine_reason("42") == "row must be a JSON object"
    assert _quarantine_reason('"text"') == "row must be a JSON object"


def test_duplicate_keys_are_rejected():
    text = '{"event_id": "a", "event_id": "b"}'
    assert "duplicate key 'event_id'" in _quarantine_reason(text)


# --- C2: Cost Honesty -----------------------------------------------------

def test_cost_known_false_forces_cost_usd_none():
    event = _one(_row(cost_usd=5.0, cost_known=False))
    assert event.cost_usd is None
    assert event.cost_known is False


def test_cost_known_false_with_null_cost_stays_none():
    event = _one(_row(cost_usd=None, cost_known=False))
    assert event.cost_usd is None and event.cost_known is False


def test_cost_usd_none_forces_cost_known_false():
    event = _one(_row(cost_usd=None, cost_known=True))
    assert event.cost_usd is None
    assert event.cost_known is False


def test_known_cost_is_preserved():
    event = _one(_row(cost_usd=0.5, cost_known=True))
    assert event.cost_usd == 0.5
    assert event.cost_known is True


def test_zero_known_cost_is_not_treated_as_missing():
    event = _one(_row(cost_usd=0, cost_known=True))
    assert event.cost_usd == 0.0
    assert event.cost_known is True


# --- C3: quarantine without aborting ------------------------------------

def test_malformed_lines_are_quarantined_with_line_numbers_and_valid_rows_kept():
    lines = [
        _line(_row(event_id="a")),
        "{not json",
        _line(_row(event_id="b", timestamp_s=-1)),
        "",
        _line(_row(event_id="c")),
        "[]",
    ]
    result = load_trace_jsonl("\n".join(lines))
    assert [e.event_id for e in result.events] == ["a", "c"]
    assert [n for n, _ in result.quarantined] == [2, 3, 6]
    assert result.quarantined[1][1] == "timestamp_s must be non-negative"
    assert result.quarantined[2][1] == "row must be a JSON object"
    assert result.quarantined[0][1].startswith("invalid JSON")


def test_line_numbers_are_one_based():
    result = load_trace_jsonl("{bad")
    assert result.quarantined[0][0] == 1


def test_every_bad_line_is_reported_none_dropped():
    bad = ["{", "null", "NaN", '{"event_id": 1}']
    result = load_trace_jsonl("\n".join(bad))
    assert [n for n, _ in result.quarantined] == [1, 2, 3, 4]
    assert result.events == ()


def test_quarantine_reason_is_nonempty_string():
    result = load_trace_jsonl("{bad\n" + _line(_row(duration_s=True)))
    for line_no, reason in result.quarantined:
        assert isinstance(line_no, int)
        assert isinstance(reason, str) and reason


def test_partial_row_with_lone_surrogate_is_quarantined_not_raised():
    # Lone surrogates are valid Python str content but not valid UTF-8.
    text = '{"event_id": "\ud800"}'
    result = load_trace_jsonl(text)
    assert result.events == ()
    assert result.quarantined[0][0] == 1


def test_loader_is_deterministic():
    text = "\n".join([_line(_row(event_id="a")), "{bad", _line(_row(cost_usd=None))])
    assert load_trace_jsonl(text) == load_trace_jsonl(text)
