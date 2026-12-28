import dataclasses
import json

import pytest

from subnet_replay.swarm_eval import LoadResult, TraceEvent, load_trace_jsonl


def _row(**overrides):
    row = {
        "event_id": "e1",
        "job_id": "j1",
        "miner_id": "m1",
        "phase": "execute",
        "timestamp_s": 10.0,
        "duration_s": 2.5,
        "status": "ok",
        "cost_usd": 0.25,
        "cost_known": True,
    }
    row.update(overrides)
    return row


def _line(**overrides):
    return json.dumps(_row(**overrides))


def _without(key):
    row = _row()
    del row[key]
    return json.dumps(row)


def _single_reason(line):
    result = load_trace_jsonl(line)
    assert result.events == ()
    assert len(result.quarantined) == 1
    line_no, reason = result.quarantined[0]
    assert line_no == 1
    return reason


def test_valid_line_builds_event():
    result = load_trace_jsonl(_line(lease_ttl_s=30))
    assert result == LoadResult(
        events=(
            TraceEvent(
                event_id="e1",
                job_id="j1",
                miner_id="m1",
                phase="execute",
                timestamp_s=10.0,
                duration_s=2.5,
                status="ok",
                cost_usd=0.25,
                cost_known=True,
                lease_ttl_s=30.0,
            ),
        ),
        quarantined=(),
    )
    assert isinstance(result.events[0].lease_ttl_s, float)


def test_integers_are_coerced_to_float():
    event = load_trace_jsonl(_line(timestamp_s=5, duration_s=0, cost_usd=1)).events[0]
    assert (event.timestamp_s, event.duration_s, event.cost_usd) == (5.0, 0.0, 1.0)
    assert all(isinstance(v, float) for v in (event.timestamp_s, event.duration_s, event.cost_usd))


def test_lease_ttl_defaults_to_none():
    assert load_trace_jsonl(_line()).events[0].lease_ttl_s is None
    assert load_trace_jsonl(_line(lease_ttl_s=None)).events[0].lease_ttl_s is None


def test_dataclasses_are_frozen():
    result = load_trace_jsonl(_line())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.events[0].status = "failed"
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.events = ()


def test_empty_and_blank_input():
    assert load_trace_jsonl("") == LoadResult(events=(), quarantined=())
    assert load_trace_jsonl("\n  \n\t\r\n") == LoadResult(events=(), quarantined=())


def test_blank_lines_skipped_but_line_numbers_preserved():
    text = "\n".join(["", _line(event_id="a"), "   ", "{bad", "", _line(event_id="b")])
    result = load_trace_jsonl(text)
    assert [e.event_id for e in result.events] == ["a", "b"]
    assert [line_no for line_no, _ in result.quarantined] == [4]
    assert result.quarantined[0][1].startswith("invalid JSON")


def test_crlf_line_endings():
    text = _line(event_id="a") + "\r\n" + _line(event_id="b") + "\r\n"
    result = load_trace_jsonl(text)
    assert [e.event_id for e in result.events] == ["a", "b"]
    assert result.quarantined == ()


def test_malformed_rows_do_not_abort_valid_rows():
    lines = [
        _line(event_id="a"),
        "not json",
        "[1, 2, 3]",
        _line(event_id="b", duration_s=-1),
        _line(event_id="c"),
    ]
    result = load_trace_jsonl("\n".join(lines))
    assert [e.event_id for e in result.events] == ["a", "c"]
    assert [line_no for line_no, _ in result.quarantined] == [2, 3, 4]
    assert all(isinstance(reason, str) and reason for _, reason in result.quarantined)


@pytest.mark.parametrize("payload", ["null", '"text"', "42", "[]", "true"])
def test_non_object_json_is_quarantined(payload):
    assert _single_reason(payload) == "expected a JSON object"


@pytest.mark.parametrize("key", ["event_id", "job_id", "miner_id", "phase", "status"])
def test_missing_required_string(key):
    assert _single_reason(_without(key)) == f"missing required field {key!r}"


@pytest.mark.parametrize("key", ["event_id", "job_id", "miner_id", "phase", "status"])
@pytest.mark.parametrize("value", ["", "   ", None, 7, True, ["x"]])
def test_invalid_required_string(key, value):
    reason = _single_reason(_line(**{key: value}))
    assert reason == f"field {key!r} must be a non-empty string"


@pytest.mark.parametrize("key", ["timestamp_s", "duration_s"])
def test_missing_required_number(key):
    assert _single_reason(_without(key)) == f"missing required field {key!r}"


@pytest.mark.parametrize("key", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
@pytest.mark.parametrize("value", [True, False, "1.0", [1], {"v": 1}])
def test_non_numbers_rejected(key, value):
    assert _single_reason(_line(**{key: value})) == f"field {key!r} must be a number"


@pytest.mark.parametrize("key", ["timestamp_s", "duration_s"])
def test_null_required_number_rejected(key):
    assert _single_reason(_line(**{key: None})) == f"field {key!r} must be a number"


@pytest.mark.parametrize("key", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
def test_negative_numbers_rejected(key):
    assert _single_reason(_line(**{key: -0.5})) == f"field {key!r} must be non-negative"


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("key", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
def test_non_finite_literals_rejected(token, key):
    line = _line(**{key: 0}).replace(f'"{key}": 0', f'"{key}": {token}')
    assert token in line
    assert _single_reason(line) == f"non-finite number {token}"


def test_overflowing_numbers_rejected():
    assert _single_reason(_line(duration_s=1).replace('"duration_s": 1', '"duration_s": 1e400')) == (
        "field 'duration_s' must be finite"
    )
    huge_int = "9" * 400
    line = _line(cost_usd=1).replace('"cost_usd": 1', f'"cost_usd": {huge_int}')
    assert _single_reason(line) == "field 'cost_usd' must be finite"


def test_negative_zero_is_accepted():
    event = load_trace_jsonl(_line(duration_s=-0.0)).events[0]
    assert event.duration_s == 0.0


def test_cost_unknown_forces_cost_none():
    event = load_trace_jsonl(_line(cost_usd=3.5, cost_known=False)).events[0]
    assert event.cost_known is False
    assert event.cost_usd is None


def test_null_cost_forces_cost_unknown():
    event = load_trace_jsonl(_line(cost_usd=None, cost_known=True)).events[0]
    assert event.cost_known is False
    assert event.cost_usd is None


def test_missing_cost_fields_mean_unknown():
    row = _row()
    del row["cost_usd"]
    del row["cost_known"]
    event = load_trace_jsonl(json.dumps(row)).events[0]
    assert (event.cost_usd, event.cost_known) == (None, False)


def test_missing_cost_known_inferred_from_cost():
    row = _row(cost_usd=0.0)
    del row["cost_known"]
    event = load_trace_jsonl(json.dumps(row)).events[0]
    assert (event.cost_usd, event.cost_known) == (0.0, True)


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_cost_known_must_be_boolean(value):
    assert _single_reason(_line(cost_known=value)) == "field 'cost_known' must be a boolean"


def test_invalid_cost_still_rejected_when_cost_unknown():
    reason = _single_reason(_line(cost_usd=-1, cost_known=False))
    assert reason == "field 'cost_usd' must be non-negative"


def test_extra_fields_are_ignored():
    event = load_trace_jsonl(_line(extra={"nested": [1, 2]})).events[0]
    assert event.event_id == "e1"


def test_non_str_input_raises_type_error():
    with pytest.raises(TypeError):
        load_trace_jsonl(b"{}")


def test_loading_is_deterministic():
    text = "\n".join([_line(event_id=str(i), timestamp_s=i) for i in range(5)] + ["oops"])
    assert load_trace_jsonl(text) == load_trace_jsonl(text)
