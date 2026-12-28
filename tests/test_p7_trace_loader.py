import dataclasses
import json

import pytest

from subnet_replay.swarm_eval import LoadResult, TraceEvent, load_trace_jsonl


def _row(**overrides):
    base = {
        "event_id": "e1",
        "job_id": "j1",
        "miner_id": "m1",
        "phase": "quote",
        "timestamp_s": 1.5,
        "duration_s": 0.25,
        "status": "ok",
        "cost_usd": 0.5,
        "cost_known": True,
        "lease_ttl_s": 30.0,
    }
    base.update(overrides)
    return base


def _line(**overrides):
    return json.dumps(_row(**overrides))


GOOD = _line()


def _load(*lines):
    return load_trace_jsonl("\n".join(lines))


def test_valid_row_parses_to_exact_event():
    result = load_trace_jsonl(GOOD + "\n")
    assert result == LoadResult(
        events=(
            TraceEvent(
                event_id="e1",
                job_id="j1",
                miner_id="m1",
                phase="quote",
                timestamp_s=1.5,
                duration_s=0.25,
                status="ok",
                cost_usd=0.5,
                cost_known=True,
                lease_ttl_s=30.0,
            ),
        ),
        quarantined=(),
    )


def test_empty_text_gives_empty_result():
    assert load_trace_jsonl("") == LoadResult(events=(), quarantined=())


def test_blank_and_whitespace_lines_are_skipped_but_counted():
    result = _load("", "   \t ", GOOD, "  ")
    assert len(result.events) == 1
    assert result.quarantined == ()


def test_bad_line_number_counts_blank_lines():
    result = _load("", GOOD, "{bad", GOOD)
    assert [e.event_id for e in result.events] == ["e1", "e1"]
    assert result.quarantined == ((3, "invalid JSON: Expecting property name enclosed in double quotes"),)


def test_good_rows_survive_around_bad_rows():
    result = _load(GOOD, "not json", GOOD)
    assert len(result.events) == 2
    assert result.quarantined[0][0] == 2


def test_non_object_json_is_quarantined():
    result = _load("[1, 2]", "3", '"x"', "null")
    assert result.events == ()
    assert [n for n, _ in result.quarantined] == [1, 2, 3, 4]
    assert all(reason == "expected JSON object" for _, reason in result.quarantined)


@pytest.mark.parametrize(
    "field",
    ["event_id", "job_id", "miner_id", "phase", "timestamp_s", "duration_s", "status", "cost_usd", "cost_known", "lease_ttl_s"],
)
def test_each_missing_required_field_is_quarantined(field):
    row = _row()
    del row[field]
    result = _load(json.dumps(row), GOOD)
    assert result.quarantined == ((1, f"missing required field {field}"),)
    assert len(result.events) == 1
    assert result.events[0].event_id == "e1"


@pytest.mark.parametrize("field", ["event_id", "job_id", "miner_id", "phase", "status"])
def test_empty_or_non_string_identifier_is_quarantined(field):
    for bad in ("", "   ", 7, None, ["x"]):
        result = _load(_line(**{field: bad}), GOOD)
        assert len(result.quarantined) == 1, bad
        assert result.quarantined[0][0] == 1
        assert result.quarantined[0][1] == f"{field} must be a non-empty string"
        assert len(result.events) == 1


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s"])
def test_timestamp_and_duration_reject_bool_null_string_negative(field):
    cases = [(True, "must be a number"), (False, "must be a number"), (None, "must be a number"),
             ("1.0", "must be a number"), (-0.1, "must be non-negative")]
    for bad, reason in cases:
        result = _load(_line(**{field: bad}), GOOD)
        assert result.quarantined == ((1, f"{field} {reason}"),)
        assert len(result.events) == 1


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s"])
def test_zero_timestamp_and_duration_are_accepted(field):
    result = _load(_line(**{field: 0}))
    assert result.quarantined == ()
    assert getattr(result.events[0], field) == 0.0


def test_nan_and_infinity_literals_are_quarantined():
    for literal in ("NaN", "Infinity", "-Infinity"):
        line = GOOD.replace('"duration_s": 0.25', f'"duration_s": {literal}')
        result = _load(line, GOOD)
        assert len(result.quarantined) == 1
        assert result.quarantined[0][0] == 1
        assert "non-finite constant" in result.quarantined[0][1]
        assert len(result.events) == 1


def test_nan_and_infinity_in_cost_and_lease_are_quarantined():
    for field, literal in [("cost_usd", "NaN"), ("cost_usd", "Infinity"), ("lease_ttl_s", "-Infinity")]:
        line = _line().replace(f'"{field}": ' + ("0.5" if field == "cost_usd" else "30.0"), f'"{field}": {literal}')
        result = _load(line, GOOD)
        assert len(result.quarantined) == 1, field
        assert result.quarantined[0][0] == 1
        assert "non-finite constant" in result.quarantined[0][1]
        assert len(result.events) == 1


def test_float_literal_overflowing_to_infinity_is_quarantined():
    line = GOOD.replace('"timestamp_s": 1.5', '"timestamp_s": 1e400')
    result = _load(line, GOOD)
    assert result.quarantined == ((1, "timestamp_s must be finite"),)
    assert len(result.events) == 1


def test_huge_integer_is_quarantined_without_crash():
    huge = "1" + "0" * 400
    line = GOOD.replace('"timestamp_s": 1.5', f'"timestamp_s": {huge}')
    result = _load(line, GOOD)
    assert result.quarantined == ((1, "timestamp_s is too large to be finite"),)
    assert len(result.events) == 1


def test_huge_integer_cost_is_quarantined_without_crash():
    line = _line(cost_usd=10**400)
    result = _load(line, GOOD)
    assert result.quarantined == ((1, "cost_usd is too large to be finite"),)
    assert len(result.events) == 1


def test_deep_nesting_is_quarantined_without_crash():
    deep = "[" * 100000 + "]" * 100000
    result = _load(deep, GOOD)
    assert result.quarantined == ((1, "JSON nesting is too deep"),)
    assert len(result.events) == 1


def test_deep_nesting_inside_object_is_quarantined():
    deep = "[" * 100000 + "]" * 100000
    line = '{"event_id": "x", "extra": ' + deep + "}"
    result = _load(line, GOOD)
    assert len(result.quarantined) == 1
    assert result.quarantined[0][0] == 1
    assert len(result.events) == 1


def test_cost_usd_bool_negative_and_nan_are_quarantined():
    for bad, reason in [(True, "cost_usd must be a number"), (-1.0, "cost_usd must be non-negative"),
                        ("0.5", "cost_usd must be a number")]:
        result = _load(_line(cost_usd=bad, cost_known=True), GOOD)
        assert result.quarantined == ((1, reason),)


def test_lease_ttl_bool_and_negative_are_quarantined():
    for bad, reason in [(False, "lease_ttl_s must be a number"), (-5, "lease_ttl_s must be non-negative")]:
        result = _load(_line(lease_ttl_s=bad), GOOD)
        assert result.quarantined == ((1, reason),)


def test_lease_ttl_null_is_allowed():
    result = _load(_line(lease_ttl_s=None))
    assert result.events[0].lease_ttl_s is None
    assert result.quarantined == ()


def test_cost_known_must_be_boolean():
    for bad in (1, 0, "true", None):
        result = _load(_line(cost_known=bad), GOOD)
        assert result.quarantined == ((1, "cost_known must be a boolean"),)


def test_cost_known_false_forces_cost_usd_none():
    result = _load(_line(cost_known=False, cost_usd=2.0))
    event = result.events[0]
    assert event.cost_known is False
    assert event.cost_usd is None


def test_cost_usd_null_forces_cost_known_false():
    result = _load(_line(cost_known=True, cost_usd=None))
    event = result.events[0]
    assert event.cost_known is False
    assert event.cost_usd is None


def test_cost_known_false_and_cost_null_stays_consistent():
    result = _load(_line(cost_known=False, cost_usd=None))
    event = result.events[0]
    assert event.cost_known is False
    assert event.cost_usd is None


def test_known_cost_is_preserved_exactly():
    result = _load(_line(cost_known=True, cost_usd=0))
    event = result.events[0]
    assert event.cost_known is True
    assert event.cost_usd == 0.0


def test_integer_numbers_are_converted_to_float():
    result = _load(_line(timestamp_s=3, duration_s=2, cost_usd=1, lease_ttl_s=10))
    event = result.events[0]
    assert event.timestamp_s == 3.0 and isinstance(event.timestamp_s, float)
    assert event.duration_s == 2.0 and isinstance(event.duration_s, float)
    assert event.cost_usd == 1.0 and isinstance(event.cost_usd, float)
    assert event.lease_ttl_s == 10.0 and isinstance(event.lease_ttl_s, float)


def test_event_is_frozen():
    event = load_trace_jsonl(GOOD).events[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.status = "bad"


def test_text_must_be_str():
    with pytest.raises(TypeError):
        load_trace_jsonl(None)


def test_quarantine_order_matches_line_numbers():
    result = _load("x", GOOD, "{}", GOOD, "[]")
    assert [n for n, _ in result.quarantined] == [1, 3, 5]
    assert len(result.events) == 2
