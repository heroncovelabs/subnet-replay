"""P7-10 fault-injection and edge-case regression suite for the swarm eval replay.

Covers corrupt JSONL fragments, boolean-as-number injection, NaN/Inf tokens,
Cost Honesty (unknown cost leakage, zero-cost known jobs), out-of-order
timestamps with tie-breaking, a deterministic 5,000-event replay, and the CLI
failure exit codes (0 pass, 2 gate fail, 1 I/O or usage error).
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from subnet_replay.swarm_eval import cli
from subnet_replay.swarm_eval.clock_engine import order_replay_events
from subnet_replay.swarm_eval.cost_ledger import summarize_costs
from subnet_replay.swarm_eval.pipeline import PipelineConfig, run_swarm_eval
from subnet_replay.swarm_eval.reporting import render_json_report
from subnet_replay.swarm_eval.trace_loader import load_trace_jsonl

SRC_DIR = str(Path(cli.__file__).resolve().parents[2])


def _row(**overrides):
    base = {
        "event_id": "e1",
        "job_id": "j1",
        "miner_id": "m1",
        "phase": "deliver",
        "timestamp_s": 1.0,
        "duration_s": 10.0,
        "status": "accepted",
        "cost_usd": 0.5,
        "cost_known": True,
    }
    base.update(overrides)
    return base


def _text(*rows):
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def _raw_row(**overrides):
    """Return a row as JSON text, so that tokens like NaN can be injected."""
    fields = {
        "event_id": '"e1"',
        "job_id": '"j1"',
        "miner_id": '"m1"',
        "phase": '"deliver"',
        "timestamp_s": "1.0",
        "duration_s": "10.0",
        "status": '"accepted"',
        "cost_usd": "0.5",
        "cost_known": "true",
    }
    fields.update(overrides)
    body = ", ".join(f'"{k}": {v}' for k, v in fields.items())
    return "{" + body + "}"


def _write(tmp_path, text, name="trace.jsonl"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _subprocess_env():
    return {"PYTHONPATH": SRC_DIR, "PYTHONDONTWRITEBYTECODE": "1"}


# --- corrupt JSONL fragments -------------------------------------------------

def test_truncated_json_line_is_quarantined_not_raised():
    result = load_trace_jsonl(_text(_row()) + '{"event_id": "e2", "job_id"')
    assert len(result.events) == 1
    assert [line for line, _ in result.quarantined] == [2]
    assert result.quarantined[0][1].startswith("invalid JSON")


def test_non_json_garbage_line_is_quarantined():
    result = load_trace_jsonl("this is not json\n" + _text(_row()))
    assert [line for line, _ in result.quarantined] == [1]
    assert len(result.events) == 1


def test_json_array_row_is_quarantined_as_non_object():
    result = load_trace_jsonl("[1, 2, 3]\n")
    assert result.events == ()
    assert result.quarantined == ((1, "row must be a JSON object"),)


def test_json_scalar_rows_are_quarantined_as_non_object():
    result = load_trace_jsonl('42\n"text"\nnull\ntrue\n')
    assert result.events == ()
    assert [line for line, _ in result.quarantined] == [1, 2, 3, 4]
    assert all(reason == "row must be a JSON object" for _, reason in result.quarantined)


def test_duplicate_key_in_row_is_quarantined():
    line = _raw_row().replace('"status": "accepted"', '"status": "accepted", "status": "failed"')
    result = load_trace_jsonl(line + "\n")
    assert result.events == ()
    assert result.quarantined[0][0] == 1
    assert "duplicate key" in result.quarantined[0][1]


def test_missing_required_field_is_quarantined():
    row = _row()
    del row["job_id"]
    result = load_trace_jsonl(json.dumps(row))
    assert result.events == ()
    assert result.quarantined == ((1, "missing required field job_id"),)


def test_list_where_string_expected_is_quarantined_without_type_error():
    # An unhashable list in a string field must be rejected cleanly.
    result = load_trace_jsonl(json.dumps(_row(event_id=["e1", ["nested"]])))
    assert result.events == ()
    assert result.quarantined == ((1, "event_id must be a string"),)


def test_object_where_number_expected_is_quarantined():
    result = load_trace_jsonl(json.dumps(_row(duration_s={"value": 1})))
    assert result.events == ()
    assert result.quarantined == ((1, "duration_s must be a number"),)


def test_blank_and_whitespace_lines_are_skipped_but_keep_line_numbers():
    text = "\n   \n" + _text(_row()) + "\t\n" + "bad\n"
    result = load_trace_jsonl(text)
    assert len(result.events) == 1
    assert [line for line, _ in result.quarantined] == [5]


def test_deeply_nested_json_is_quarantined_not_raised():
    result = load_trace_jsonl("[" * 100_000 + "]" * 100_000 + "\n")
    assert result.events == ()
    assert len(result.quarantined) == 1
    assert result.quarantined[0][0] == 1


def test_one_corrupt_line_does_not_drop_neighbouring_good_lines():
    text = _text(_row(event_id="a")) + "{{{{\n" + _text(_row(event_id="b", timestamp_s=2.0))
    result = load_trace_jsonl(text)
    assert [e.event_id for e in result.events] == ["a", "b"]
    assert [line for line, _ in result.quarantined] == [2]


def test_non_string_input_to_loader_raises_type_error():
    with pytest.raises(TypeError):
        load_trace_jsonl(b"{}")  # type: ignore[arg-type]


# --- boolean-as-number injection ---------------------------------------------

def test_boolean_true_cost_usd_is_rejected_not_read_as_one():
    result = load_trace_jsonl(json.dumps(_row(cost_usd=True)))
    assert result.events == ()
    assert result.quarantined == ((1, "cost_usd must be a number"),)


def test_boolean_false_duration_is_rejected_not_read_as_zero():
    result = load_trace_jsonl(json.dumps(_row(duration_s=False)))
    assert result.events == ()
    assert result.quarantined == ((1, "duration_s must be a number"),)


def test_boolean_timestamp_is_rejected():
    result = load_trace_jsonl(json.dumps(_row(timestamp_s=True)))
    assert result.events == ()
    assert result.quarantined == ((1, "timestamp_s must be a number"),)


def test_boolean_lease_ttl_is_rejected_not_read_as_one():
    result = load_trace_jsonl(json.dumps(_row(lease_ttl_s=True)))
    assert result.events == ()
    assert result.quarantined == ((1, "lease_ttl_s must be a number"),)


def test_integer_cost_zero_is_a_known_zero_not_unknown():
    (event,) = load_trace_jsonl(json.dumps(_row(cost_usd=0))).events
    assert event.cost_usd == 0.0
    assert event.cost_known is True


def test_cost_known_as_number_is_rejected_not_read_as_truthy():
    result = load_trace_jsonl(json.dumps(_row(cost_known=1)))
    assert result.events == ()
    assert result.quarantined == ((1, "cost_known must be a boolean"),)


def test_cost_known_as_string_false_is_rejected_not_read_as_truthy():
    result = load_trace_jsonl(json.dumps(_row(cost_known="false")))
    assert result.events == ()
    assert result.quarantined == ((1, "cost_known must be a boolean"),)


def test_boolean_in_cost_ledger_cost_usd_raises_type_error():
    with pytest.raises(TypeError):
        summarize_costs([{"status": "accepted", "cost_known": True, "cost_usd": True}])


def test_boolean_in_cost_ledger_cost_known_raises_type_error():
    with pytest.raises(TypeError):
        summarize_costs([{"status": "accepted", "cost_known": 1, "cost_usd": 1.0}])


def test_boolean_timestamp_in_replay_ordering_raises_type_error():
    with pytest.raises(TypeError):
        order_replay_events([{"event_id": "e1", "timestamp_s": False}])


def test_boolean_allowed_lateness_is_rejected():
    with pytest.raises(TypeError):
        order_replay_events([], allowed_lateness_s=True)


def test_boolean_cli_latency_spike_is_rejected_as_usage_error(tmp_path):
    path = _write(tmp_path, _text(_row()))
    assert cli.main(["--input", str(path), "--latency-spike", "true"]) == 1


# --- NaN / Infinity tokens and non-finite values -----------------------------

@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_token_in_cost_is_quarantined(token):
    result = load_trace_jsonl(_raw_row(cost_usd=token) + "\n")
    assert result.events == ()
    assert result.quarantined[0][0] == 1
    assert result.quarantined[0][1].startswith("invalid JSON")


@pytest.mark.parametrize("field", ["duration_s", "timestamp_s", "lease_ttl_s"])
def test_nan_token_in_numeric_field_is_quarantined(field):
    result = load_trace_jsonl(_raw_row(**{field: "NaN"}) + "\n")
    assert result.events == ()
    assert len(result.quarantined) == 1


def test_infinite_literal_from_exponent_overflow_is_quarantined():
    result = load_trace_jsonl(_raw_row(duration_s="1e400") + "\n")
    assert result.events == ()
    assert result.quarantined == ((1, "duration_s must be finite"),)


def test_negative_infinite_literal_from_exponent_overflow_is_quarantined():
    result = load_trace_jsonl(_raw_row(timestamp_s="-1e400") + "\n")
    assert result.events == ()
    assert result.quarantined == ((1, "timestamp_s must be finite"),)


def test_integer_too_large_for_float_is_quarantined_not_raised():
    huge = str(10**400)
    result = load_trace_jsonl(_raw_row(cost_usd=huge) + "\n")
    assert result.events == ()
    assert result.quarantined == ((1, "cost_usd is too large to be finite"),)


def test_integer_too_large_for_float_as_timestamp_is_quarantined():
    result = load_trace_jsonl(_raw_row(timestamp_s=str(10**400)) + "\n")
    assert result.events == ()
    assert result.quarantined == ((1, "timestamp_s is too large to be finite"),)


def test_negative_cost_is_quarantined():
    result = load_trace_jsonl(json.dumps(_row(cost_usd=-0.01)))
    assert result.events == ()
    assert result.quarantined == ((1, "cost_usd must be non-negative"),)


def test_non_finite_timestamp_in_replay_ordering_raises_value_error():
    with pytest.raises(ValueError):
        order_replay_events([{"event_id": "e1", "timestamp_s": float("nan")}])


def test_non_finite_allowed_lateness_is_rejected():
    with pytest.raises(ValueError):
        order_replay_events([], allowed_lateness_s=float("inf"))


def test_nan_cost_in_cost_ledger_raises_value_error():
    with pytest.raises(ValueError):
        summarize_costs([{"status": "accepted", "cost_known": True, "cost_usd": float("nan")}])


def test_infinite_cost_in_cost_ledger_raises_value_error():
    with pytest.raises(ValueError):
        summarize_costs([{"status": "failed", "cost_known": True, "cost_usd": float("inf")}])


def test_non_finite_cost_is_ignored_when_cost_is_unknown():
    # cost_usd is ignored entirely when cost_known is False.
    summary = summarize_costs([{"status": "accepted", "cost_known": False, "cost_usd": float("nan")}])
    assert summary.paid_micros is None
    assert summary.unknown_cost_jobs == 1


def test_non_finite_lease_ttl_is_quarantined_in_pipeline_load():
    result = run_swarm_eval(_raw_row(lease_ttl_s="Infinity") + "\n")
    assert result.load_result.events == ()
    assert result.load_result.quarantined[0][0] == 1


# --- Cost Honesty ------------------------------------------------------------

def test_unknown_cost_forces_cost_usd_to_none_even_with_a_value():
    (event,) = load_trace_jsonl(json.dumps(_row(cost_known=False, cost_usd=9.99))).events
    assert event.cost_usd is None
    assert event.cost_known is False


def test_missing_cost_value_forces_cost_known_to_false():
    (event,) = load_trace_jsonl(json.dumps(_row(cost_usd=None, cost_known=True))).events
    assert event.cost_usd is None
    assert event.cost_known is False


def test_unknown_cost_accepted_job_leaks_no_paid_total():
    rows = [
        _row(event_id="a", cost_usd=1.0, cost_known=True),
        _row(event_id="b", job_id="j2", cost_usd=5.0, cost_known=False),
    ]
    summary = run_swarm_eval(_text(*rows)).costs
    assert summary.paid_micros is None
    assert summary.all_in_cost_per_accepted_usd is None
    assert summary.known_only_cost_per_accepted_usd == pytest.approx(0.5)
    assert summary.unknown_cost_jobs == 1


def test_unknown_cost_failed_job_leaks_no_failed_total_but_keeps_paid_total():
    rows = [
        _row(event_id="a", cost_usd=2.0, cost_known=True),
        _row(event_id="b", job_id="j2", status="failed", cost_usd=3.0, cost_known=False),
    ]
    summary = run_swarm_eval(_text(*rows)).costs
    assert summary.paid_micros == 2_000_000
    assert summary.failed_micros is None
    assert summary.all_in_cost_per_accepted_usd is None


def test_unknown_cost_failed_job_is_not_counted_in_known_micros():
    summary = summarize_costs(
        [
            {"status": "accepted", "cost_known": True, "cost_usd": 1.0},
            {"status": "failed", "cost_known": False, "cost_usd": 100.0},
        ]
    )
    assert summary.paid_micros == 1_000_000
    assert summary.failed_micros is None
    assert summary.known_cost_jobs == 1


def test_known_zero_cost_accepted_job_is_kept_as_zero_not_unknown():
    rows = [_row(event_id="a", cost_usd=0.0, cost_known=True)]
    summary = run_swarm_eval(_text(*rows)).costs
    assert summary.paid_micros == 0
    assert summary.known_cost_jobs == 1
    assert summary.unknown_cost_jobs == 0
    assert summary.all_in_cost_per_accepted_usd == 0.0
    assert summary.known_only_cost_per_accepted_usd == 0.0


def test_known_zero_cost_appears_as_zero_not_null_in_json_report():
    report = run_swarm_eval(_text(_row(cost_usd=0.0, cost_known=True)))
    payload = json.loads(render_json_report(report))
    assert payload["costs"]["paid_micros"] == 0
    assert payload["costs"]["all_in_cost_per_accepted_usd"] == 0.0
    assert payload["costs"]["known_only_cost_per_accepted_usd"] == 0.0


def test_known_zero_cost_failed_job_is_kept_as_zero_failed_micros():
    summary = summarize_costs([{"status": "timeout", "cost_known": True, "cost_usd": 0}])
    assert summary.failed_micros == 0
    assert summary.failed_jobs == 1
    assert summary.all_in_cost_per_accepted_usd is None


def test_zero_cost_known_is_distinct_from_unknown_cost_in_summary():
    known = summarize_costs([{"status": "accepted", "cost_known": True, "cost_usd": 0.0}])
    unknown = summarize_costs([{"status": "accepted", "cost_known": False, "cost_usd": 0.0}])
    assert known.paid_micros == 0
    assert unknown.paid_micros is None


# --- out-of-order timestamps, skew and tie-breaking ---------------------------

def test_out_of_order_events_are_sorted_by_timestamp_then_event_id():
    events = [
        {"event_id": "c", "timestamp_s": 5.0},
        {"event_id": "a", "timestamp_s": 5.0},
        {"event_id": "b", "timestamp_s": 1.0},
    ]
    schedule = order_replay_events(events)
    assert schedule.ordered_ids == ("b", "a", "c")


def test_tie_breaking_is_independent_of_arrival_order():
    base = [{"event_id": f"e{i:03d}", "timestamp_s": 7.5} for i in range(20)]
    forward = order_replay_events(base).ordered_ids
    backward = order_replay_events(list(reversed(base))).ordered_ids
    assert forward == backward == tuple(f"e{i:03d}" for i in range(20))


def test_late_event_is_flagged_when_behind_watermark_by_more_than_lateness():
    events = [
        {"event_id": "e1", "timestamp_s": 100.0},
        {"event_id": "e2", "timestamp_s": 99.5},
    ]
    schedule = order_replay_events(events, allowed_lateness_s=0.0)
    assert schedule.late_event_ids == ("e2",)
    assert schedule.watermark_s == 100.0


def test_event_exactly_at_lateness_boundary_is_not_late():
    events = [
        {"event_id": "e1", "timestamp_s": 100.0},
        {"event_id": "e2", "timestamp_s": 99.0},
    ]
    schedule = order_replay_events(events, allowed_lateness_s=1.0)
    assert schedule.late_event_ids == ()


def test_first_event_is_never_late_even_with_extreme_timestamp():
    schedule = order_replay_events([{"event_id": "e1", "timestamp_s": -1e15}])
    assert schedule.late_event_ids == ()
    assert schedule.max_skew_s == 0.0


def test_extreme_skew_is_reported_exactly():
    events = [
        {"event_id": "e1", "timestamp_s": 1e15},
        {"event_id": "e2", "timestamp_s": 0.0},
    ]
    schedule = order_replay_events(events)
    assert schedule.max_skew_s == 1e15
    assert schedule.late_event_ids == ("e2",)


def test_max_skew_is_the_largest_gap_not_the_last_gap():
    events = [
        {"event_id": "e1", "timestamp_s": 1000.0},
        {"event_id": "e2", "timestamp_s": 0.0},   # skew 1000
        {"event_id": "e3", "timestamp_s": 999.0},  # skew 1 against watermark 1000
    ]
    schedule = order_replay_events(events)
    assert schedule.max_skew_s == 1000.0


def test_in_order_events_report_zero_skew_and_no_lateness():
    events = [{"event_id": f"e{i}", "timestamp_s": float(i)} for i in range(10)]
    schedule = order_replay_events(events, allowed_lateness_s=0.0)
    assert schedule.max_skew_s == 0.0
    assert schedule.late_event_ids == ()


def test_empty_replay_has_zero_watermark_and_no_events():
    schedule = order_replay_events([])
    assert schedule.ordered_ids == ()
    assert schedule.watermark_s == 0.0
    assert schedule.max_skew_s == 0.0


def test_pipeline_late_event_fails_gate_only_in_strict_mode():
    rows = [
        _row(event_id="e1", timestamp_s=100.0, job_id="j1"),
        _row(event_id="e2", timestamp_s=1.0, job_id="j2"),
    ]
    text = _text(*rows)
    lenient = run_swarm_eval(text, PipelineConfig(strict=False))
    strict = run_swarm_eval(text, PipelineConfig(strict=True))
    assert lenient.gate_passed is True
    assert strict.gate_passed is False
    assert "late_events=1" in strict.failure_reasons


def test_pipeline_canonical_order_ignores_arrival_order_for_costs():
    rows = [
        _row(event_id="b", job_id="j2", timestamp_s=3.0, cost_usd=0.25),
        _row(event_id="a", job_id="j1", timestamp_s=3.0, cost_usd=0.75),
    ]
    forward = run_swarm_eval(_text(*rows))
    backward = run_swarm_eval(_text(*reversed(rows)))
    assert forward.costs == backward.costs
    assert forward.schedule.ordered_ids == backward.schedule.ordered_ids == ("a", "b")


# --- 5,000-event deterministic replay ----------------------------------------

_STATUSES = ("accepted", "accepted", "accepted", "failed", "no_delivery", "timeout")


def _build_trace(count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        rows.append(
            {
                "event_id": f"ev-{i:05d}",
                "job_id": f"job-{i // 3:05d}",
                "miner_id": f"miner-{rng.randrange(40):02d}",
                "phase": "deliver",
                # Coarse timestamps create many ties, exercising tie-breaking.
                "timestamp_s": float(rng.randrange(0, 2000)),
                "duration_s": round(rng.uniform(0.0, 600.0), 3),
                "status": rng.choice(_STATUSES),
                "cost_usd": round(rng.uniform(0.0, 2.0), 6),
                "cost_known": rng.random() > 0.1,
                "lease_ttl_s": rng.choice([None, 60.0, 300.0]),
            }
        )
    return rows


_SCALE_ROWS = _build_trace(5000, seed=7610)


def test_5000_event_trace_loads_every_row_without_quarantine():
    result = load_trace_jsonl(_text(*_SCALE_ROWS))
    assert len(result.events) == 5000
    assert result.quarantined == ()


def test_5000_event_replay_is_byte_identical_across_runs():
    text = _text(*_SCALE_ROWS)
    first = render_json_report(run_swarm_eval(text))
    second = render_json_report(run_swarm_eval(text))
    assert first == second


def test_5000_event_replay_is_independent_of_arrival_order():
    shuffled = list(_SCALE_ROWS)
    random.Random(1234).shuffle(shuffled)
    ordered = run_swarm_eval(_text(*_SCALE_ROWS))
    permuted = run_swarm_eval(_text(*shuffled))
    assert ordered.schedule.ordered_ids == permuted.schedule.ordered_ids
    assert ordered.costs == permuted.costs
    assert ordered.anomalies == permuted.anomalies
    assert ordered.gate_passed == permuted.gate_passed


def test_5000_event_schedule_is_canonically_sorted_and_complete():
    report = run_swarm_eval(_text(*_SCALE_ROWS))
    ids = report.schedule.ordered_ids
    assert len(ids) == len(set(ids)) == 5000
    key = {row["event_id"]: (float(row["timestamp_s"]), row["event_id"]) for row in _SCALE_ROWS}
    assert [key[i] for i in ids] == sorted(key.values())


def test_5000_event_cost_totals_match_independent_computation():
    report = run_swarm_eval(_text(*_SCALE_ROWS))
    expected_paid = 0
    expected_failed = 0
    expected_unknown = 0
    for row in _SCALE_ROWS:
        if not row["cost_known"]:
            expected_unknown += 1
            continue
        micros = round(row["cost_usd"] * 1_000_000)
        if row["status"] == "accepted":
            expected_paid += micros
        else:
            expected_failed += micros
    assert report.costs.total_jobs == 5000
    assert report.costs.unknown_cost_jobs == expected_unknown
    has_unknown_accepted = any(not r["cost_known"] and r["status"] == "accepted" for r in _SCALE_ROWS)
    has_unknown_failed = any(not r["cost_known"] and r["status"] != "accepted" for r in _SCALE_ROWS)
    assert report.costs.paid_micros == (None if has_unknown_accepted else expected_paid)
    assert report.costs.failed_micros == (None if has_unknown_failed else expected_failed)


def test_5000_event_known_cost_only_totals_are_exact():
    known_rows = [r for r in _SCALE_ROWS if r["cost_known"]]
    summary = summarize_costs(
        [{"status": r["status"], "cost_known": True, "cost_usd": r["cost_usd"]} for r in known_rows]
    )
    paid = sum(round(r["cost_usd"] * 1_000_000) for r in known_rows if r["status"] == "accepted")
    failed = sum(round(r["cost_usd"] * 1_000_000) for r in known_rows if r["status"] != "accepted")
    assert summary.paid_micros == paid
    assert summary.failed_micros == failed
    assert summary.total_jobs == len(known_rows)


# --- CLI failure exit codes --------------------------------------------------

def test_cli_clean_trace_exits_0(tmp_path, capsys):
    path = _write(tmp_path, _text(_row()))
    assert cli.main(["--input", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["gate_passed"] is True


def test_cli_critical_anomaly_exits_2(tmp_path, capsys):
    path = _write(tmp_path, _text(_row(lease_ttl_s=10.0)))
    assert cli.main(["--input", str(path)]) == 2
    assert json.loads(capsys.readouterr().out)["gate_passed"] is False


def test_cli_critical_anomaly_exits_2_in_markdown_format(tmp_path, capsys):
    path = _write(tmp_path, _text(_row(lease_ttl_s=10.0)))
    assert cli.main(["--input", str(path), "--format", "markdown"]) == 2
    assert capsys.readouterr().out != ""


def test_cli_corrupt_lines_alone_do_not_fail_non_strict_gate(tmp_path, capsys):
    path = _write(tmp_path, "garbage\n" + _text(_row()))
    assert cli.main(["--input", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["quarantined_lines"] == 1


def test_cli_corrupt_lines_fail_strict_gate_with_exit_2(tmp_path, capsys):
    path = _write(tmp_path, "garbage\n" + _text(_row()))
    assert cli.main(["--input", str(path), "--strict"]) == 2
    assert "quarantined_lines=1" in json.loads(capsys.readouterr().out)["failure_reasons"]


def test_cli_boolean_cost_injection_fails_strict_gate_with_exit_2(tmp_path, capsys):
    path = _write(tmp_path, json.dumps(_row(cost_usd=True)) + "\n")
    assert cli.main(["--input", str(path), "--strict"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["counts"]["quarantined_lines"] == 1


def test_cli_late_event_fails_strict_gate_with_exit_2(tmp_path, capsys):
    rows = [_row(event_id="e1", job_id="j1", timestamp_s=10.0), _row(event_id="e2", job_id="j2", timestamp_s=1.0)]
    path = _write(tmp_path, _text(*rows))
    assert cli.main(["--input", str(path), "--strict"]) == 2
    assert "late_events=1" in json.loads(capsys.readouterr().out)["failure_reasons"]


def test_cli_missing_input_file_exits_1(tmp_path, capsys):
    assert cli.main(["--input", str(tmp_path / "absent.jsonl")]) == 1
    assert "cannot read input" in capsys.readouterr().err


def test_cli_directory_as_input_exits_1(tmp_path, capsys):
    assert cli.main(["--input", str(tmp_path)]) == 1
    assert "cannot read input" in capsys.readouterr().err


def test_cli_invalid_utf8_input_exits_1(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b"\xff\xfe\x00not utf-8\n")
    assert cli.main(["--input", str(path)]) == 1
    assert "cannot read input" in capsys.readouterr().err


def test_cli_unwritable_output_exits_1(tmp_path, capsys):
    path = _write(tmp_path, _text(_row()))
    target = tmp_path / "no_such_dir" / "report.json"
    assert cli.main(["--input", str(path), "--output", str(target)]) == 1
    assert "cannot write output" in capsys.readouterr().err


def test_cli_missing_required_input_flag_exits_1():
    assert cli.main([]) == 1


def test_cli_unknown_format_exits_1_not_argparse_default_2(tmp_path):
    path = _write(tmp_path, _text(_row()))
    assert cli.main(["--input", str(path), "--format", "xml"]) == 1


@pytest.mark.parametrize("bad", ["nan", "inf", "-1", "abc"])
def test_cli_invalid_numeric_option_exits_1(tmp_path, bad):
    path = _write(tmp_path, _text(_row()))
    assert cli.main(["--input", str(path), "--latency-spike", bad]) == 1


def test_cli_zero_streak_threshold_exits_1(tmp_path):
    path = _write(tmp_path, _text(_row()))
    assert cli.main(["--input", str(path), "--streak-threshold", "0"]) == 1


def test_cli_negative_allowed_lateness_exits_1(tmp_path):
    path = _write(tmp_path, _text(_row()))
    assert cli.main(["--input", str(path), "--allowed-lateness", "-0.5"]) == 1


def test_cli_argv_must_be_list_of_strings_raises_type_error():
    with pytest.raises(TypeError):
        cli.main("--input trace.jsonl")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cli.main(["--input", 3])  # type: ignore[list-item]


def test_python_m_entry_point_missing_file_exits_1(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "subnet_replay.swarm_eval.cli", "--input", str(tmp_path / "x.jsonl")],
        capture_output=True, text=True, env=_subprocess_env(), timeout=60,
    )
    assert proc.returncode == 1
    assert "cannot read input" in proc.stderr


def test_python_m_entry_point_critical_anomaly_exits_2(tmp_path):
    path = _write(tmp_path, _text(_row(lease_ttl_s=10.0)))
    proc = subprocess.run(
        [sys.executable, "-m", "subnet_replay.swarm_eval.cli", "--input", str(path)],
        capture_output=True, text=True, env=_subprocess_env(), timeout=60,
    )
    assert proc.returncode == 2, proc.stderr
    assert json.loads(proc.stdout)["gate_passed"] is False


def test_python_m_entry_point_usage_error_exits_1(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "subnet_replay.swarm_eval.cli"],
        capture_output=True, text=True, env=_subprocess_env(), timeout=60,
    )
    assert proc.returncode == 1
