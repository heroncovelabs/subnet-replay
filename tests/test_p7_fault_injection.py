"""Fault-injection and edge-case regression suite for swarm eval (ticket P7-10)."""
import json
import random

import pytest

from subnet_replay.swarm_eval import load_trace_jsonl
from subnet_replay.swarm_eval.cli import EXIT_GATE_FAILED, EXIT_IO_ERROR, EXIT_PASSED, main
from subnet_replay.swarm_eval.clock_engine import order_replay_events
from subnet_replay.swarm_eval.cost_ledger import summarize_costs
from subnet_replay.swarm_eval.pipeline import PipelineConfig, run_swarm_eval
from subnet_replay.swarm_eval.reporting import render_json_report, render_markdown_report

SCALE_EVENTS = 5_000


def _row(event_id, timestamp_s, *, status="accepted", miner_id="m1", **extra):
    row = {
        "event_id": event_id,
        "job_id": f"job-{event_id}",
        "miner_id": miner_id,
        "phase": "solve",
        "timestamp_s": timestamp_s,
        "duration_s": 10.0,
        "status": status,
        "cost_usd": 0.25,
    }
    row.update(extra)
    return row


def _jsonl(*rows):
    return "\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows)


def _write(tmp_path, *rows):
    path = tmp_path / "trace.jsonl"
    path.write_text(_jsonl(*rows), encoding="utf-8")
    return str(path)


def _run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def report_view(report):
    """Map a ``PipelineReport`` onto the fields the reporting module renders."""
    return {
        "gate_passed": report.gate_passed,
        "counts": {"events": len(report.load_result.events)},
        "costs": report.costs,
        "anomalies": report.anomalies,
        "quarantined": report.load_result.quarantined,
        "failure_reasons": report.failure_reasons,
    }


def _raw_line(**fields):
    """Serialize a row, then splice raw JSON tokens (e.g. ``NaN``) into it."""
    row = _row("x", 1.0)
    placeholders = {}
    for index, (key, token) in enumerate(fields.items()):
        placeholder = f"__RAW_{index}__"
        row[key] = placeholder
        placeholders[f'"{placeholder}"'] = token
    line = json.dumps(row)
    for placeholder, token in placeholders.items():
        line = line.replace(placeholder, token)
    return line


# --- Corrupt JSONL fragments -------------------------------------------------


@pytest.mark.parametrize(
    "fragment, reason",
    [
        ('{"event_id": "a", "job_id": "j"', "invalid JSON"),
        ('{"event_id": "a",}', "invalid JSON"),
        (json.dumps(_row("a", 1.0)) + " trailing", "invalid JSON"),
        (json.dumps(_row("a", 1.0))[:-1], "invalid JSON"),
        ("{'event_id': 'a'}", "invalid JSON"),
        ("\x00\x01garbage", "invalid JSON"),
        ("[1, 2, 3]", "expected a JSON object"),
        ('"just a string"', "expected a JSON object"),
        ("null", "expected a JSON object"),
        ("42", "expected a JSON object"),
        ("{}", "missing required field 'event_id'"),
        (json.dumps({k: v for k, v in _row("a", 1.0).items() if k != "duration_s"}), "missing required field 'duration_s'"),
        (json.dumps(_row("a", 1.0, miner_id="   ")), "field 'miner_id' must be a non-empty string"),
        (json.dumps(_row("a", 1.0, status=7)), "field 'status' must be a non-empty string"),
        (json.dumps(_row("a", "1.0")), "field 'timestamp_s' must be a number"),
        (json.dumps(_row("a", 1.0, duration_s=-0.5)), "field 'duration_s' must be non-negative"),
        ('{"event_id": "a", "timestamp_s": ' + "9" * 5000 + "}", "invalid JSON"),
    ],
)
def test_corrupt_fragment_is_quarantined_without_aborting_load(fragment, reason):
    result = load_trace_jsonl(_jsonl(_row("before", 1.0), fragment, _row("after", 2.0)))
    assert [event.event_id for event in result.events] == ["before", "after"]
    assert len(result.quarantined) == 1
    line_no, message = result.quarantined[0]
    assert line_no == 2
    assert message.startswith(reason)


def test_quarantine_line_numbers_account_for_blank_lines():
    text = _jsonl(_row("a", 1.0), "", "   ", "{bad", "\t", _row("b", 2.0), "[]", "")
    result = load_trace_jsonl(text)
    assert [event.event_id for event in result.events] == ["a", "b"]
    assert [line_no for line_no, _ in result.quarantined] == [4, 7]


def test_crlf_line_endings_are_tolerated():
    text = json.dumps(_row("a", 1.0)) + "\r\n" + json.dumps(_row("b", 2.0)) + "\r\n"
    result = load_trace_jsonl(text)
    assert [event.event_id for event in result.events] == ["a", "b"]
    assert result.quarantined == ()


def test_all_corrupt_trace_yields_empty_but_valid_pipeline_report():
    report = run_swarm_eval(_jsonl("{", "}", "[", "nope"))
    assert report.load_result.events == ()
    assert [line_no for line_no, _ in report.load_result.quarantined] == [1, 2, 3, 4]
    assert report.costs.total_jobs == 0
    assert report.gate_passed is True
    strict = run_swarm_eval(_jsonl("{", "}", "[", "nope"), PipelineConfig(strict=True))
    assert strict.failure_reasons == ("quarantined_lines=4",)


# --- Boolean-as-number injection ---------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("cost_usd", True),
        ("cost_usd", False),
        ("duration_s", False),
        ("duration_s", True),
        ("timestamp_s", True),
        ("lease_ttl_s", False),
    ],
)
def test_loader_rejects_bool_as_number(field, value):
    row = _row("a", 1.0)
    row[field] = value
    result = load_trace_jsonl(json.dumps(row))
    assert result.events == ()
    assert result.quarantined == ((1, f"field {field!r} must be a number"),)


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_loader_rejects_non_bool_cost_known(value):
    result = load_trace_jsonl(json.dumps(_row("a", 1.0, cost_known=value)))
    assert result.quarantined == ((1, "field 'cost_known' must be a boolean"),)


def test_cost_ledger_rejects_bool_cost():
    with pytest.raises(TypeError, match="cost_usd must be a number"):
        summarize_costs([{"status": "accepted", "cost_known": True, "cost_usd": True}])


def test_cost_ledger_rejects_non_bool_cost_known():
    with pytest.raises(TypeError, match="cost_known must be a bool"):
        summarize_costs([{"status": "accepted", "cost_known": 1, "cost_usd": 0.5}])


def test_clock_engine_rejects_bool_timestamp():
    with pytest.raises(TypeError, match="timestamp_s must be numeric"):
        order_replay_events([{"event_id": "a", "timestamp_s": False}])


# --- NaN / Infinity tokens ---------------------------------------------------


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
def test_loader_rejects_non_finite_tokens(field, token):
    result = load_trace_jsonl(_jsonl(_raw_line(**{field: token}), _row("ok", 2.0)))
    assert [event.event_id for event in result.events] == ["ok"]
    assert result.quarantined == ((1, f"non-finite number {token}"),)


@pytest.mark.parametrize("field", ["timestamp_s", "duration_s", "cost_usd", "lease_ttl_s"])
def test_loader_rejects_overflowing_float_literals(field):
    result = load_trace_jsonl(_raw_line(**{field: "1e400"}))
    assert result.quarantined == ((1, f"field {field!r} must be finite"),)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_clock_engine_rejects_non_finite_timestamps(value):
    with pytest.raises(ValueError, match="must be finite"):
        order_replay_events([{"event_id": "a", "timestamp_s": value}])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01])
def test_cost_ledger_rejects_non_finite_or_negative_cost(value):
    with pytest.raises(ValueError, match="finite and non-negative"):
        summarize_costs([{"status": "failed", "cost_known": True, "cost_usd": value}])


def test_json_report_never_emits_nan_tokens():
    report = run_swarm_eval(_jsonl(_raw_line(cost_usd="NaN"), _row("a", 1.0)))
    rendered = render_json_report(report_view(report))
    assert "NaN" not in rendered.replace("non-finite number NaN", "")
    assert "Infinity" not in rendered
    assert json.loads(rendered)["costs"]["paid_micros"] == 250_000


# --- Cost Honesty ------------------------------------------------------------


def test_cost_known_false_discards_reported_cost():
    (event,) = load_trace_jsonl(json.dumps(_row("a", 1.0, cost_usd=9.99, cost_known=False))).events
    assert event.cost_known is False
    assert event.cost_usd is None


@pytest.mark.parametrize("extra", [{"cost_usd": None}, {"cost_usd": None, "cost_known": True}])
def test_missing_cost_is_never_marked_known(extra):
    (event,) = load_trace_jsonl(json.dumps(_row("a", 1.0, **extra))).events
    assert event.cost_known is False
    assert event.cost_usd is None


def test_absent_cost_field_is_unknown():
    row = _row("a", 1.0)
    del row["cost_usd"]
    (event,) = load_trace_jsonl(json.dumps(row)).events
    assert (event.cost_usd, event.cost_known) == (None, False)


def test_unknown_cost_does_not_leak_as_zero_through_pipeline_and_reports():
    text = _jsonl(
        _row("a", 1.0, cost_usd=0.5),
        _row("b", 2.0, cost_usd=None),
        _row("c", 3.0, status="failed", cost_usd=0.25),
    )
    costs = run_swarm_eval(text).costs
    assert costs.unknown_cost_jobs == 1
    assert costs.known_cost_jobs == 2
    assert costs.paid_micros is None
    assert costs.failed_micros == 250_000
    assert costs.all_in_cost_per_accepted_usd is None
    assert costs.known_only_cost_per_accepted_usd == pytest.approx(0.375)

    view = report_view(run_swarm_eval(text))
    assert json.loads(render_json_report(view))["costs"]["paid_micros"] is None
    markdown = render_markdown_report(view)
    assert "| paid_micros | unknown |" in markdown
    assert "| all_in_cost_per_accepted_usd | unknown |" in markdown
    assert "$0.0000" not in markdown


def test_unknown_failed_cost_hides_failed_total_only():
    costs = summarize_costs(
        [
            {"status": "accepted", "cost_known": True, "cost_usd": 1.0},
            {"status": "failed", "cost_known": False, "cost_usd": None},
        ]
    )
    assert costs.paid_micros == 1_000_000
    assert costs.failed_micros is None
    assert costs.all_in_cost_per_accepted_usd is None
    assert costs.known_only_cost_per_accepted_usd == 1.0


def test_zero_cost_known_jobs_stay_zero_not_unknown():
    text = _jsonl(
        _row("a", 1.0, cost_usd=0.0, cost_known=True),
        _row("b", 2.0, cost_usd=0, cost_known=True),
        _row("c", 3.0, status="failed", cost_usd=0.0, cost_known=True),
    )
    events = load_trace_jsonl(text).events
    assert [(event.cost_usd, event.cost_known) for event in events] == [(0.0, True)] * 3

    costs = run_swarm_eval(text).costs
    assert costs.known_cost_jobs == 3
    assert costs.unknown_cost_jobs == 0
    assert costs.paid_micros == 0
    assert costs.failed_micros == 0
    assert costs.all_in_cost_per_accepted_usd == 0.0
    assert costs.known_only_cost_per_accepted_usd == 0.0

    markdown = render_markdown_report(report_view(run_swarm_eval(text)))
    assert "| paid_micros | $0.0000 |" in markdown
    assert "| unknown |" not in markdown


def test_zero_cost_known_differs_from_unknown_cost():
    known = summarize_costs([{"status": "accepted", "cost_known": True, "cost_usd": 0.0}])
    unknown = summarize_costs([{"status": "accepted", "cost_known": False, "cost_usd": None}])
    assert known.paid_micros == 0
    assert unknown.paid_micros is None
    assert known != unknown


# --- Extreme out-of-order timestamps -----------------------------------------


def test_extreme_skew_is_measured_exactly():
    schedule = order_replay_events(
        [
            {"event_id": "far", "timestamp_s": 1e12},
            {"event_id": "zero", "timestamp_s": 0.0},
            {"event_id": "mid", "timestamp_s": 5e11},
        ]
    )
    assert schedule.ordered_ids == ("zero", "mid", "far")
    assert schedule.watermark_s == 1e12
    assert schedule.late_event_ids == ("zero", "mid")
    assert schedule.max_skew_s == 1e12


def test_fully_reversed_arrival_marks_all_but_first_late():
    events = [{"event_id": f"e{i:03d}", "timestamp_s": float(i)} for i in range(100, 0, -1)]
    schedule = order_replay_events(events)
    assert schedule.ordered_ids == tuple(f"e{i:03d}" for i in range(1, 101))
    assert schedule.late_event_ids == tuple(f"e{i:03d}" for i in range(99, 0, -1))
    assert schedule.max_skew_s == 99.0


def test_timestamp_ties_break_by_event_id_regardless_of_arrival():
    ids = ["delta", "alpha", "charlie", "bravo"]
    for arrival in (ids, list(reversed(ids)), sorted(ids)):
        schedule = order_replay_events([{"event_id": event_id, "timestamp_s": 7.0} for event_id in arrival])
        assert schedule.ordered_ids == ("alpha", "bravo", "charlie", "delta")
        assert schedule.late_event_ids == ()
        assert schedule.max_skew_s == 0.0


def test_tie_with_watermark_is_not_late_but_lateness_boundary_is_inclusive():
    events = [
        {"event_id": "b", "timestamp_s": 10.0},
        {"event_id": "a", "timestamp_s": 10.0},
        {"event_id": "edge", "timestamp_s": 8.0},
        {"event_id": "past", "timestamp_s": 7.999},
    ]
    schedule = order_replay_events(events, allowed_lateness_s=2.0)
    assert schedule.ordered_ids == ("past", "edge", "a", "b")
    assert schedule.late_event_ids == ("past",)
    assert schedule.max_skew_s == pytest.approx(2.001)


def test_pipeline_feeds_anomaly_rules_in_canonical_order():
    # Arrival order interleaves a delivery between no_delivery events, but in
    # event time the three no_delivery events are consecutive.
    text = _jsonl(
        _row("n1", 1.0, status="no_delivery"),
        _row("ok", 100.0, status="accepted"),
        _row("n2", 2.0, status="no_delivery"),
        _row("n3", 3.0, status="no_delivery"),
    )
    report = run_swarm_eval(text)
    assert report.schedule.ordered_ids == ("n1", "n2", "n3", "ok")
    assert report.schedule.late_event_ids == ("n2", "n3")
    assert [finding.rule for finding in report.anomalies] == ["no_delivery_streak"]
    assert report.anomalies[0].job_id == "job-n3"


# --- 5,000-event scale & determinism -----------------------------------------


def _scale_rows(seed=7):
    rng = random.Random(seed)
    rows = []
    for index in range(SCALE_EVENTS):
        status = rng.choice(["accepted", "accepted", "accepted", "failed", "no_delivery"])
        row = _row(
            f"ev-{index:05d}",
            float(rng.randrange(0, 2_000)),
            status=status,
            miner_id=f"m{rng.randrange(25)}",
            duration_s=round(rng.uniform(1.0, 400.0), 3),
            cost_usd=round(rng.uniform(0.0, 2.0), 6),
            lease_ttl_s=float(rng.choice([600, 600, 600, 90])),
        )
        rows.append(row)
    return rows


def test_scale_trace_loads_every_event_and_counts_exactly():
    rows = _scale_rows()
    report = run_swarm_eval(_jsonl(*rows))
    assert len(report.load_result.events) == SCALE_EVENTS
    assert report.load_result.quarantined == ()
    assert len(report.schedule.ordered_ids) == SCALE_EVENTS
    assert len(set(report.schedule.ordered_ids)) == SCALE_EVENTS

    billable = [row for row in rows if row["status"] in ("accepted", "failed")]
    expected_paid = sum(round(row["cost_usd"] * 1_000_000) for row in billable if row["status"] == "accepted")
    expected_failed = sum(round(row["cost_usd"] * 1_000_000) for row in billable if row["status"] == "failed")
    assert report.costs.total_jobs == len(billable)
    assert report.costs.paid_micros == expected_paid
    assert report.costs.failed_micros == expected_failed

    timestamps = [(row["timestamp_s"], row["event_id"]) for row in rows]
    assert report.schedule.ordered_ids == tuple(event_id for _, event_id in sorted(timestamps))


def test_scale_trace_replays_identically_across_runs_and_arrival_orders():
    rows = _scale_rows()
    shuffled = list(rows)
    random.Random(99).shuffle(shuffled)

    first = run_swarm_eval(_jsonl(*rows))
    second = run_swarm_eval(_jsonl(*rows))
    permuted = run_swarm_eval(_jsonl(*shuffled))

    assert first == second
    assert render_json_report(report_view(first)) == render_json_report(report_view(second))
    assert render_markdown_report(report_view(first)) == render_markdown_report(report_view(second))

    # Event-time results are invariant to arrival order; lateness is not.
    assert permuted.schedule.ordered_ids == first.schedule.ordered_ids
    assert permuted.schedule.watermark_s == first.schedule.watermark_s
    assert permuted.costs == first.costs
    assert permuted.anomalies == first.anomalies


def test_scale_trace_with_injected_faults_quarantines_only_the_faults():
    rows = _scale_rows(seed=11)
    lines = [json.dumps(row) for row in rows]
    faults = {
        100: "{truncated",
        1_000: _raw_line(duration_s="NaN"),
        2_500: json.dumps(_row("bool", 1.0, cost_usd=True)),
        4_999: "[]",
    }
    for index, fault in faults.items():
        lines[index] = fault
    result = load_trace_jsonl("\n".join(lines))
    assert len(result.events) == SCALE_EVENTS - len(faults)
    assert [line_no for line_no, _ in result.quarantined] == [index + 1 for index in sorted(faults)]


# --- CLI failure exit codes --------------------------------------------------


def test_cli_corrupt_lines_pass_leniently_and_fail_strictly(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0), "{broken", _raw_line(cost_usd="Infinity"))
    code, out, _ = _run(capsys, "--input", path)
    assert code == EXIT_PASSED
    assert json.loads(out)["counts"]["quarantined_lines"] == 2

    code, out, _ = _run(capsys, "--input", path, "--strict")
    assert code == EXIT_GATE_FAILED
    assert json.loads(out)["failure_reasons"] == ["quarantined_lines=2"]


def test_cli_bool_injection_fails_strict_gate(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0, cost_usd=True), _row("b", 2.0, duration_s=False))
    code, out, _ = _run(capsys, "--input", path, "--strict")
    assert code == EXIT_GATE_FAILED
    data = json.loads(out)
    assert data["counts"]["events"] == 0
    assert [reason for _, reason in data["quarantined"]] == [
        "field 'cost_usd' must be a number",
        "field 'duration_s' must be a number",
    ]


def test_cli_unknown_cost_is_reported_as_null(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0, cost_usd=None))
    code, out, _ = _run(capsys, "--input", path)
    assert code == EXIT_PASSED
    costs = json.loads(out)["costs"]
    assert costs["paid_micros"] is None
    assert costs["unknown_cost_jobs"] == 1


def test_cli_out_of_order_trace_fails_strict_gate(tmp_path, capsys):
    path = _write(tmp_path, _row("late", 1e9), _row("early", 0.0))
    code, out, _ = _run(capsys, "--input", path, "--strict")
    assert code == EXIT_GATE_FAILED
    assert json.loads(out)["failure_reasons"] == ["late_events=1"]


def test_cli_scale_trace_exit_code_is_stable(tmp_path, capsys):
    path = _write(tmp_path, *_scale_rows())
    first = _run(capsys, "--input", path)
    second = _run(capsys, "--input", path)
    assert first == second
    assert first[0] == EXIT_GATE_FAILED  # the scale trace includes short leases


@pytest.mark.parametrize("payload", [b"\xff\xfe\x00bad", b'{"event_id": "\xc3"}'])
def test_cli_undecodable_input_returns_io_error(tmp_path, capsys, payload):
    path = tmp_path / "trace.jsonl"
    path.write_bytes(payload)
    code, out, err = _run(capsys, "--input", str(path))
    assert code == EXIT_IO_ERROR
    assert out == ""
    assert "cannot read input" in err


def test_cli_missing_input_returns_io_error(tmp_path, capsys):
    code, out, err = _run(capsys, "--input", str(tmp_path / "absent.jsonl"))
    assert code == EXIT_IO_ERROR
    assert out == ""
    assert "cannot read input" in err


@pytest.mark.parametrize(
    "flags",
    [
        ["--allowed-lateness", "-1"],
        ["--allowed-lateness", "nan"],
        ["--latency-spike", "inf"],
        ["--latency-spike", "0"],
        ["--min-lease-ttl", "-5"],
        ["--streak-threshold", "-1"],
    ],
)
def test_cli_invalid_threshold_overrides_are_usage_errors(tmp_path, capsys, flags):
    path = _write(tmp_path, _row("a", 1.0))
    with pytest.raises(SystemExit) as excinfo:
        main(["--input", path, *flags])
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err
