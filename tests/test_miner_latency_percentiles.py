import dataclasses
import hashlib
import json
import random

import pytest

from subnet_replay.miner_latency_percentiles import (
    LatencyCohortStats,
    compute_latency_percentiles,
    render_latency_table_md,
)

HOTKEY_A = "5" + "Fa" * 20
HOTKEY_B = "5" + "Gb" * 20
SECRET = "sk-" + "test" * 8


def label(identity):
    return "cohort-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]


def trace(hotkey, latency, **extra):
    return {"hotkey": hotkey, "latency_ms": latency, **extra}


def test_percentiles_use_nearest_rank_over_one_hundred_samples():
    [stats] = compute_latency_percentiles(trace(HOTKEY_A, ms) for ms in range(1, 101))
    assert stats.count == 100
    assert (stats.p50_ms, stats.p90_ms, stats.p95_ms, stats.p99_ms) == (50.0, 90.0, 95.0, 99.0)


def test_small_cohort_percentiles_are_observed_values():
    [stats] = compute_latency_percentiles([trace(HOTKEY_A, 30), trace(HOTKEY_A, 10), trace(HOTKEY_A, 20)])
    assert (stats.p50_ms, stats.p90_ms, stats.p95_ms, stats.p99_ms) == (20.0, 30.0, 30.0, 30.0)


def test_single_trace_cohort():
    [stats] = compute_latency_percentiles([trace(HOTKEY_A, 7.5, queue_ms=2.5)])
    assert stats == LatencyCohortStats(
        cohort=label(HOTKEY_A),
        count=1,
        timeout_count=0,
        timeout_rate=0.0,
        p50_ms=7.5,
        p90_ms=7.5,
        p95_ms=7.5,
        p99_ms=7.5,
        queue_ms_total=2.5,
        execution_ms_total=5.0,
    )


def test_cohorts_are_grouped_anonymized_and_sorted_by_label():
    stats = compute_latency_percentiles([trace(HOTKEY_A, 10), trace(HOTKEY_B, 20), trace(HOTKEY_A, 30)])
    assert [row.cohort for row in stats] == sorted([label(HOTKEY_A), label(HOTKEY_B)])
    by_label = {row.cohort: row for row in stats}
    assert by_label[label(HOTKEY_A)].count == 2
    assert by_label[label(HOTKEY_B)].count == 1


def test_cohort_field_takes_precedence_over_hotkey():
    stats = compute_latency_percentiles(
        [trace(HOTKEY_A, 10, cohort="tier-1"), trace(HOTKEY_B, 20, cohort="tier-1")]
    )
    assert [(row.cohort, row.count) for row in stats] == [(label("tier-1"), 2)]


def test_timeout_rate_counts_timed_out_traces():
    traces = [trace(HOTKEY_A, 1000, timed_out=True)] + [trace(HOTKEY_A, 10, timed_out=False)] * 3
    [stats] = compute_latency_percentiles(traces)
    assert stats.timeout_count == 1
    assert stats.timeout_rate == 0.25
    assert stats.p99_ms == 1000.0


def test_queue_and_execution_split():
    traces = [
        trace(HOTKEY_A, 100, queue_ms=30),
        trace(HOTKEY_A, 50, queue_ms=10, execution_ms=40),
        trace(HOTKEY_A, 50, execution_ms=30),
    ]
    [stats] = compute_latency_percentiles(traces)
    assert stats.queue_ms_total == 40.0
    assert stats.execution_ms_total == 140.0
    assert stats.queue_share == pytest.approx(40 / 180)
    assert stats.execution_share == pytest.approx(140 / 180)


def test_zero_wall_time_shares_are_zero():
    [stats] = compute_latency_percentiles([trace(HOTKEY_A, 0)])
    assert stats.queue_share == 0.0
    assert stats.execution_share == 0.0


def test_float_rounding_in_split_is_tolerated():
    [stats] = compute_latency_percentiles([trace(HOTKEY_A, 0.3, queue_ms=0.1, execution_ms=0.2)])
    assert stats.count == 1


def test_jsonl_lines_are_parsed_and_blank_lines_skipped():
    lines = [json.dumps(trace(HOTKEY_A, 10, queue_ms=4)) + "\n", "\n", "   ", json.dumps(trace(HOTKEY_A, 20))]
    assert compute_latency_percentiles(lines) == compute_latency_percentiles(
        [trace(HOTKEY_A, 10, queue_ms=4), trace(HOTKEY_A, 20)]
    )


def test_output_is_independent_of_input_order():
    rng = random.Random(1234)
    traces = []
    for _ in range(200):
        latency = rng.uniform(0, 500)
        traces.append(
            trace(rng.choice([HOTKEY_A, HOTKEY_B]), latency, queue_ms=latency * rng.random(),
                  timed_out=rng.random() < 0.2)
        )
    expected = compute_latency_percentiles(traces)
    shuffled = list(traces)
    rng.shuffle(shuffled)
    assert compute_latency_percentiles(shuffled) == expected
    assert render_latency_table_md(compute_latency_percentiles(shuffled)) == render_latency_table_md(expected)


def test_empty_input_yields_no_cohorts_and_header_only_table():
    assert compute_latency_percentiles([]) == []
    assert render_latency_table_md([]) == (
        "| cohort | count | timeout rate | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | queue % | execution % |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )


def test_render_table_rows():
    stats = compute_latency_percentiles(
        [trace(HOTKEY_A, 100, queue_ms=25, timed_out=True), trace(HOTKEY_A, 20, queue_ms=5)]
    )
    lines = render_latency_table_md(stats).splitlines()
    assert len(lines) == 3
    assert lines[2] == f"| {label(HOTKEY_A)} | 2 | 50.00% | 20.000 | 100.000 | 100.000 | 100.000 | 25.00% | 75.00% |"


def test_hotkeys_and_secrets_never_leak():
    traces = [
        trace(HOTKEY_A, 10, api_key=SECRET, headers={"authorization": "Bearer " + SECRET}),
        json.dumps(trace(HOTKEY_B, 20, password="hunter2")),
    ]
    stats = compute_latency_percentiles(traces)
    rendered = render_latency_table_md(stats) + repr(stats)
    for raw in (HOTKEY_A, HOTKEY_B, SECRET, "hunter2"):
        assert raw not in rendered


def test_errors_do_not_echo_hotkeys_or_secrets():
    bad_inputs = [
        trace(HOTKEY_A, "slow"),
        "{" + HOTKEY_A + SECRET,
        trace(HOTKEY_A, 10, queue_ms=20),
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError) as excinfo:
            compute_latency_percentiles([bad])
        assert HOTKEY_A not in str(excinfo.value)
        assert SECRET not in str(excinfo.value)


def test_stats_are_frozen():
    [stats] = compute_latency_percentiles([trace(HOTKEY_A, 1)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        stats.count = 2


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"latency_ms": 1}, "hotkey must be a non-empty string"),
        (trace("", 1), "hotkey must be a non-empty string"),
        (trace(HOTKEY_A, 1, cohort=7), "cohort must be a non-empty string"),
        ({"hotkey": HOTKEY_A}, "missing required field 'latency_ms'"),
        (trace(HOTKEY_A, True), "latency_ms must be a number"),
        (trace(HOTKEY_A, -1), "latency_ms must be finite and non-negative"),
        (trace(HOTKEY_A, float("nan")), "latency_ms must be finite and non-negative"),
        (trace(HOTKEY_A, float("inf")), "latency_ms must be finite and non-negative"),
        (trace(HOTKEY_A, 10, queue_ms=-1), "queue_ms must be finite and non-negative"),
        (trace(HOTKEY_A, 10, queue_ms=11), "queue_ms must not exceed latency_ms"),
        (trace(HOTKEY_A, 10, queue_ms=5, execution_ms=6), "must not exceed latency_ms"),
        (trace(HOTKEY_A, 10, timed_out="yes"), "timed_out must be a bool"),
        ("not json", "invalid JSON"),
        ("[1, 2]", "JSON line must be an object"),
    ],
)
def test_malformed_traces_raise_value_error(bad, message):
    with pytest.raises(ValueError, match=f"trace 1: .*{message}"):
        compute_latency_percentiles([trace(HOTKEY_A, 1), bad])


@pytest.mark.parametrize("traces", [None, "line", b"line", {"hotkey": HOTKEY_A}])
def test_non_iterable_input_raises_type_error(traces):
    with pytest.raises(TypeError):
        compute_latency_percentiles(traces)


def test_non_mapping_trace_raises_type_error():
    with pytest.raises(TypeError, match="trace 0"):
        compute_latency_percentiles([42])
