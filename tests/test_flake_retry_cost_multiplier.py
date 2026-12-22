import dataclasses
import math

import pytest

from subnet_replay.flake_retry_cost_multiplier import (
    FlakeCost,
    calculate_flake_retry_cost,
)


def run(run_id, passed, seconds=1.0, command="pytest -q", cohort="public repo"):
    return {
        "cohort_id": cohort,
        "run_id": run_id,
        "command": command,
        "passed": passed,
        "wall_seconds": seconds,
    }


LEDGER = [
    run("a", False, 4.0),
    run("a", True, 6.0),
    run("b", True, 10.0),
    run("c", False, 3.0, command="npm test", cohort="private repo"),
    run("c", False, 3.0, command="npm test", cohort="private repo"),
    run("d", False, 1.0, command="go test ./...", cohort="private repo"),
    run("d", False, 2.0, command="go test ./...", cohort="private repo"),
    run("d", True, 5.0, command="go test ./...", cohort="private repo"),
]


def test_overall_cost():
    overall = calculate_flake_retry_cost(LEDGER).overall
    assert overall == FlakeCost("", 8, 4, 2, 34.0, 7.0, 2.0, 34.0 / 27.0)
    assert overall.flake_rate == 0.5


def test_cohorts_are_sorted_and_costed_separately():
    report = calculate_flake_retry_cost(LEDGER)
    assert report.cohorts == (
        FlakeCost("private repo", 5, 2, 1, 14.0, 3.0, 2.5, 14.0 / 11.0),
        FlakeCost("public repo", 3, 2, 1, 20.0, 4.0, 1.5, 1.25),
    )


def test_commands_rank_by_wasted_time_and_flag_unstable_ones():
    report = calculate_flake_retry_cost(LEDGER)
    assert [(c.name, c.wasted_wall_seconds) for c in report.commands] == [
        ("pytest -q", 4.0),
        ("go test ./...", 3.0),
        ("npm test", 0.0),
    ]
    assert report.unstable_commands == ("pytest -q", "go test ./...")


def test_consistent_failure_is_not_a_flake():
    report = calculate_flake_retry_cost([run("a", False), run("a", False)])
    assert report.unstable_commands == ()
    assert report.overall.retry_multiplier == 2.0
    assert report.overall.wasted_wall_seconds == 0.0
    assert report.overall.wall_time_multiplier == 1.0


@pytest.mark.parametrize(
    "other",
    [
        run("b", True),
        run("a", True, command="npm test"),
        run("a", True, cohort="private repo"),
    ],
)
def test_outcomes_in_different_runs_do_not_make_a_flake(other):
    report = calculate_flake_retry_cost([run("a", False), other])
    assert report.overall.verification_runs == 2
    assert report.overall.flaky_runs == 0


def test_pass_then_fail_is_also_flaky():
    report = calculate_flake_retry_cost([run(1, True, 2.0), run(1, False, 3.0)])
    assert report.overall.flaky_runs == 1
    assert report.overall.wasted_wall_seconds == 3.0


def test_record_order_does_not_change_report():
    assert calculate_flake_retry_cost(reversed(LEDGER)) == calculate_flake_retry_cost(LEDGER)


def test_empty_records():
    report = calculate_flake_retry_cost([])
    assert report.overall == FlakeCost("", 0, 0, 0, 0.0, 0.0, None, None)
    assert report.overall.flake_rate is None
    assert report.cohorts == report.commands == ()


def test_zero_useful_time_has_no_wall_time_multiplier():
    report = calculate_flake_retry_cost([run("a", False, 2.0), run("a", True, 0)])
    assert report.overall.wall_time_multiplier is None


def test_wasted_seconds_sum_is_exact():
    ledger = [run("a", False, 0.1) for _ in range(10)] + [run("a", True)]
    assert calculate_flake_retry_cost(ledger).overall.wasted_wall_seconds == 1.0


def test_report_is_frozen():
    report = calculate_flake_retry_cost(LEDGER)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.overall = None


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("cohort_id", "", ValueError),
        ("cohort_id", 1, TypeError),
        ("run_id", "", ValueError),
        ("run_id", True, TypeError),
        ("run_id", 1.5, TypeError),
        ("command", "", ValueError),
        ("command", None, TypeError),
        ("passed", 1, TypeError),
        ("wall_seconds", "1", TypeError),
        ("wall_seconds", False, TypeError),
        ("wall_seconds", -1, ValueError),
        ("wall_seconds", math.nan, ValueError),
        ("wall_seconds", math.inf, ValueError),
    ],
)
def test_invalid_field_raises(field, value, error):
    with pytest.raises(error, match=field):
        calculate_flake_retry_cost([dict(run("a", True), **{field: value})])


@pytest.mark.parametrize("field", ["cohort_id", "run_id", "command", "passed", "wall_seconds"])
def test_missing_field_raises(field):
    record = run("a", True)
    del record[field]
    with pytest.raises(ValueError, match=field):
        calculate_flake_retry_cost([record])


def test_non_mapping_record_raises():
    with pytest.raises(TypeError):
        calculate_flake_retry_cost(["pytest -q"])
