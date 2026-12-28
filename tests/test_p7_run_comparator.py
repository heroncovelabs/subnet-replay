import dataclasses

import pytest

from subnet_replay.swarm_eval.run_comparator import (
    ComparisonResult,
    RunMetrics,
    compare_runs,
)


def run(name="base", total=100, accepted=80, wall=100.0, cost=8.0, unknown=0):
    return RunMetrics(name, total, accepted, wall, cost, unknown)


def test_identical_runs_promote():
    result = compare_runs(run(), run(name="cand"))
    assert result == ComparisonResult(
        baseline_name="base",
        candidate_name="cand",
        pass_rate_delta_pp=0.0,
        speedup_ratio=1.0,
        cost_ratio=1.0,
        regression_flags=(),
        verdict="promote",
    )


def test_better_candidate_promotes_with_ratios():
    result = compare_runs(run(), run(accepted=90, wall=50.0, cost=4.5))
    assert result.pass_rate_delta_pp == 10.0
    assert result.speedup_ratio == 2.0
    assert result.cost_ratio == pytest.approx(0.5)
    assert result.regression_flags == ()
    assert result.verdict == "promote"


def test_pass_rate_delta_is_exact():
    # 1/3 - 1/6 in floats would accumulate rounding; the delta is exact.
    result = compare_runs(run(total=6, accepted=1), run(total=3, accepted=1))
    assert result.pass_rate_delta_pp == 100 / 6


def test_pass_drop_at_limit_is_not_a_regression():
    result = compare_runs(
        run(total=50, accepted=25, cost=2.5), run(total=50, accepted=24, cost=2.4)
    )
    assert result.pass_rate_delta_pp == -2.0
    assert "pass_rate_regression" not in result.regression_flags
    assert result.verdict == "promote"


def test_pass_drop_beyond_limit_rejects():
    result = compare_runs(run(accepted=80), run(accepted=77, wall=50.0, cost=7.0))
    assert result.pass_rate_delta_pp == -3.0
    assert result.regression_flags == ("pass_rate_regression",)
    assert result.verdict == "reject"


def test_custom_max_pass_drop():
    baseline, candidate = run(accepted=80), run(accepted=79, cost=7.0)
    assert compare_runs(baseline, candidate).verdict == "promote"
    strict = compare_runs(baseline, candidate, max_pass_drop_pp=0.5)
    assert strict.regression_flags == ("pass_rate_regression",)
    assert strict.verdict == "reject"


def test_slower_wall_clock_holds():
    result = compare_runs(run(), run(wall=125.0))
    assert result.speedup_ratio == 0.8
    assert result.regression_flags == ("slower_wall_clock",)
    assert result.verdict == "hold"


def test_higher_cost_per_accepted_holds():
    result = compare_runs(run(), run(cost=12.0))
    assert result.cost_ratio == pytest.approx(1.5)
    assert result.regression_flags == ("higher_cost_per_accepted",)
    assert result.verdict == "hold"


def test_cost_is_normalised_per_accepted_job():
    # Candidate spends more in total but less per accepted job.
    result = compare_runs(run(accepted=40, cost=8.0), run(accepted=80, cost=12.0))
    assert result.cost_ratio == pytest.approx(0.75)
    assert "higher_cost_per_accepted" not in result.regression_flags


def test_zero_candidate_wall_clock_gives_no_speedup():
    result = compare_runs(run(), run(wall=0.0))
    assert result.speedup_ratio is None
    assert "slower_wall_clock" not in result.regression_flags


def test_zero_baseline_wall_clock_is_slower():
    result = compare_runs(run(wall=0.0), run(wall=10.0))
    assert result.speedup_ratio == 0.0
    assert result.regression_flags == ("slower_wall_clock",)


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_unknown_cost_jobs_never_fabricate_ratio(side):
    partial = run(cost=0.0, unknown=5)
    runs = {"baseline": run(), "candidate": run()}
    runs[side] = partial
    result = compare_runs(runs["baseline"], runs["candidate"])
    assert result.cost_ratio is None
    assert result.regression_flags == ("incomplete_cost_coverage",)
    assert result.verdict == "hold"


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_missing_total_cost_is_incomplete(side):
    runs = {"baseline": run(), "candidate": run()}
    runs[side] = run(cost=None)
    result = compare_runs(runs["baseline"], runs["candidate"])
    assert result.cost_ratio is None
    assert "higher_cost_per_accepted" not in result.regression_flags
    assert result.regression_flags == ("incomplete_cost_coverage",)


def test_zero_accepted_jobs_gives_no_cost_ratio():
    result = compare_runs(run(accepted=0), run(accepted=0))
    assert result.cost_ratio is None
    assert result.pass_rate_delta_pp == 0.0
    assert result.regression_flags == ()


def test_zero_baseline_cost_gives_no_ratio_but_flags_higher_cost():
    result = compare_runs(run(cost=0.0), run(cost=1.0))
    assert result.cost_ratio is None
    assert result.regression_flags == ("higher_cost_per_accepted",)


def test_both_zero_cost_is_not_a_regression():
    result = compare_runs(run(cost=0.0), run(cost=0.0))
    assert result.cost_ratio is None
    assert result.regression_flags == ()
    assert result.verdict == "promote"


def test_empty_runs_do_not_divide_by_zero():
    empty = run(total=0, accepted=0, wall=0.0, cost=0.0)
    result = compare_runs(empty, empty)
    assert result.pass_rate_delta_pp == 0.0
    assert result.speedup_ratio is None
    assert result.cost_ratio is None
    assert result.verdict == "promote"


def test_all_flags_in_fixed_order_and_reject_wins():
    result = compare_runs(
        run(cost=None),
        run(accepted=50, wall=200.0, cost=9.0),
    )
    assert result.regression_flags == (
        "pass_rate_regression",
        "slower_wall_clock",
        "incomplete_cost_coverage",
    )
    assert result.verdict == "reject"

    result = compare_runs(run(), run(accepted=50, wall=200.0, cost=9.0))
    assert result.regression_flags == (
        "pass_rate_regression",
        "slower_wall_clock",
        "higher_cost_per_accepted",
    )


def test_comparison_is_deterministic():
    baseline, candidate = run(), run(accepted=70, wall=150.0, cost=None)
    assert compare_runs(baseline, candidate) == compare_runs(baseline, candidate)


def test_dataclasses_are_frozen():
    metrics = run()
    result = compare_runs(metrics, metrics)
    with pytest.raises(dataclasses.FrozenInstanceError):
        metrics.accepted_jobs = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.verdict = "reject"


def test_unknown_cost_jobs_defaults_to_zero():
    assert RunMetrics("r", 1, 1, 1.0, 1.0).unknown_cost_jobs == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total": -1, "accepted": 0},
        {"accepted": -1},
        {"accepted": 101},
        {"unknown": 101},
        {"unknown": -1},
        {"wall": -1.0},
        {"wall": float("nan")},
        {"cost": -0.01},
        {"cost": float("inf")},
        {"total": 1.5, "accepted": 1},
    ],
)
def test_invalid_metrics_raise(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


@pytest.mark.parametrize("limit", [-1.0, float("nan")])
def test_invalid_max_pass_drop_raises(limit):
    with pytest.raises(ValueError):
        compare_runs(run(), run(), max_pass_drop_pp=limit)
