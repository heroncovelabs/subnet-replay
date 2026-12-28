import dataclasses
import math
from fractions import Fraction

import pytest

from subnet_replay.swarm_eval.run_comparator import (
    ComparisonResult,
    RunMetrics,
    compare_runs,
)


def run(name="r", total=100, accepted=90, wall=100.0, cost=10.0, unknown=0):
    return RunMetrics(
        name=name,
        total_jobs=total,
        accepted_jobs=accepted,
        wall_clock_s=wall,
        total_cost_usd=cost,
        unknown_cost_jobs=unknown,
    )


def test_identical_runs_promote():
    result = compare_runs(run("base"), run("cand"))
    assert result == ComparisonResult(
        baseline_name="base",
        candidate_name="cand",
        pass_rate_delta_pp=0.0,
        speedup_ratio=1.0,
        cost_ratio=1.0,
        regression_flags=(),
        verdict="promote",
    )


def test_improvement_promotes_with_ratios():
    base = run("base", accepted=80, wall=100.0, cost=20.0)
    cand = run("cand", accepted=90, wall=50.0, cost=18.0)
    result = compare_runs(base, cand)
    assert result.pass_rate_delta_pp == pytest.approx(10.0)
    assert result.speedup_ratio == pytest.approx(2.0)
    # cost per accepted: 0.25 -> 0.2
    assert result.cost_ratio == pytest.approx(0.8)
    assert result.regression_flags == ()
    assert result.verdict == "promote"


def test_pass_rate_delta_is_exact_in_percentage_points():
    base = run(total=3, accepted=2)
    cand = run(total=3, accepted=1)
    result = compare_runs(base, cand, max_pass_drop_pp=100.0)
    # exact: (1/3 - 2/3) * 100 == -100/3, rounded once to float
    assert result.pass_rate_delta_pp == float(-Fraction(100, 3))


def test_pass_drop_exactly_at_limit_is_not_a_regression():
    base = run(total=100, accepted=90)
    cand = run(total=100, accepted=88)
    result = compare_runs(base, cand)
    assert result.pass_rate_delta_pp == pytest.approx(-2.0)
    assert "pass_rate_regression" not in result.regression_flags
    assert result.verdict != "reject"


def test_pass_drop_above_limit_rejects():
    base = run(total=100, accepted=90)
    cand = run(total=100, accepted=87)
    result = compare_runs(base, cand)
    assert result.regression_flags[0] == "pass_rate_regression"
    assert result.verdict == "reject"


def test_custom_max_pass_drop_threshold():
    base = run(total=100, accepted=90)
    cand = run(total=100, accepted=87)
    result = compare_runs(base, cand, max_pass_drop_pp=3.0)
    assert "pass_rate_regression" not in result.regression_flags
    assert result.verdict != "reject"


def test_zero_max_pass_drop_flags_any_drop():
    base = run(total=100, accepted=90)
    cand = run(total=100, accepted=89)
    result = compare_runs(base, cand, max_pass_drop_pp=0.0)
    assert result.regression_flags[0] == "pass_rate_regression"
    assert result.verdict == "reject"


def test_negative_max_pass_drop_rejected():
    with pytest.raises(ValueError):
        compare_runs(run(), run(), max_pass_drop_pp=-1.0)


def test_slower_wall_clock_holds():
    result = compare_runs(run(wall=10.0), run(wall=20.0))
    assert result.regression_flags == ("slower_wall_clock",)
    assert result.speedup_ratio == pytest.approx(0.5)
    assert result.verdict == "hold"


def test_zero_candidate_wall_clock_has_no_speedup_ratio():
    result = compare_runs(run(wall=10.0), run(wall=0.0))
    assert result.speedup_ratio is None
    assert result.regression_flags == ()
    assert result.verdict == "promote"


def test_zero_baseline_wall_clock_gives_zero_speedup():
    result = compare_runs(run(wall=0.0), run(wall=5.0))
    assert result.speedup_ratio == 0.0
    assert result.regression_flags == ("slower_wall_clock",)


def test_higher_cost_per_accepted_holds():
    base = run(accepted=50, cost=10.0)
    cand = run(accepted=50, cost=15.0)
    result = compare_runs(base, cand)
    assert result.cost_ratio == pytest.approx(1.5)
    assert result.regression_flags == ("higher_cost_per_accepted",)
    assert result.verdict == "hold"


def test_cost_per_accepted_compares_per_accepted_not_total():
    # total cost rose, but cost per accepted job fell
    base = run(accepted=50, cost=10.0)
    cand = run(accepted=100, cost=15.0)
    result = compare_runs(base, cand)
    # cost per accepted: 0.2 -> 0.15
    assert result.cost_ratio == pytest.approx(0.75)
    assert result.regression_flags == ()


def test_zero_accepted_candidate_has_no_cost_ratio():
    base = run(accepted=90, cost=10.0)
    cand = run(accepted=0, cost=10.0)
    result = compare_runs(base, cand, max_pass_drop_pp=100.0)
    assert result.cost_ratio is None
    assert "higher_cost_per_accepted" not in result.regression_flags


def test_zero_accepted_baseline_has_no_cost_ratio():
    base = run(accepted=0, cost=10.0)
    cand = run(accepted=50, cost=10.0)
    result = compare_runs(base, cand)
    assert result.cost_ratio is None
    assert "higher_cost_per_accepted" not in result.regression_flags


def test_zero_baseline_cost_per_accepted_has_no_cost_ratio_but_flags_increase():
    base = run(accepted=50, cost=0.0)
    cand = run(accepted=50, cost=5.0)
    result = compare_runs(base, cand)
    assert result.cost_ratio is None
    assert result.regression_flags == ("higher_cost_per_accepted",)


def test_both_zero_cost_gives_no_ratio_and_no_flag():
    base = run(accepted=50, cost=0.0)
    cand = run(accepted=50, cost=0.0)
    result = compare_runs(base, cand)
    assert result.cost_ratio is None
    assert result.regression_flags == ()


def test_unknown_cost_jobs_never_fabricates_cost_ratio():
    base = run(cost=10.0)
    cand = run(cost=0.0, unknown=3)
    result = compare_runs(base, cand)
    assert result.cost_ratio is None
    assert result.regression_flags == ("incomplete_cost_coverage",)
    assert result.verdict == "hold"


def test_unknown_cost_on_baseline_side_is_incomplete():
    base = run(cost=10.0, unknown=1)
    cand = run(cost=10.0)
    result = compare_runs(base, cand)
    assert result.cost_ratio is None
    assert result.regression_flags == ("incomplete_cost_coverage",)


def test_none_cost_is_incomplete_coverage():
    base = run(cost=None)
    cand = run(cost=10.0)
    result = compare_runs(base, cand)
    assert result.cost_ratio is None
    assert result.regression_flags == ("incomplete_cost_coverage",)


def test_both_sides_unknown_cost_reports_incomplete_once():
    result = compare_runs(run(cost=None), run(cost=None, unknown=5))
    assert result.cost_ratio is None
    assert result.regression_flags == ("incomplete_cost_coverage",)


def test_pass_regression_takes_reject_over_other_flags():
    base = run(total=100, accepted=90, wall=10.0, cost=10.0)
    cand = run(total=100, accepted=50, wall=20.0, cost=40.0, unknown=1)
    result = compare_runs(base, cand)
    assert result.regression_flags == (
        "pass_rate_regression",
        "slower_wall_clock",
        "incomplete_cost_coverage",
    )
    assert result.verdict == "reject"


def test_flag_order_is_deterministic():
    base = run(total=100, accepted=90, wall=10.0, cost=10.0)
    cand = run(total=100, accepted=80, wall=20.0, cost=50.0)
    first = compare_runs(base, cand)
    second = compare_runs(base, cand)
    assert first == second
    assert first.regression_flags == (
        "pass_rate_regression",
        "slower_wall_clock",
        "higher_cost_per_accepted",
    )


def test_zero_total_jobs_does_not_divide_by_zero():
    base = run(total=0, accepted=0)
    cand = run(total=0, accepted=0)
    result = compare_runs(base, cand)
    assert result.pass_rate_delta_pp == 0.0
    assert result.cost_ratio is None
    assert result.verdict == "promote"


def test_zero_total_baseline_against_nonzero_candidate():
    base = run(total=0, accepted=0)
    cand = run(total=10, accepted=10)
    result = compare_runs(base, cand)
    assert result.pass_rate_delta_pp == pytest.approx(100.0)
    assert result.regression_flags == ()


def test_names_are_carried_through():
    result = compare_runs(run("alpha"), run("beta"))
    assert result.baseline_name == "alpha"
    assert result.candidate_name == "beta"


def test_result_types():
    result = compare_runs(run(), run(wall=50.0))
    assert isinstance(result.pass_rate_delta_pp, float)
    assert isinstance(result.speedup_ratio, float)
    assert isinstance(result.regression_flags, tuple)
    assert result.verdict in {"promote", "hold", "reject"}


def test_dataclasses_are_frozen():
    metrics = run()
    with pytest.raises(dataclasses.FrozenInstanceError):
        metrics.name = "other"  # type: ignore[misc]
    result = compare_runs(metrics, run())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.verdict = "reject"  # type: ignore[misc]


def test_run_metrics_default_unknown_cost_jobs_is_zero():
    metrics = RunMetrics("n", 1, 1, 1.0, 1.0)
    assert metrics.unknown_cost_jobs == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total": -1, "accepted": 0},
        {"total": 5, "accepted": -1},
        {"total": 5, "accepted": 6},
        {"unknown": -1},
        {"unknown": 101},
        {"wall": -1.0},
        {"wall": math.nan},
        {"wall": math.inf},
        {"cost": -0.5},
        {"cost": math.nan},
    ],
)
def test_invalid_run_metrics_rejected(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)
