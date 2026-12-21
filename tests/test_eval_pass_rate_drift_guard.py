import math

import pytest

from subnet_replay.eval_pass_rate_drift_guard import (
    DriftReport,
    EvalRun,
    detect_pass_rate_drift,
)


def _runs(*passed: int, total: int = 100, prefix: str = "public-repo") -> list[EvalRun]:
    return [EvalRun(f"{prefix}-{index}", count, total) for index, count in enumerate(passed)]


def test_stable_history_raises_no_alarm():
    report = detect_pass_rate_drift(_runs(90, 89, 91, 90, 88, 90, 89, 91))
    assert isinstance(report, DriftReport)
    assert len(report.checks) == 3
    assert not report.has_regression
    assert report.regressions == ()


def test_small_noisy_dip_is_not_flagged():
    report = detect_pass_rate_drift(_runs(90, 90, 90, 90, 90, 86))
    (check,) = report.checks
    assert check.delta < 0
    assert check.z_score > -report.z_critical
    assert not check.regression


def test_genuine_drop_is_flagged_with_expected_statistics():
    report = detect_pass_rate_drift(_runs(90, 90, 90, 90, 90, 70), alpha=0.01)
    (check,) = report.checks
    assert check.label == "public-repo-5"
    assert (check.baseline_passed, check.baseline_total) == (450, 500)
    assert (check.current_passed, check.current_total) == (70, 100)
    assert check.baseline_rate == pytest.approx(0.9)
    assert check.current_rate == pytest.approx(0.7)
    pooled = 520 / 600
    expected_z = -0.2 / math.sqrt(pooled * (1 - pooled) * (1 / 500 + 1 / 100))
    assert check.z_score == pytest.approx(expected_z)
    assert check.p_value < 0.01
    spread = math.sqrt(0.9 * 0.1 / 500 + 0.7 * 0.3 / 100)
    assert check.upper_bound == pytest.approx(-0.2 + report.z_critical * spread)
    assert check.lower_bound == pytest.approx(-0.2 - report.z_critical * spread)
    assert check.regression
    assert report.regressions == (check,)


def test_improvement_is_never_a_regression():
    report = detect_pass_rate_drift(_runs(60, 60, 60, 60, 60, 95))
    (check,) = report.checks
    assert check.z_score > 0
    assert check.p_value > 0.5
    assert not check.regression


def test_min_drop_suppresses_significant_but_tiny_regressions():
    runs = _runs(950, 950, 950, 950, 950, 930, total=1000, prefix="private-repo")
    strict = detect_pass_rate_drift(runs, alpha=0.05)
    assert strict.has_regression
    tolerant = detect_pass_rate_drift(runs, alpha=0.05, min_drop=0.05)
    assert not tolerant.has_regression


def test_rolling_windows_align_with_labels():
    runs = _runs(90, 90, 90, 70, 70, 70)
    report = detect_pass_rate_drift(runs, baseline_window=2, current_window=2, alpha=0.05)
    assert [check.label for check in report.checks] == ["public-repo-3", "public-repo-4", "public-repo-5"]
    first, second, third = report.checks
    assert (first.baseline_passed, first.current_passed) == (180, 160)
    assert (second.baseline_passed, second.current_passed) == (180, 140)
    assert (third.baseline_passed, third.current_passed) == (160, 140)
    assert second.regression


def test_saturated_windows_have_zero_z_score():
    report = detect_pass_rate_drift(_runs(100, 100, 100), baseline_window=2)
    (check,) = report.checks
    assert check.z_score == 0.0
    assert check.p_value == pytest.approx(0.5)
    assert not check.regression

    empty = detect_pass_rate_drift(_runs(0, 0, 0), baseline_window=2)
    assert empty.checks[0].z_score == 0.0


def test_short_history_yields_no_checks():
    assert detect_pass_rate_drift([]).checks == ()
    assert detect_pass_rate_drift(_runs(90, 90, 90)).checks == ()


def test_output_is_deterministic():
    runs = _runs(91, 88, 93, 90, 87, 75, 72, 89)
    assert detect_pass_rate_drift(runs) == detect_pass_rate_drift(list(runs))


def test_rejects_invalid_runs():
    with pytest.raises(TypeError):
        detect_pass_rate_drift("Graded")
    with pytest.raises(TypeError):
        detect_pass_rate_drift(iter(_runs(90)))
    with pytest.raises(TypeError):
        detect_pass_rate_drift([{"label": "public-repo", "passed": 1, "total": 2}])
    with pytest.raises(ValueError):
        detect_pass_rate_drift([EvalRun("  ", 1, 2)])
    with pytest.raises(TypeError):
        detect_pass_rate_drift([EvalRun("private-repo", True, 2)])
    with pytest.raises(TypeError):
        detect_pass_rate_drift([EvalRun("private-repo", 1, 2.0)])
    with pytest.raises(ValueError):
        detect_pass_rate_drift([EvalRun("private-repo", 0, 0)])
    with pytest.raises(ValueError):
        detect_pass_rate_drift([EvalRun("private-repo", 3, 2)])
    with pytest.raises(ValueError):
        detect_pass_rate_drift([EvalRun("private-repo", -1, 2)])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"baseline_window": 0}, ValueError),
        ({"current_window": -1}, ValueError),
        ({"baseline_window": 2.0}, TypeError),
        ({"current_window": True}, TypeError),
        ({"alpha": 0.0}, ValueError),
        ({"alpha": 0.5}, ValueError),
        ({"alpha": math.nan}, ValueError),
        ({"alpha": "0.05"}, TypeError),
        ({"min_drop": -0.1}, ValueError),
        ({"min_drop": 1.0}, ValueError),
        ({"min_drop": math.inf}, ValueError),
        ({"min_drop": None}, TypeError),
    ],
)
def test_rejects_invalid_parameters(kwargs, error):
    with pytest.raises(error):
        detect_pass_rate_drift(_runs(90, 90, 90), **kwargs)
