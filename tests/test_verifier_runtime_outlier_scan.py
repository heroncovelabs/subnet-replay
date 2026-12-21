import math
from types import SimpleNamespace

import pytest

from subnet_replay.verifier_runtime_outlier_scan import (
    median,
    render_scan_markdown,
    scan_runtime_outliers,
)

CMD = "pytest -q tests/test_smoke.py"


def _runs(command, durations):
    return [{"command": command, "duration_s": d} for d in durations]


def test_median_odd_even_and_empty():
    assert median([3, 1, 2]) == 2.0
    assert median([4, 1, 2, 3]) == 2.5
    with pytest.raises(ValueError):
        median([])


def test_flags_slow_run():
    report = scan_runtime_outliers(_runs(CMD, [1.0, 1.1, 0.9, 1.0, 1.2, 9.0]))
    scan = report.commands[0]
    assert scan.median_s == pytest.approx(1.05)
    assert [o.index for o in scan.outliers] == [5]
    assert scan.outliers[0].score > 3.5
    assert report.outlier_count == 1 and report.total_runs == 6


def test_fast_run_not_flagged():
    report = scan_runtime_outliers(_runs(CMD, [5.0, 5.1, 4.9, 5.0, 5.2, 0.01]))
    assert report.outlier_count == 0


def test_zero_mad_flags_any_slower_run():
    report = scan_runtime_outliers(_runs(CMD, [1, 1, 1, 1, 2]))
    scan = report.commands[0]
    assert scan.mad_s == 0
    assert [o.index for o in scan.outliers] == [4]
    assert math.isinf(scan.outliers[0].score)


def test_all_equal_no_outliers():
    assert scan_runtime_outliers(_runs(CMD, [2, 2, 2, 2, 2])).outlier_count == 0


def test_min_samples_skips_evaluation():
    report = scan_runtime_outliers(_runs(CMD, [1, 1, 1, 50]))
    assert not report.commands[0].evaluated
    assert report.outlier_count == 0
    report = scan_runtime_outliers(_runs(CMD, [1, 1, 1, 50]), min_samples=4)
    assert report.outlier_count == 1


def test_threshold_controls_sensitivity():
    data = _runs(CMD, [1.0, 1.1, 0.9, 1.0, 1.2, 1.6])
    assert scan_runtime_outliers(data, threshold=1.0).outlier_count == 2
    assert scan_runtime_outliers(data, threshold=3.5).outlier_count == 1
    assert scan_runtime_outliers(data, threshold=100).outlier_count == 0


def test_commands_grouped_sorted_independently():
    data = _runs("b", [1, 1, 1, 1, 9]) + _runs("a", [100, 100, 100, 100, 100])
    report = scan_runtime_outliers(data)
    assert [c.command for c in report.commands] == ["a", "b"]
    assert report.commands[0].outliers == ()
    assert report.commands[1].outliers[0].duration_s == 9.0


def test_object_inputs_and_strip():
    data = [SimpleNamespace(command=f" {CMD} ", duration_s=d) for d in (1, 1, 1, 1, 7)]
    report = scan_runtime_outliers(data)
    assert report.commands[0].command == CMD
    assert report.outlier_count == 1


def test_empty_input():
    report = scan_runtime_outliers([])
    assert report.commands == () and report.total_runs == 0


def test_deterministic():
    data = _runs(CMD, [1, 2, 1, 2, 1, 30])
    assert scan_runtime_outliers(data) == scan_runtime_outliers(list(data))


@pytest.mark.parametrize(
    "bad, exc",
    [
        ({"duration_s": 1}, ValueError),
        ({"command": CMD}, ValueError),
        ({"command": "  ", "duration_s": 1}, ValueError),
        ({"command": 3, "duration_s": 1}, ValueError),
        ({"command": CMD, "duration_s": "1"}, TypeError),
        ({"command": CMD, "duration_s": True}, TypeError),
        ({"command": CMD, "duration_s": -1}, ValueError),
        ({"command": CMD, "duration_s": float("nan")}, ValueError),
        ({"command": CMD, "duration_s": float("inf")}, ValueError),
        (object(), ValueError),
    ],
)
def test_invalid_runs(bad, exc):
    with pytest.raises(exc):
        scan_runtime_outliers([bad])


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"threshold": 0}, ValueError),
        ({"threshold": -1}, ValueError),
        ({"threshold": float("nan")}, ValueError),
        ({"threshold": "3"}, TypeError),
        ({"threshold": True}, TypeError),
        ({"min_samples": 0}, ValueError),
        ({"min_samples": 2.5}, TypeError),
        ({"min_samples": True}, TypeError),
    ],
)
def test_invalid_options(kwargs, exc):
    with pytest.raises(exc):
        scan_runtime_outliers([], **kwargs)


def test_markdown_render():
    report = scan_runtime_outliers(_runs("a|b", [1, 1, 1, 1, 9]) + _runs("short", [1]))
    text = render_scan_markdown(report)
    assert text.startswith("# Verifier runtime outlier scan\n")
    assert "- Slow outliers: 1" in text
    assert "a\\|b" in text
    assert "| a\\|b | 4 | 9.000 | inf |" in text
    assert "n/a (too few samples)" in text
    assert text.endswith("\n")


def test_markdown_empty():
    text = render_scan_markdown(scan_runtime_outliers([]))
    assert text.count("_None._") == 2
