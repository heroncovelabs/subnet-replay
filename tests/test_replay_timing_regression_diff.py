import json
import math
from types import SimpleNamespace

import pytest

from subnet_replay.replay_timing_regression_diff import (
    DEFAULT_FAIL_PCT,
    DEFAULT_WARN_PCT,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    RegressionThresholds,
    TimingRegressionReport,
    diff_replay_timings,
    render_markdown,
)


def _samples(task_id, *durations):
    return [{"task_id": task_id, "duration_s": d} for d in durations]


def test_default_thresholds():
    t = RegressionThresholds()
    assert (t.warn_pct, t.fail_pct, t.min_samples) == (DEFAULT_WARN_PCT, DEFAULT_FAIL_PCT, 1)


def test_classifies_ok_warn_fail_using_medians():
    baseline = _samples("steady", 10, 10, 10) + _samples("slower", 10, 10, 10) + _samples("broken", 10, 10, 10)
    candidate = (
        _samples("steady", 10.5, 10, 100)  # median 10.5 -> +5%
        + _samples("slower", 11.5, 11.5, 1)  # median 11.5 -> +15%
        + _samples("broken", 20, 20, 20)  # median 20 -> +100%
    )
    report = diff_replay_timings(baseline, candidate)
    by_id = {d.task_id: d for d in report.tasks}
    assert by_id["steady"].status == STATUS_OK
    assert by_id["steady"].growth_pct == pytest.approx(5.0)
    assert by_id["slower"].status == STATUS_WARN
    assert by_id["slower"].growth_pct == pytest.approx(15.0)
    assert by_id["broken"].status == STATUS_FAIL
    assert by_id["broken"].delta_s == pytest.approx(10.0)
    assert [d.task_id for d in report.tasks] == ["broken", "slower", "steady"]
    assert [d.task_id for d in report.regressions] == ["broken", "slower"]
    assert [d.task_id for d in report.failures] == ["broken"]
    assert report.passed is False


def test_even_sample_count_uses_mean_of_middle_pair():
    report = diff_replay_timings(_samples("t", 1, 3), _samples("t", 2, 4, 6, 8))
    (diff,) = report.tasks
    assert diff.baseline_median_s == 2.0
    assert diff.candidate_median_s == 5.0
    assert diff.baseline_samples == 2 and diff.candidate_samples == 4


def test_growth_equal_to_threshold_does_not_cross():
    thresholds = RegressionThresholds(warn_pct=25, fail_pct=50)
    report = diff_replay_timings(
        _samples("a", 4.0) + _samples("b", 2.0),
        _samples("a", 5.0) + _samples("b", 3.0),
        thresholds,
    )
    by_id = {d.task_id: d for d in report.tasks}
    assert by_id["a"].growth_pct == 25.0
    assert by_id["a"].status == STATUS_OK
    assert by_id["b"].growth_pct == 50.0
    assert by_id["b"].status == STATUS_WARN
    assert report.passed is True


def test_speedups_are_ok_and_negative():
    report = diff_replay_timings(_samples("fast", 10), _samples("fast", 5))
    (diff,) = report.tasks
    assert diff.growth_pct == pytest.approx(-50.0)
    assert diff.status == STATUS_OK
    assert report.regressions == ()
    assert report.passed


def test_added_removed_and_skipped_tasks():
    thresholds = RegressionThresholds(min_samples=2)
    baseline = _samples("gone", 1, 1) + _samples("thin", 1) + _samples("kept", 1, 1)
    candidate = _samples("new", 1, 1) + _samples("thin", 9, 9) + _samples("kept", 1, 1)
    report = diff_replay_timings(baseline, candidate, thresholds)
    assert report.added == ("new",)
    assert report.removed == ("gone",)
    assert report.skipped == ("thin",)
    assert [d.task_id for d in report.tasks] == ["kept"]


def test_ties_in_growth_sorted_by_task_id():
    baseline = _samples("zeta", 1) + _samples("alpha", 2)
    candidate = _samples("zeta", 2) + _samples("alpha", 4)
    report = diff_replay_timings(baseline, candidate)
    assert [d.task_id for d in report.tasks] == ["alpha", "zeta"]


def test_accepts_objects_generators_and_strips_task_ids():
    baseline = (SimpleNamespace(task_id=" job-1 ", duration_s=4) for _ in range(3))
    candidate = [SimpleNamespace(task_id="job-1", duration_s=5.0)]
    report = diff_replay_timings(baseline, candidate)
    (diff,) = report.tasks
    assert diff.task_id == "job-1"
    assert diff.growth_pct == pytest.approx(25.0)
    assert diff.status == STATUS_WARN


def test_empty_inputs_produce_empty_passing_report():
    report = diff_replay_timings([], [])
    assert report == TimingRegressionReport(thresholds=RegressionThresholds())
    assert report.passed


def test_deterministic_regardless_of_input_order():
    baseline = _samples("a", 1, 2, 3) + _samples("b", 5, 5) + _samples("c", 4)
    candidate = _samples("a", 3, 2, 4) + _samples("b", 9, 9) + _samples("d", 1)
    first = diff_replay_timings(baseline, candidate)
    second = diff_replay_timings(list(reversed(baseline)), list(reversed(candidate)))
    assert first == second
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(second.to_dict(), sort_keys=True)


def test_to_dict_is_json_friendly():
    report = diff_replay_timings(_samples("t", 2), _samples("t", 3), RegressionThresholds(5, 20, 1))
    data = report.to_dict()
    assert data == {
        "thresholds": {"warn_pct": 5.0, "fail_pct": 20.0, "min_samples": 1},
        "passed": False,
        "tasks": [
            {
                "task_id": "t",
                "baseline_median_s": 2.0,
                "candidate_median_s": 3.0,
                "baseline_samples": 1,
                "candidate_samples": 1,
                "delta_s": 1.0,
                "growth_pct": 50.0,
                "status": STATUS_FAIL,
            }
        ],
        "added": [],
        "removed": [],
        "skipped": [],
    }
    json.dumps(data)


def test_render_markdown_lists_regressions_and_signature():
    baseline = _samples("slow", 10) + _samples("gone", 1)
    candidate = _samples("slow", 20) + _samples("new", 1)
    text = render_markdown(diff_replay_timings(baseline, candidate))
    assert "Result: **FAIL**" in text
    assert "| slow | fail | 10.000 | 20.000 | +100.0% |" in text
    assert "Added tasks: new" in text
    assert "Removed tasks: gone" in text
    assert text.rstrip().endswith("The Ormas team")
    assert render_markdown(diff_replay_timings(baseline, candidate)) == text


def test_render_markdown_without_regressions():
    text = render_markdown(diff_replay_timings(_samples("t", 1), _samples("t", 1)))
    assert "Result: **PASS**" in text
    assert "No task median grew beyond the warn threshold." in text
    assert "Skipped tasks" not in text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warn_pct": -1},
        {"fail_pct": math.inf},
        {"warn_pct": math.nan},
        {"warn_pct": True},
        {"warn_pct": "10"},
        {"warn_pct": 30, "fail_pct": 20},
        {"min_samples": 0},
        {"min_samples": 1.5},
        {"min_samples": True},
    ],
)
def test_invalid_thresholds_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        RegressionThresholds(**kwargs)


def test_invalid_thresholds_type_raises_type_error():
    with pytest.raises(TypeError):
        diff_replay_timings([], [], {"warn_pct": 10})


@pytest.mark.parametrize("bad", [None, "samples", b"samples", {"task_id": "t"}, 42])
def test_invalid_sample_collections_raise_type_error(bad):
    with pytest.raises(TypeError):
        diff_replay_timings(bad, [])
    with pytest.raises(TypeError):
        diff_replay_timings([], bad)


@pytest.mark.parametrize("bad", [None, 3, "t", ("t", 1.0)])
def test_invalid_sample_shape_raises_type_error(bad):
    with pytest.raises(TypeError):
        diff_replay_timings([bad], [])


@pytest.mark.parametrize(
    "sample",
    [
        {"duration_s": 1.0},
        {"task_id": "t"},
        {"task_id": None, "duration_s": 1.0},
        {"task_id": "   ", "duration_s": 1.0},
        {"task_id": 7, "duration_s": 1.0},
        {"task_id": "t", "duration_s": 0},
        {"task_id": "t", "duration_s": -1.5},
        {"task_id": "t", "duration_s": math.nan},
        {"task_id": "t", "duration_s": math.inf},
        {"task_id": "t", "duration_s": True},
        {"task_id": "t", "duration_s": "1.0"},
    ],
)
def test_invalid_sample_fields_raise_value_error(sample):
    with pytest.raises(ValueError):
        diff_replay_timings([], [sample])


def test_error_message_names_side_and_index():
    with pytest.raises(ValueError, match="candidate sample 1: duration_s"):
        diff_replay_timings([], _samples("t", 1.0, -2.0))
