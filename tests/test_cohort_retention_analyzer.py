import dataclasses
from types import SimpleNamespace

import pytest

from subnet_replay.cohort_retention_analyzer import (
    CohortRetentionReport,
    analyzeCohortRetention,
)


def test_reports_retention_against_baseline_and_previous_window():
    [report] = analyzeCohortRetention(
        [{"cohort_id": "c1", "windows": [["a", "b", "c", "d"], ["a", "b", "c"], ["a", "c", "x"], ["c"]]}]
    )
    assert report == CohortRetentionReport(
        cohort_id="c1",
        baseline_size=4,
        window_count=4,
        retained_counts=(4, 3, 2, 1),
        retained_shares=(1.0, 0.75, 0.5, 0.25),
        step_shares=(0.75, 2 / 3, 0.5),
    )
    assert report.final_retained_share == 0.25


def test_newcomers_are_not_counted_and_members_can_return():
    [report] = analyzeCohortRetention(
        [{"cohort_id": "c", "windows": [["a", "b"], ["z", "y"], ["a", "b", "z"]]}]
    )
    assert report.retained_counts == (2, 0, 2)
    assert report.retained_shares == (1.0, 0.0, 1.0)
    assert report.step_shares == (0.0, None)


def test_single_window_cohort():
    [report] = analyzeCohortRetention([{"cohort_id": "solo", "windows": [[1, 2, 3]]}])
    assert report.window_count == 1
    assert report.retained_counts == (3,)
    assert report.retained_shares == (1.0,)
    assert report.step_shares == ()
    assert report.final_retained_share == 1.0


def test_empty_baseline_yields_undefined_shares():
    [report] = analyzeCohortRetention([{"cohort_id": "empty", "windows": [[], ["a"]]}])
    assert report.baseline_size == 0
    assert report.retained_counts == (0, 0)
    assert report.retained_shares == (None, None)
    assert report.step_shares == (None,)
    assert report.final_retained_share is None


def test_duplicate_members_within_a_window_count_once():
    [report] = analyzeCohortRetention(
        [{"cohort_id": "dup", "windows": [["a", "a", "b"], ("b", "b")]}]
    )
    assert report.baseline_size == 2
    assert report.retained_counts == (2, 1)
    assert report.retained_shares == (1.0, 0.5)


def test_accepts_objects_generators_and_preserves_input_order():
    cohorts = (
        c
        for c in [
            SimpleNamespace(cohort_id="zeta", windows=iter([{"m1"}, {"m1"}])),
            {"cohort_id": "alpha", "windows": [[7, 8], [8]], "extra": "ignored"},
        ]
    )
    reports = analyzeCohortRetention(cohorts)
    assert [r.cohort_id for r in reports] == ["zeta", "alpha"]
    assert reports[0].retained_shares == (1.0, 1.0)
    assert reports[1].retained_shares == (1.0, 0.5)


def test_results_are_deterministic_and_independent_of_member_order():
    first = analyzeCohortRetention([{"cohort_id": "c", "windows": [["a", "b", "c"], ["c", "a"]]}])
    second = analyzeCohortRetention([{"cohort_id": "c", "windows": [["c", "b", "a"], ["a", "c"]]}])
    assert first == second
    assert first[0].retained_shares == (1.0, 2 / 3)


def test_empty_input_returns_empty_list():
    assert analyzeCohortRetention([]) == []


def test_report_is_frozen():
    [report] = analyzeCohortRetention([{"cohort_id": "c", "windows": [["a"]]}])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.baseline_size = 5


@pytest.mark.parametrize("cohorts", [None, "abc", b"abc", {"cohort_id": "c"}, 42])
def test_rejects_non_iterable_cohorts(cohorts):
    with pytest.raises(TypeError):
        analyzeCohortRetention(cohorts)


@pytest.mark.parametrize("cohort", [None, "c", 3, 1.5])
def test_rejects_non_object_cohort(cohort):
    with pytest.raises(TypeError, match="cohort 0"):
        analyzeCohortRetention([cohort])


@pytest.mark.parametrize(
    ("cohort", "error", "message"),
    [
        ({"windows": [["a"]]}, ValueError, "missing required field 'cohort_id'"),
        ({"cohort_id": "c"}, ValueError, "missing required field 'windows'"),
        ({"cohort_id": 5, "windows": [["a"]]}, TypeError, "cohort_id must be a string"),
        ({"cohort_id": "  ", "windows": [["a"]]}, ValueError, "non-empty"),
        ({"cohort_id": "c", "windows": []}, ValueError, "must not be empty"),
        ({"cohort_id": "c", "windows": "ab"}, TypeError, "windows must be an iterable"),
        ({"cohort_id": "c", "windows": [["a"], "ab"]}, TypeError, "window 1 must be an iterable"),
        ({"cohort_id": "c", "windows": [["a"], {"a": 1}]}, TypeError, "window 1 must be an iterable"),
        ({"cohort_id": "c", "windows": [["a", True]]}, TypeError, "members must be strings or ints"),
        ({"cohort_id": "c", "windows": [["a", 1.5]]}, TypeError, "members must be strings or ints"),
        ({"cohort_id": "c", "windows": [["a", None]]}, TypeError, "members must be strings or ints"),
    ],
)
def test_rejects_invalid_cohort_fields(cohort, error, message):
    with pytest.raises(error, match=message):
        analyzeCohortRetention([cohort])


def test_rejects_duplicate_cohort_ids():
    with pytest.raises(ValueError, match="cohort 1: duplicate cohort_id 'c'"):
        analyzeCohortRetention(
            [{"cohort_id": "c", "windows": [["a"]]}, {"cohort_id": "c", "windows": [["b"]]}]
        )
