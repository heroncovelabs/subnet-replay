"""Deterministic tests for the retry survival curve analyzer."""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from subnet_replay.retry_survival_curve import (
    DEFAULT_MAX_ATTEMPTS,
    RetrySurvivalCurve,
    SurvivalPoint,
    analyzeRetrySurvivalCurve,
)


def _attempt(task_id, attempt_index, accepted, **extra):
    return {"task_id": task_id, "attempt_index": attempt_index, "accepted": accepted, **extra}


def _ledger():
    # Graded public repo and private repo tasks with known first acceptances.
    return [
        _attempt("public-repo-1", 1, True),
        _attempt("public-repo-2", 1, False),
        _attempt("public-repo-2", 2, True),
        _attempt("public-repo-3", 1, False),
        _attempt("public-repo-3", 2, False),
        _attempt("public-repo-3", 3, True),
        _attempt("private-repo-1", 1, False),
        _attempt("private-repo-1", 2, False),
        _attempt("private-repo-1", 3, False),
        _attempt("private-repo-2", 1, False),
        _attempt("private-repo-2", 2, False),
        _attempt("private-repo-2", 3, False),
        _attempt("private-repo-2", 4, True),
        _attempt("private-repo-3", 1, True),
        _attempt("private-repo-4", 1, False),
        _attempt("private-repo-4", 2, True),
        _attempt("private-repo-5", 1, False),
    ]


def test_curve_counts_and_rates():
    curve = analyzeRetrySurvivalCurve(_ledger())
    assert isinstance(curve, RetrySurvivalCurve)
    assert curve.total_attempts == 17
    assert curve.task_count == 8
    assert curve.max_attempts == DEFAULT_MAX_ATTEMPTS == 3
    assert curve.accepted_beyond_window == 1
    assert curve.points == (
        SurvivalPoint(1, 2, 8, 2, 8),
        SurvivalPoint(2, 2, 6, 4, 8),
        SurvivalPoint(3, 1, 4, 5, 8),
    )
    assert curve.cumulative_acceptance == (0.25, 0.5, 0.625)
    assert [p.survival for p in curve.points] == [0.75, 0.5, 0.375]
    assert [p.conditional_acceptance for p in curve.points] == [0.25, 2 / 6, 0.25]
    assert [p.marginal_gain for p in curve.points] == [0.25, 0.25, 0.125]


def test_cumulative_acceptance_is_monotonic_and_complements_survival():
    curve = analyzeRetrySurvivalCurve(_ledger())
    values = curve.cumulative_acceptance
    assert list(values) == sorted(values)
    for point in curve.points:
        assert point.cumulative_acceptance + point.survival == pytest.approx(1.0)


def test_order_independent_and_deterministic():
    records = _ledger()
    expected = analyzeRetrySurvivalCurve(records)
    shuffled = list(records)
    random.Random(76).shuffle(shuffled)
    assert analyzeRetrySurvivalCurve(shuffled) == expected
    assert analyzeRetrySurvivalCurve(iter(records)) == expected


def test_custom_max_attempts_extends_curve():
    curve = analyzeRetrySurvivalCurve(_ledger(), max_attempts=4)
    assert curve.accepted_beyond_window == 0
    assert curve.cumulative_acceptance == (0.25, 0.5, 0.625, 0.75)
    assert curve.points[3] == SurvivalPoint(4, 1, 3, 6, 8)

    short = analyzeRetrySurvivalCurve(_ledger(), max_attempts=1)
    assert short.accepted_beyond_window == 4
    assert short.cumulative_acceptance == (0.25,)


def test_earliest_acceptance_wins_and_extra_fields_ignored():
    records = [
        _attempt(7, 2, True, hotkey="hunter2"),
        _attempt(7, 1, False),
        _attempt(7, 3, True),
    ]
    curve = analyzeRetrySurvivalCurve(records)
    assert [p.accepted_at for p in curve.points] == [0, 1, 0]
    assert "hunter2" not in repr(curve)


def test_accepts_attribute_records():
    records = [SimpleNamespace(task_id="public-repo-1", attempt_index=1, accepted=True)]
    curve = analyzeRetrySurvivalCurve(records)
    assert curve.cumulative_acceptance == (1.0, 1.0, 1.0)
    assert curve.points[1].conditional_acceptance is None


def test_empty_ledger():
    curve = analyzeRetrySurvivalCurve([])
    assert curve.total_attempts == 0
    assert curve.task_count == 0
    assert curve.points == tuple(SurvivalPoint(i, 0, 0, 0, 0) for i in (1, 2, 3))
    assert curve.cumulative_acceptance == (None, None, None)
    point = curve.points[0]
    assert point.survival is None
    assert point.conditional_acceptance is None
    assert point.marginal_gain is None
    assert curve.recommended_cutoff(0.1) == 1


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(0, 3), (0.1, 3), (0.125, 3), (0.2, 2), (0.25, 2), (0.3, 1), (1, 1)],
)
def test_recommended_cutoff(threshold, expected):
    assert analyzeRetrySurvivalCurve(_ledger()).recommended_cutoff(threshold) == expected


@pytest.mark.parametrize("threshold", [-0.01, 1.5, float("nan")])
def test_recommended_cutoff_rejects_out_of_range(threshold):
    with pytest.raises(ValueError):
        analyzeRetrySurvivalCurve(_ledger()).recommended_cutoff(threshold)


@pytest.mark.parametrize("threshold", [True, "0.1", None])
def test_recommended_cutoff_rejects_wrong_type(threshold):
    with pytest.raises(TypeError):
        analyzeRetrySurvivalCurve(_ledger()).recommended_cutoff(threshold)


@pytest.mark.parametrize("max_attempts", [True, 3.0, "3", None])
def test_max_attempts_wrong_type(max_attempts):
    with pytest.raises(TypeError, match="max_attempts"):
        analyzeRetrySurvivalCurve([], max_attempts=max_attempts)


@pytest.mark.parametrize("max_attempts", [0, -1])
def test_max_attempts_non_positive(max_attempts):
    with pytest.raises(ValueError, match="max_attempts"):
        analyzeRetrySurvivalCurve([], max_attempts=max_attempts)


@pytest.mark.parametrize("attempts", [None, "abc", b"abc", {"task_id": 1}, 42])
def test_attempts_not_iterable_of_records(attempts):
    with pytest.raises(TypeError, match="attempts must be"):
        analyzeRetrySurvivalCurve(attempts)


def test_record_wrong_kind():
    with pytest.raises(TypeError, match="record 0 must be"):
        analyzeRetrySurvivalCurve([42])


@pytest.mark.parametrize("field", ["task_id", "attempt_index", "accepted"])
def test_missing_field(field):
    record = _attempt("public-repo-1", 1, True)
    del record[field]
    with pytest.raises(ValueError, match=f"missing '{field}'"):
        analyzeRetrySurvivalCurve([record])


@pytest.mark.parametrize(
    "record",
    [
        _attempt(True, 1, True),
        _attempt(1.5, 1, True),
        _attempt("public-repo-1", True, True),
        _attempt("public-repo-1", 1.0, True),
        _attempt("public-repo-1", 1, 1),
        _attempt("public-repo-1", 1, "yes"),
    ],
)
def test_wrong_typed_fields(record):
    with pytest.raises(TypeError, match="record 0"):
        analyzeRetrySurvivalCurve([record])


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_attempt("", 1, True), "task_id must not be empty"),
        (_attempt("public-repo-1", 0, True), "attempt_index must be >= 1"),
        (_attempt("public-repo-1", -2, False), "attempt_index must be >= 1"),
    ],
)
def test_invalid_values(record, message):
    with pytest.raises(ValueError, match=message):
        analyzeRetrySurvivalCurve([record])


@pytest.mark.parametrize("second_verdict", [True, False])
def test_duplicate_attempt_rejected(second_verdict):
    records = [_attempt("private-repo-1", 1, True), _attempt("private-repo-1", 1, second_verdict)]
    with pytest.raises(ValueError, match="record 1: duplicate entry"):
        analyzeRetrySurvivalCurve(records)
