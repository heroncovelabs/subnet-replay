import pytest

from subnet_replay.regression_flake_suppressor import (
    DETERMINISTIC,
    FLAKY,
    PASSING,
    blocking_names,
    classify_trial,
    classify_trials,
    suppressed_names,
)


def test_all_pass():
    v = classify_trial("a", [True, True, True])
    assert v.label == PASSING and v.failures == 0 and not v.suppressed


def test_all_fail_is_deterministic():
    v = classify_trial("a", [False, False])
    assert v.label == DETERMINISTIC and v.failure_rate == 1.0


def test_mixed_is_flaky():
    v = classify_trial("a", [True, False, True, True])
    assert v.label == FLAKY and v.suppressed
    assert v.failure_rate == 0.25 and v.runs == 4


def test_batch_sorted_and_helpers():
    vs = classify_trials(
        {"z": [False, False], "b": [True, False], "a": [True, True]}
    )
    assert [v.name for v in vs] == ["a", "b", "z"]
    assert suppressed_names(vs) == ["b"]
    assert blocking_names(vs) == ["z"]


@pytest.mark.parametrize(
    "name,outcomes,min_runs",
    [
        ("", [True, True], 2),
        ("a", [True], 2),
        ("a", [True, 1], 2),
        ("a", "ab", 2),
        ("a", [True, True], 0),
        ("a", [True, True], True),
    ],
)
def test_invalid_inputs(name, outcomes, min_runs):
    with pytest.raises(ValueError):
        classify_trial(name, outcomes, min_runs)


def test_invalid_trials_type():
    with pytest.raises(ValueError):
        classify_trials([("a", [True, True])])


def test_single_run_allowed_with_min_runs_one():
    assert classify_trial("a", [False], 1).label == DETERMINISTIC
