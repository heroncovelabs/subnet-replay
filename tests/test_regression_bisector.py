import dataclasses
import math

import pytest

from subnet_replay.regression_bisector import BisectResult, bisect_regression


def history(size, first_bad):
    return [index >= first_bad for index in range(size)]


def is_bad(run):
    return run


def test_finds_boundary_and_records_probe_order():
    result = bisect_regression(history(10, 7), is_bad)
    assert result == BisectResult(first_failing_index=7, last_passing_index=6, probes=(0, 9, 4, 6, 7))


def test_two_runs_need_only_the_endpoints():
    assert bisect_regression([False, True], is_bad) == BisectResult(1, 0, (0, 1))


def test_every_boundary_is_found_within_the_probe_bound():
    for size in range(2, 70):
        bound = 2 + math.ceil(math.log2(size - 1))
        for first_bad in range(1, size):
            result = bisect_regression(history(size, first_bad), is_bad)
            assert (result.last_passing_index, result.first_failing_index) == (first_bad - 1, first_bad)
            assert len(result.probes) <= bound
            assert len(set(result.probes)) == len(result.probes)


def test_predicate_receives_the_runs_at_the_probed_indices():
    runs = [{"id": f"run-{index}", "ok": index < 3} for index in range(8)]
    seen = []

    def failed(run):
        seen.append(run["id"])
        return not run["ok"]

    result = bisect_regression(iter(runs), failed)
    assert result.first_failing_index == 3
    assert seen == [f"run-{index}" for index in result.probes]


@pytest.mark.parametrize(
    "runs, message",
    [
        ([True, False], "first run"),
        ([True, True, True], "first run"),
        ([True, False, True], "first run"),
        ([False, False, False], "last run"),
        ([False, True, False], "last run"),
    ],
)
def test_contradicting_endpoints_are_refused(runs, message):
    with pytest.raises(ValueError, match=f"non-monotonic history: {message}"):
        bisect_regression(runs, is_bad)


@pytest.mark.parametrize("runs", [[], [False], [True]])
def test_too_few_runs_rejected(runs):
    with pytest.raises(ValueError, match="at least two runs"):
        bisect_regression(runs, is_bad)


@pytest.mark.parametrize("runs", [None, "ab", b"ab", {"a": False, "b": True}])
def test_non_iterable_runs_rejected(runs):
    with pytest.raises(TypeError, match="runs must be"):
        bisect_regression(runs, is_bad)


def test_non_callable_predicate_rejected():
    with pytest.raises(TypeError, match="is_regression must be callable"):
        bisect_regression([False, True], None)


@pytest.mark.parametrize("verdict", [None, 0, 1, "fail"])
def test_non_bool_verdict_rejected(verdict):
    with pytest.raises(TypeError, match="run 0: is_regression must return a bool"):
        bisect_regression([False, True], lambda run: verdict)


def test_predicate_errors_propagate():
    def broken(run):
        raise RuntimeError("replay crashed")

    with pytest.raises(RuntimeError, match="replay crashed"):
        bisect_regression([False, True], broken)


def test_result_is_immutable():
    result = bisect_regression([False, True], is_bad)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.first_failing_index = 0
