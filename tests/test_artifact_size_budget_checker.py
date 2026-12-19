from collections import OrderedDict

import pytest

from subnet_replay.artifact_size_budget_checker import (
    BudgetCheckResult,
    TruncationTarget,
    check_artifact_budgets,
)

ARTIFACTS = {
    "bundle/replay.tar.gz": 400,
    "diff/run.patch": 120,
    "logs/miner.log": 80,
}


def test_everything_within_budget():
    result = check_artifact_budgets(ARTIFACTS, max_file_bytes=500, max_total_bytes=1000)
    assert isinstance(result, BudgetCheckResult)
    assert result.within_budget is True
    assert result.file_count == 3
    assert result.total_bytes == 600
    assert result.max_file_bytes == 500
    assert result.max_total_bytes == 1000
    assert result.oversized_files == ()
    assert result.total_excess_bytes == 0
    assert result.truncations == ()
    assert result.bytes_to_trim == 0


def test_budgets_are_inclusive():
    result = check_artifact_budgets(ARTIFACTS, max_file_bytes=400, max_total_bytes=600)
    assert result.within_budget is True
    assert result.truncations == ()


def test_empty_input_is_within_budget():
    result = check_artifact_budgets({}, max_file_bytes=0, max_total_bytes=0)
    assert result.within_budget is True
    assert result.file_count == 0
    assert result.total_bytes == 0
    assert result.truncations == ()


def test_oversized_file_is_capped_at_per_file_budget():
    result = check_artifact_budgets(ARTIFACTS, max_file_bytes=300, max_total_bytes=1000)
    assert result.within_budget is False
    assert result.oversized_files == ("bundle/replay.tar.gz",)
    assert result.total_excess_bytes == 0
    assert result.truncations == (TruncationTarget("bundle/replay.tar.gz", 400, 300),)
    assert result.truncations[0].trim_bytes == 100
    assert result.bytes_to_trim == 100


def test_oversized_files_sorted_largest_first_then_by_path():
    sizes = {"c.log": 50, "b.patch": 90, "a.tar": 90, "d.log": 10}
    result = check_artifact_budgets(sizes, max_file_bytes=40, max_total_bytes=1000)
    assert result.oversized_files == ("a.tar", "b.patch", "c.log")
    assert [t.path for t in result.truncations] == ["a.tar", "b.patch", "c.log"]
    assert all(t.target_bytes == 40 for t in result.truncations)


def test_total_over_budget_trims_largest_files_first():
    result = check_artifact_budgets(ARTIFACTS, max_file_bytes=1000, max_total_bytes=400)
    assert result.oversized_files == ()
    assert result.total_excess_bytes == 200
    assert result.within_budget is False
    # Water level 200: small artifacts stay intact, the bundle absorbs the cut.
    assert result.truncations == (TruncationTarget("bundle/replay.tar.gz", 400, 200),)
    assert result.bytes_to_trim == 200


def test_total_trim_spreads_across_files_above_level():
    sizes = {"a": 100, "b": 100, "c": 10}
    result = check_artifact_budgets(sizes, max_file_bytes=100, max_total_bytes=110)
    assert result.truncations == (
        TruncationTarget("a", 100, 50),
        TruncationTarget("b", 100, 50),
    )


def test_leftover_bytes_go_to_trimmed_files_in_path_order():
    sizes = {"z.log": 100, "m.patch": 100, "a.tar": 100}
    result = check_artifact_budgets(sizes, max_file_bytes=100, max_total_bytes=152)
    targets = {t.path: t.target_bytes for t in result.truncations}
    assert targets == {"a.tar": 51, "m.patch": 51, "z.log": 50}
    assert sum(targets.values()) == 152


def test_both_budgets_exceeded():
    sizes = {"bundle": 900, "patch": 300, "log": 50}
    result = check_artifact_budgets(sizes, max_file_bytes=500, max_total_bytes=600)
    assert result.oversized_files == ("bundle",)
    assert result.total_excess_bytes == 650
    targets = {t.path: t.target_bytes for t in result.truncations}
    assert targets == {"bundle": 275, "patch": 275}
    assert sum(targets.values()) + sizes["log"] == 600


def test_zero_total_budget_truncates_everything_to_zero():
    sizes = {"a": 3, "b": 0, "c": 7}
    result = check_artifact_budgets(sizes, max_file_bytes=10, max_total_bytes=0)
    assert result.truncations == (TruncationTarget("a", 3, 0), TruncationTarget("c", 7, 0))
    assert result.bytes_to_trim == 10


@pytest.mark.parametrize(
    "sizes, max_file, max_total",
    [
        ({"a": 7, "b": 13, "c": 29, "d": 1}, 20, 31),
        ({f"f{i:02d}": i * 37 % 101 for i in range(30)}, 80, 777),
        ({"x": 10**12, "y": 10**9}, 10**11, 10**10 + 3),
    ],
)
def test_recommended_targets_always_satisfy_both_budgets(sizes, max_file, max_total):
    result = check_artifact_budgets(sizes, max_file_bytes=max_file, max_total_bytes=max_total)
    targets = dict(sizes)
    targets.update({t.path: t.target_bytes for t in result.truncations})
    assert all(0 <= targets[p] <= min(sizes[p], max_file) for p in sizes)
    assert sum(targets.values()) == min(max_total, sum(min(s, max_file) for s in sizes.values()))


def test_result_is_independent_of_input_order():
    sizes = {"b": 90, "a": 90, "c": 90, "d": 5}
    reordered = OrderedDict(sorted(sizes.items(), reverse=True))
    first = check_artifact_budgets(sizes, max_file_bytes=80, max_total_bytes=200)
    second = check_artifact_budgets(reordered, max_file_bytes=80, max_total_bytes=200)
    assert first == second


def test_input_mapping_is_not_mutated():
    sizes = dict(ARTIFACTS)
    check_artifact_budgets(sizes, max_file_bytes=10, max_total_bytes=10)
    assert sizes == ARTIFACTS


def test_result_is_frozen():
    result = check_artifact_budgets(ARTIFACTS, max_file_bytes=500, max_total_bytes=1000)
    with pytest.raises(AttributeError):
        result.total_bytes = 0  # type: ignore[misc]


def test_budgets_are_keyword_only():
    with pytest.raises(TypeError):
        check_artifact_budgets(ARTIFACTS, 500, 1000)  # type: ignore[misc]


@pytest.mark.parametrize("name", ["max_file_bytes", "max_total_bytes"])
@pytest.mark.parametrize("bad, exc", [(-1, ValueError), (1.5, TypeError), (True, TypeError), ("10", TypeError)])
def test_invalid_budgets_rejected(name, bad, exc):
    budgets = {"max_file_bytes": 100, "max_total_bytes": 100, name: bad}
    with pytest.raises(exc, match=name):
        check_artifact_budgets(ARTIFACTS, **budgets)


@pytest.mark.parametrize(
    "sizes, exc",
    [
        ({"a": -1}, ValueError),
        ({"a": 1.0}, TypeError),
        ({"a": False}, TypeError),
        ({"a": None}, TypeError),
        ({"": 1}, ValueError),
        ({7: 1}, ValueError),
    ],
)
def test_invalid_sizes_rejected(sizes, exc):
    with pytest.raises(exc):
        check_artifact_budgets(sizes, max_file_bytes=100, max_total_bytes=100)


def test_non_mapping_input_rejected():
    with pytest.raises(TypeError, match="mapping"):
        check_artifact_budgets([("a", 1)], max_file_bytes=100, max_total_bytes=100)
