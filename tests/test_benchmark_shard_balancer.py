import itertools
import math
import random
from collections import OrderedDict

import pytest

from subnet_replay.benchmark_shard_balancer import Shard, ShardPlan, balance_shards


def _optimal_makespan(durations, workers):
    best = math.inf
    values = list(durations.values())
    for assignment in itertools.product(range(workers), repeat=len(values)):
        loads = [0.0] * workers
        for value, index in zip(values, assignment):
            loads[index] += value
        best = min(best, max(loads))
    return best


def test_classic_lpt_example_assigns_longest_first():
    durations = {"a": 7, "b": 6, "c": 5, "d": 4, "e": 3}
    plan = balance_shards(durations, 2)
    assert plan.shards == (
        Shard(index=0, case_ids=("a", "d", "e"), load_seconds=14.0),
        Shard(index=1, case_ids=("b", "c"), load_seconds=11.0),
    )
    assert plan.total_seconds == 25.0
    assert plan.makespan_seconds == 14.0
    assert plan.lower_bound_seconds == 12.5
    assert plan.imbalance_ratio == pytest.approx(14.0 / 12.5)


def test_ties_break_by_case_id_and_shard_index():
    durations = {"case-c": 5, "case-a": 5, "case-b": 5}
    plan = balance_shards(durations, 3)
    assert [shard.case_ids for shard in plan.shards] == [("case-a",), ("case-b",), ("case-c",)]


def test_result_is_independent_of_mapping_order():
    durations = {"public-repo/t1": 3.5, "private-repo/t2": 1.25, "public-repo/t3": 3.5, "private-repo/t4": 2.0}
    reversed_durations = OrderedDict(reversed(list(durations.items())))
    assert balance_shards(durations, 2) == balance_shards(reversed_durations, 2)


def test_fewer_cases_than_workers_leaves_empty_shards():
    plan = balance_shards({"x": 2.0, "y": 1.0}, 4)
    assert plan.worker_count == 4
    assert [shard.case_ids for shard in plan.shards] == [("x",), ("y",), (), ()]
    assert plan.makespan_seconds == 2.0
    assert plan.lower_bound_seconds == 2.0
    assert plan.imbalance_ratio == 1.0


def test_empty_input_yields_empty_shards():
    plan = balance_shards({}, 3)
    assert plan == ShardPlan(
        shards=tuple(Shard(index=i, case_ids=(), load_seconds=0.0) for i in range(3)),
        total_seconds=0.0,
        makespan_seconds=0.0,
        lower_bound_seconds=0.0,
    )
    assert plan.case_count == 0
    assert plan.imbalance_ratio == 1.0


def test_single_worker_takes_everything():
    durations = {"b": 1, "a": 2, "c": 0}
    plan = balance_shards(durations, 1)
    assert plan.shards[0].case_ids == ("a", "b", "c")
    assert plan.makespan_seconds == 3.0
    assert plan.imbalance_ratio == 1.0


def test_zero_duration_cases_are_still_assigned():
    plan = balance_shards({"z1": 0, "z2": 0, "z3": 0}, 2)
    assert plan.case_count == 3
    assert plan.makespan_seconds == 0.0
    assert plan.imbalance_ratio == 1.0


def test_shard_of_looks_up_case():
    plan = balance_shards({"a": 7, "b": 6, "c": 5}, 2)
    assert plan.shard_of("a") == 0
    assert plan.shard_of("b") == 1
    assert plan.shard_of("c") == 1
    with pytest.raises(KeyError):
        plan.shard_of("missing")


@pytest.mark.parametrize("seed", range(20))
def test_partition_is_complete_and_within_lpt_bound(seed):
    rng = random.Random(seed)
    workers = rng.randint(1, 3)
    durations = {f"graded-case-{i:02d}": rng.randint(1, 20) for i in range(rng.randint(1, 7))}
    plan = balance_shards(durations, workers)

    assigned = [case_id for shard in plan.shards for case_id in shard.case_ids]
    assert sorted(assigned) == sorted(durations)
    for shard in plan.shards:
        assert shard.load_seconds == pytest.approx(sum(durations[c] for c in shard.case_ids))
    assert plan.makespan_seconds == max(shard.load_seconds for shard in plan.shards)

    optimal = _optimal_makespan(durations, workers)
    assert plan.lower_bound_seconds <= optimal <= plan.makespan_seconds
    assert plan.makespan_seconds <= (4 / 3 - 1 / (3 * workers)) * optimal + 1e-9


def test_repeated_runs_are_identical():
    rng = random.Random(1234)
    durations = {f"case-{i}": round(rng.uniform(0.1, 30.0), 3) for i in range(200)}
    assert balance_shards(durations, 7) == balance_shards(dict(durations), 7)


@pytest.mark.parametrize("workers", [0, -1])
def test_rejects_non_positive_workers(workers):
    with pytest.raises(ValueError):
        balance_shards({"a": 1}, workers)


@pytest.mark.parametrize("workers", [True, 2.0, "2", None])
def test_rejects_non_int_workers(workers):
    with pytest.raises(TypeError):
        balance_shards({"a": 1}, workers)


def test_rejects_non_mapping_durations():
    with pytest.raises(TypeError):
        balance_shards([("a", 1)], 2)


@pytest.mark.parametrize("case_id", ["", 7, None])
def test_rejects_bad_case_ids(case_id):
    with pytest.raises(ValueError):
        balance_shards({case_id: 1}, 2)


@pytest.mark.parametrize("duration", [True, "1", None, [1]])
def test_rejects_non_numeric_durations(duration):
    with pytest.raises(TypeError):
        balance_shards({"a": duration}, 2)


@pytest.mark.parametrize("duration", [-1, -0.5, math.inf, math.nan])
def test_rejects_negative_or_non_finite_durations(duration):
    with pytest.raises(ValueError):
        balance_shards({"a": duration}, 2)
