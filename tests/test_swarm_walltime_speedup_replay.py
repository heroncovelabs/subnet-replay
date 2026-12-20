import pytest

from subnet_replay.swarm_walltime_speedup_replay import SwarmReplay, WorkerTask, replay_swarm


def _tasks(*durations):
    return [WorkerTask(f"t{i}", seconds) for i, seconds in enumerate(durations)]


def test_greedy_longest_first_to_least_loaded_worker():
    result = replay_swarm(_tasks(2, 7, 3, 5, 4), workers=2)
    # Order 7,5,4,3,2: w0 gets 7 then 3 -> 10; w1 gets 5, 4, 2 -> 11.
    assert result.assignments == (("t1", "t2"), ("t3", "t4", "t0"))
    assert result.sequential_seconds == 21.0
    assert result.parallel_seconds == 11.0
    assert result.speedup == 1.91
    assert result.worker_count == 2


def test_equal_durations_keep_input_order_and_lowest_worker_wins():
    tasks = [WorkerTask("b", 3), WorkerTask("a", 3), WorkerTask("c", 3)]
    result = replay_swarm(tasks, workers=2)
    assert result.assignments == (("b", "c"), ("a",))
    assert result.parallel_seconds == 6.0


def test_single_worker_runs_everything_sequentially():
    result = replay_swarm(_tasks(1.5, 2.5), workers=1)
    assert result.assignments == (("t1", "t0"),)
    assert result.parallel_seconds == result.sequential_seconds == 4.0
    assert result.speedup == 1.0


def test_more_workers_than_tasks_leaves_idle_workers():
    result = replay_swarm(_tasks(4, 6), workers=4)
    assert result.assignments == (("t1",), ("t0",), (), ())
    assert result.parallel_seconds == 6.0
    assert result.speedup == 1.67
    assert result.worker_count == 4


def test_speedup_rounds_to_two_decimals():
    result = replay_swarm(_tasks(1, 1, 1), workers=2)
    assert result.sequential_seconds == 3.0
    assert result.parallel_seconds == 2.0
    assert result.speedup == 1.5
    result = replay_swarm(_tasks(10, 10, 10), workers=3)
    assert result.speedup == 3.0


def test_empty_tasks_yield_zeros():
    assert replay_swarm([], workers=3) == SwarmReplay(
        sequential_seconds=0.0,
        parallel_seconds=0.0,
        speedup=0.0,
        worker_count=3,
        assignments=((), (), ()),
    )


def test_zero_duration_tasks_do_not_divide_by_zero():
    result = replay_swarm(_tasks(0, 0), workers=2)
    assert (result.sequential_seconds, result.parallel_seconds, result.speedup) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("workers", [0, -1, -5])
def test_workers_below_one_raise(workers):
    with pytest.raises(ValueError):
        replay_swarm(_tasks(1), workers=workers)


def test_workers_below_one_raise_even_for_empty_tasks():
    with pytest.raises(ValueError):
        replay_swarm([], workers=0)


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_invalid_task_seconds_raise(seconds):
    with pytest.raises(ValueError):
        replay_swarm([WorkerTask("bad", seconds)], workers=2)


def test_input_is_not_mutated_and_result_is_repeatable():
    tasks = _tasks(3, 9, 1)
    snapshot = list(tasks)
    assert replay_swarm(tasks, workers=2) == replay_swarm(iter(tasks), workers=2)
    assert tasks == snapshot
