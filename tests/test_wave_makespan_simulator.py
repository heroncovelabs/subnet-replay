import math
import random

import pytest

from subnet_replay import wave_makespan_simulator
from subnet_replay.wave_makespan_simulator import (
    DurationDistribution,
    simulate_wave,
    simulate_wave_from_distributions,
)


def test_empty_wave_has_zero_makespan():
    result = simulate_wave([], [], workers=3, graders=1)
    assert result.makespan == 0.0
    assert result.tasks == ()
    assert result.mean_queue_wait == 0.0
    assert result.worker_utilization == 0.0
    assert result.grader_utilization == 0.0


def test_single_worker_single_grader_timeline():
    result = simulate_wave([2, 3], [1, 1], workers=1, graders=1)
    first, second = result.tasks
    assert (first.started_at, first.finished_at, first.graded_at) == (0.0, 2.0, 3.0)
    assert (second.started_at, second.finished_at, second.graded_at) == (2.0, 5.0, 6.0)
    assert result.makespan == 6.0
    assert result.max_queue_wait == 0.0
    assert result.worker_utilization == pytest.approx(5 / 6)
    assert result.grader_utilization == pytest.approx(2 / 6)


def test_grading_queue_bottleneck_accumulates_wait():
    result = simulate_wave([1, 1], [5, 5], workers=2, graders=1)
    first, second = result.tasks
    assert first.queue_wait == 0.0
    assert second.grading_started_at == 6.0
    assert second.queue_wait == 5.0
    assert result.makespan == 11.0
    assert result.mean_queue_wait == 2.5
    assert result.max_queue_wait == 5.0
    assert result.worker_utilization == pytest.approx(2 / 22)
    assert result.grader_utilization == pytest.approx(10 / 11)


def test_more_workers_than_tasks_runs_everything_at_once():
    result = simulate_wave([4, 2], [1, 1], workers=5, graders=2)
    assert [t.started_at for t in result.tasks] == [0.0, 0.0]
    assert [t.worker_id for t in result.tasks] == [0, 1]
    assert result.makespan == 5.0


def test_freed_worker_picks_next_task_in_index_order():
    result = simulate_wave([3, 1, 1], [0, 0, 0], workers=2, graders=1)
    assert [t.worker_id for t in result.tasks] == [0, 1, 1]
    assert [t.started_at for t in result.tasks] == [0.0, 0.0, 1.0]
    assert result.makespan == 3.0


def test_adding_graders_shortens_makespan():
    work = [1.0] * 6
    grading = [4.0] * 6
    one = simulate_wave(work, grading, workers=6, graders=1)
    three = simulate_wave(work, grading, workers=6, graders=3)
    assert one.makespan == 25.0
    assert three.makespan == 9.0
    assert three.mean_queue_wait < one.mean_queue_wait


def test_zero_durations_give_zero_makespan_and_utilization():
    result = simulate_wave([0, 0], [0, 0], workers=1, graders=1)
    assert result.makespan == 0.0
    assert result.worker_utilization == 0.0
    assert result.grader_utilization == 0.0


def test_p95_queue_wait_uses_nearest_rank():
    result = simulate_wave([0] * 20, [1] * 20, workers=20, graders=1)
    assert [t.queue_wait for t in result.tasks] == [float(i) for i in range(20)]
    assert result.p95_queue_wait == 18.0
    assert result.mean_queue_wait == 9.5
    assert result.makespan == 20.0


def test_same_seed_reproduces_wave():
    kwargs = dict(workers=4, graders=2, seed=7)
    task_dist = DurationDistribution.exponential(3.0)
    grade_dist = DurationDistribution.uniform(0.5, 2.0)
    a = simulate_wave_from_distributions(25, task_dist, grade_dist, **kwargs)
    b = simulate_wave_from_distributions(25, task_dist, grade_dist, **kwargs)
    assert a == b
    c = simulate_wave_from_distributions(25, task_dist, grade_dist, workers=4, graders=2, seed=8)
    assert c.makespan != a.makespan


def test_constant_distributions_match_explicit_durations():
    sampled = simulate_wave_from_distributions(
        5,
        DurationDistribution.constant(2.0),
        DurationDistribution.constant(1.0),
        workers=2,
        graders=1,
        seed=0,
    )
    explicit = simulate_wave([2.0] * 5, [1.0] * 5, workers=2, graders=1)
    assert sampled == explicit
    assert sampled.makespan == 7.0


def test_distribution_samples_respect_bounds():
    rng = random.Random(42)
    uniform = DurationDistribution.uniform(1.0, 2.0)
    triangular = DurationDistribution.triangular(0.0, 1.0, 5.0)
    exponential = DurationDistribution.exponential(2.0)
    for _ in range(200):
        assert 1.0 <= uniform.sample(rng) <= 2.0
        assert 0.0 <= triangular.sample(rng) <= 5.0
        value = exponential.sample(rng)
        assert value >= 0.0 and math.isfinite(value)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DurationDistribution("normal", (1.0,)),
        lambda: DurationDistribution("constant", (1.0, 2.0)),
        lambda: DurationDistribution.constant(-1.0),
        lambda: DurationDistribution.constant(float("nan")),
        lambda: DurationDistribution.uniform(3.0, 1.0),
        lambda: DurationDistribution.exponential(0.0),
        lambda: DurationDistribution.triangular(0.0, 6.0, 5.0),
        lambda: DurationDistribution.constant(True),
    ],
)
def test_invalid_distributions_rejected(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "work, grading, workers, graders",
    [
        ([1.0], [1.0], 0, 1),
        ([1.0], [1.0], 1, 0),
        ([1.0], [1.0], True, 1),
        ([1.0], [1.0], 1.5, 1),
        ([1.0, 2.0], [1.0], 1, 1),
        ([-1.0], [1.0], 1, 1),
        ([1.0], [float("inf")], 1, 1),
        (["1"], [1.0], 1, 1),
        ([1.0], [None], 1, 1),
    ],
)
def test_invalid_wave_inputs_rejected(work, grading, workers, graders):
    with pytest.raises(ValueError):
        simulate_wave(work, grading, workers=workers, graders=graders)


@pytest.mark.parametrize("task_count, seed", [(-1, 0), (True, 0), (2.0, 0), (3, "x"), (3, False)])
def test_invalid_sampling_inputs_rejected(task_count, seed):
    dist = DurationDistribution.constant(1.0)
    with pytest.raises(ValueError):
        simulate_wave_from_distributions(task_count, dist, dist, workers=1, graders=1, seed=seed)


def test_module_docstring_uses_project_terminology():
    doc = wave_makespan_simulator.__doc__
    assert "public repo" in doc
    assert "private repo" in doc
    assert "Graded" in doc
