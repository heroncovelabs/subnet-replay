import pytest

from subnet_replay.wall_time_sla_compliance import (
    TaskWallTime,
    analyze_wall_time_sla,
    nearest_rank_percentile,
)


def test_percentiles_nearest_rank():
    values = list(range(1, 101))
    assert nearest_rank_percentile(values, 50) == 50
    assert nearest_rank_percentile(values, 90) == 90
    assert nearest_rank_percentile(values, 99) == 99
    assert nearest_rank_percentile([7], 99) == 7
    assert nearest_rank_percentile([3, 1, 2], 50) == 2


@pytest.mark.parametrize("pct", [0, -1, 101, float("nan"), True, "50"])
def test_percentile_invalid_pct(pct):
    with pytest.raises(ValueError):
        nearest_rank_percentile([1, 2], pct)


def test_percentile_empty():
    with pytest.raises(ValueError):
        nearest_rank_percentile([], 50)


def test_report_by_size_class():
    tasks = [TaskWallTime("small", t, 10) for t in range(1, 11)]
    tasks += [TaskWallTime("large", 100, 100), TaskWallTime("large", 101, 100)]
    report = analyze_wall_time_sla(tasks)
    assert [r.size_class for r in report.classes] == ["large", "small"]
    large, small = report.classes
    assert (large.tasks, large.breaches, large.breach_rate) == (2, 1, 0.5)
    assert (large.p50_s, large.p90_s, large.p99_s) == (100, 101, 101)
    assert (small.tasks, small.breaches, small.breach_rate) == (10, 0, 0.0)
    assert (small.p50_s, small.p90_s, small.p99_s) == (5, 9, 10)


def test_boundary_is_not_breach():
    assert not TaskWallTime("a", 10, 10).breached
    assert TaskWallTime("a", 10.5, 10).breached


def test_empty_input():
    assert analyze_wall_time_sla([]).classes == ()


def test_deterministic_and_render():
    tasks = [TaskWallTime("b|x", 2, 1), TaskWallTime("a", 1, 5)]
    first = analyze_wall_time_sla(tasks).render()
    assert first == analyze_wall_time_sla(reversed(tasks)).render()
    assert first == (
        "# Wall-time SLA compliance by size class\n\n"
        "| Size class | Tasks | p50 (s) | p90 (s) | p99 (s) | Breaches | Breach rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| a | 1 | 1.000 | 1.000 | 1.000 | 0 | 0.0% |\n"
        "| b\\|x | 1 | 2.000 | 2.000 | 2.000 | 1 | 100.0% |\n"
    )


@pytest.mark.parametrize(
    "args",
    [("", 1, 1), ("  ", 1, 1), (None, 1, 1), ("a", -1, 1), ("a", float("inf"), 1),
     ("a", float("nan"), 1), ("a", 1, 0), ("a", 1, -5), ("a", 1, float("nan"))],
)
def test_invalid_task_values(args):
    with pytest.raises(ValueError):
        TaskWallTime(*args)


@pytest.mark.parametrize("args", [("a", "1", 1), ("a", True, 1), ("a", 1, "1"), ("a", 1, None)])
def test_invalid_task_types(args):
    with pytest.raises(TypeError):
        TaskWallTime(*args)


@pytest.mark.parametrize("bad", [None, "abc", b"abc", [1], [("a", 1, 1)]])
def test_invalid_tasks_input(bad):
    with pytest.raises(TypeError):
        analyze_wall_time_sla(bad)
