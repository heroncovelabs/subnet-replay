import json
import math

import pytest

from subnet_replay.parallel_wave_speedup_model import (
    SIGNATURE,
    SpeedupReport,
    SwarmTask,
    TaskWave,
    WaveTiming,
    amdahl_speedup,
    compare_worker_counts,
    karp_flatt_serial_fraction,
    model_speedup,
    render_speedup_markdown,
)


def _graded_graph() -> tuple[TaskWave, ...]:
    """Three waves of a Graded public repo job: plan, build, then grading."""
    return (
        TaskWave("plan", (SwarmTask("scan", 2.0),)),
        TaskWave(
            "build",
            (
                SwarmTask("compile", 4.0, ("scan",)),
                SwarmTask("lint", 1.0),
                SwarmTask("test", 3.0, ("compile",)),
                SwarmTask("docs", 2.0),
            ),
        ),
        TaskWave(
            "graded",
            (
                SwarmTask("review", 1.0, ("test",)),
                SwarmTask("report", 1.0, ("review",)),
            ),
        ),
    )


def _independent_wave(count: int = 4) -> tuple[TaskWave, ...]:
    return (TaskWave("private repo batch", tuple(SwarmTask(f"t{i}", 1.0) for i in range(count))),)


# --- Amdahl / Karp-Flatt ----------------------------------------------------


def test_amdahl_speedup_known_values():
    assert amdahl_speedup(0.0, 8) == 8.0
    assert amdahl_speedup(1.0, 8) == 1.0
    assert amdahl_speedup(0.1, 10) == pytest.approx(1 / 0.19)
    assert amdahl_speedup(0.5, 1) == 1.0


def test_karp_flatt_inverts_amdahl():
    for fraction in (0.0, 0.05, 0.25, 0.9, 1.0):
        for workers in (2, 3, 16):
            speedup = amdahl_speedup(fraction, workers)
            assert karp_flatt_serial_fraction(speedup, workers) == pytest.approx(fraction, abs=1e-12)


@pytest.mark.parametrize("fraction", [-0.01, 1.01, math.nan, math.inf])
def test_amdahl_rejects_out_of_range_fraction(fraction):
    with pytest.raises(ValueError):
        amdahl_speedup(fraction, 4)


@pytest.mark.parametrize("fraction", [True, "0.5", None])
def test_amdahl_rejects_non_numeric_fraction(fraction):
    with pytest.raises(TypeError):
        amdahl_speedup(fraction, 4)


@pytest.mark.parametrize("workers", [0, -3])
def test_amdahl_rejects_non_positive_workers(workers):
    with pytest.raises(ValueError):
        amdahl_speedup(0.5, workers)


@pytest.mark.parametrize("workers", [True, 2.0, "4"])
def test_amdahl_rejects_non_integer_workers(workers):
    with pytest.raises(TypeError):
        amdahl_speedup(0.5, workers)


def test_karp_flatt_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        karp_flatt_serial_fraction(1.0, 1)
    with pytest.raises(ValueError):
        karp_flatt_serial_fraction(0.0, 4)
    with pytest.raises(ValueError):
        karp_flatt_serial_fraction(4.5, 4)
    with pytest.raises(ValueError):
        karp_flatt_serial_fraction(math.inf, 4)


# --- DAG model ---------------------------------------------------------------


def test_single_worker_matches_sequential_execution():
    report = model_speedup(_graded_graph(), 1)
    assert report.workers == 1
    assert report.sequential_time == 14.0
    assert report.parallel_makespan == 14.0
    assert report.lower_bound_makespan == 14.0
    assert report.speedup == 1.0
    assert report.efficiency == 1.0
    assert report.serial_fraction is None


def test_multi_wave_graph_with_two_workers():
    report = model_speedup(_graded_graph(), 2)
    assert report.sequential_time == 14.0
    assert report.critical_path == 11.0
    assert report.parallel_makespan == 11.0
    assert report.lower_bound_makespan == 11.0
    assert report.speedup == pytest.approx(14 / 11)
    assert report.efficiency == pytest.approx(7 / 11)
    assert report.speedup_ceiling == pytest.approx(14 / 11)
    assert report.serial_fraction == pytest.approx(4 / 7)
    assert report.waves == (
        WaveTiming("plan", 2.0, 2.0, 2.0),
        WaveTiming("build", 10.0, 7.0, 7.0),
        WaveTiming("graded", 2.0, 2.0, 2.0),
    )


def test_extra_workers_cannot_beat_critical_path():
    report = model_speedup(_graded_graph(), 64)
    assert report.parallel_makespan == report.critical_path == 11.0
    assert report.speedup == pytest.approx(report.speedup_ceiling)
    assert report.efficiency == pytest.approx(14 / 11 / 64)


def test_independent_tasks_scale_linearly_until_workers_run_out():
    two = model_speedup(_independent_wave(), 2)
    assert two.parallel_makespan == 2.0
    assert two.speedup == 2.0
    assert two.serial_fraction == 0.0

    three = model_speedup(_independent_wave(), 3)
    assert three.parallel_makespan == 2.0
    assert three.lower_bound_makespan == pytest.approx(4 / 3)
    assert three.serial_fraction == pytest.approx(0.25)


def test_scheduler_prefers_longest_remaining_chain():
    # Picking ready tasks by id would start x and y first and finish at 7.
    wave = TaskWave(
        "build",
        (
            SwarmTask("w", 4.0, ("z",)),
            SwarmTask("x", 2.0),
            SwarmTask("y", 2.0),
            SwarmTask("z", 1.0),
        ),
    )
    report = model_speedup([wave], 2)
    assert report.parallel_makespan == 5.0
    assert report.critical_path == 5.0


def test_barrier_between_waves_is_respected():
    waves = (
        TaskWave("first", (SwarmTask("long", 5.0), SwarmTask("short", 1.0))),
        TaskWave("second", (SwarmTask("after", 1.0, ("short",)),)),
    )
    # "after" only needs "short", but still waits for the whole first wave.
    assert model_speedup(waves, 2).parallel_makespan == 6.0


def test_compare_worker_counts_sorts_and_dedupes():
    reports = compare_worker_counts(_graded_graph(), [4, 1, 2, 2])
    assert [report.workers for report in reports] == [1, 2, 4]
    assert all(isinstance(report, SpeedupReport) for report in reports)
    assert [report.parallel_makespan for report in reports] == [14.0, 11.0, 11.0]
    assert reports[1] == model_speedup(_graded_graph(), 2)


def test_makespan_never_increases_and_respects_lower_bound():
    reports = compare_worker_counts(_graded_graph(), range(1, 9))
    makespans = [report.parallel_makespan for report in reports]
    assert makespans == sorted(makespans, reverse=True)
    for report in reports:
        assert report.lower_bound_makespan <= report.parallel_makespan
        assert report.speedup <= report.workers


def test_results_are_deterministic_and_json_serialisable():
    first = model_speedup(_graded_graph(), 3).to_dict()
    second = model_speedup(_graded_graph(), 3).to_dict()
    assert first == second
    text = json.dumps(first, sort_keys=True)
    assert json.loads(text)["waves"][1] == {"wave_id": "build", "work": 10.0, "critical_path": 7.0, "makespan": 7.0}


def test_task_order_within_wave_does_not_change_result():
    graph = _graded_graph()
    shuffled = (graph[0], TaskWave("build", tuple(reversed(graph[1].tasks))), graph[2])
    assert model_speedup(shuffled, 2) == model_speedup(graph, 2)


def test_task_inputs_are_normalised():
    task = SwarmTask("scan", 3, ["a", "b"])
    assert task.duration == 3.0 and isinstance(task.duration, float)
    assert task.depends_on == ("a", "b")
    assert TaskWave("plan", [task]).tasks == (task,)


# --- invalid input -----------------------------------------------------------


@pytest.mark.parametrize("duration", [0, -1.0, math.nan, math.inf])
def test_task_rejects_bad_duration_values(duration):
    with pytest.raises(ValueError):
        SwarmTask("t", duration)


@pytest.mark.parametrize("duration", [True, "1", None])
def test_task_rejects_non_numeric_duration(duration):
    with pytest.raises(TypeError):
        SwarmTask("t", duration)


@pytest.mark.parametrize("task_id", ["", "   ", None, 7])
def test_task_rejects_bad_ids(task_id):
    with pytest.raises(ValueError):
        SwarmTask(task_id, 1.0)


def test_task_rejects_bad_dependencies():
    with pytest.raises(ValueError, match="itself"):
        SwarmTask("t", 1.0, ("t",))
    with pytest.raises(ValueError, match="more than once"):
        SwarmTask("t", 1.0, ("a", "a"))
    with pytest.raises(TypeError):
        SwarmTask("t", 1.0, "a")
    with pytest.raises(ValueError):
        SwarmTask("t", 1.0, ("",))


def test_wave_rejects_bad_contents():
    with pytest.raises(ValueError, match="at least one task"):
        TaskWave("empty", ())
    with pytest.raises(TypeError):
        TaskWave("bad", ({"task_id": "t", "duration": 1.0},))
    with pytest.raises(TypeError):
        TaskWave("bad", "t")
    with pytest.raises(ValueError):
        TaskWave("", (SwarmTask("t", 1.0),))


def test_graph_rejects_empty_or_wrongly_typed_waves():
    with pytest.raises(ValueError, match="at least one wave"):
        model_speedup([], 2)
    with pytest.raises(TypeError):
        model_speedup(["plan"], 2)
    with pytest.raises(TypeError):
        model_speedup("plan", 2)


def test_graph_rejects_duplicate_ids():
    task = SwarmTask("t", 1.0)
    with pytest.raises(ValueError, match="duplicate wave_id"):
        model_speedup([TaskWave("w", (task,)), TaskWave("w", (SwarmTask("u", 1.0),))], 2)
    with pytest.raises(ValueError, match="duplicate task_id"):
        model_speedup([TaskWave("a", (task,)), TaskWave("b", (task,))], 2)
    with pytest.raises(ValueError, match="repeats a task_id"):
        model_speedup([TaskWave("a", (task, task))], 2)


def test_graph_rejects_unknown_and_forward_dependencies():
    with pytest.raises(ValueError, match="not in its wave"):
        model_speedup([TaskWave("a", (SwarmTask("t", 1.0, ("ghost",)),))], 2)
    forward = [
        TaskWave("a", (SwarmTask("t", 1.0, ("later",)),)),
        TaskWave("b", (SwarmTask("later", 1.0),)),
    ]
    with pytest.raises(ValueError, match="not in its wave"):
        model_speedup(forward, 2)


def test_graph_rejects_dependency_cycles():
    wave = TaskWave(
        "loop",
        (
            SwarmTask("a", 1.0, ("c",)),
            SwarmTask("b", 1.0, ("a",)),
            SwarmTask("c", 1.0, ("b",)),
            SwarmTask("free", 1.0),
        ),
    )
    with pytest.raises(ValueError, match="cycle"):
        model_speedup([wave], 2)


def test_worker_count_validation():
    with pytest.raises(ValueError):
        model_speedup(_graded_graph(), 0)
    with pytest.raises(TypeError):
        model_speedup(_graded_graph(), True)
    with pytest.raises(ValueError, match="at least one worker count"):
        compare_worker_counts(_graded_graph(), [])
    with pytest.raises(ValueError):
        compare_worker_counts(_graded_graph(), [2, 0])
    with pytest.raises(TypeError):
        compare_worker_counts(_graded_graph(), 4)


# --- rendering ---------------------------------------------------------------


def test_render_markdown_snapshot():
    reports = compare_worker_counts(_graded_graph(), [1, 2])
    assert render_speedup_markdown(reports, "Graded public repo swarm") == (
        "# Graded public repo swarm\n"
        "\n"
        "Sequential time: 14.000; critical path: 11.000; speedup ceiling: 1.273x\n"
        "\n"
        "| workers | makespan | lower bound | speedup | efficiency | serial fraction |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| 1 | 14.000 | 14.000 | 1.000x | 100.0% | n/a |\n"
        "| 2 | 11.000 | 11.000 | 1.273x | 63.6% | 0.571 |\n"
        "\n"
        "-- The Ormas team\n"
    )
    assert SIGNATURE == "The Ormas team"


def test_render_markdown_rejects_bad_input():
    with pytest.raises(ValueError):
        render_speedup_markdown([])
    with pytest.raises(TypeError):
        render_speedup_markdown(["not a report"])
    with pytest.raises(ValueError):
        render_speedup_markdown(compare_worker_counts(_graded_graph(), [1]), "  ")
