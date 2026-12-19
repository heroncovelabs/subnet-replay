import math
from dataclasses import FrozenInstanceError, dataclass

import pytest

from subnet_replay.wall_time_breakdown import PHASES, PhaseBreakdown, summarize_wall_time_phases


def job(cohort, queue=0.0, setup=0.0, execution=0.0, verification=0.0, grading=0.0):
    return {
        "cohort": cohort,
        "queue_wait_s": queue,
        "setup_s": setup,
        "execution_s": execution,
        "verification_s": verification,
        "grading_s": grading,
    }


@dataclass
class Trace:
    cohort: str
    queue_wait_s: float
    setup_s: float
    execution_s: float
    verification_s: float
    grading_s: float


def test_happy_path_totals_and_dominant_phase():
    traces = [
        job("c-a", queue=1.0, setup=2.0, execution=10.0, verification=0.5, grading=1.5),
        job("c-a", queue=3.0, setup=2.0, execution=6.0, verification=0.5, grading=2.5),
    ]
    [row] = summarize_wall_time_phases(traces)
    assert row == PhaseBreakdown(
        cohort="c-a",
        job_count=2,
        queue_wait_s=4.0,
        setup_s=4.0,
        execution_s=16.0,
        verification_s=1.0,
        grading_s=4.0,
        wall_time_s=29.0,
        dominant_phase="execution",
    )
    assert row.mean_wall_time_s == 14.5


def test_phase_totals_and_shares_follow_phase_order():
    [row] = summarize_wall_time_phases([job("c", queue=1, setup=1, execution=4, verification=1, grading=1)])
    assert list(row.phase_totals()) == list(PHASES)
    assert row.phase_totals() == {
        "queue_wait": 1.0,
        "setup": 1.0,
        "execution": 4.0,
        "verification": 1.0,
        "grading": 1.0,
    }
    shares = row.phase_shares()
    assert list(shares) == list(PHASES)
    assert shares["execution"] == 0.5
    assert shares["queue_wait"] == 0.125
    assert math.fsum(shares.values()) == pytest.approx(1.0)


def test_each_phase_can_be_the_bottleneck():
    traces = [job(f"c-{phase}", **{key: 9.0}) for phase, key in zip(
        PHASES, ("queue", "setup", "execution", "verification", "grading")
    )]
    rows = summarize_wall_time_phases(traces)
    assert {row.cohort: row.dominant_phase for row in rows} == {f"c-{phase}": phase for phase in PHASES}


def test_cohorts_sorted_and_independent():
    traces = [
        job("zeta", queue=5.0, execution=1.0),
        job("alpha", grading=3.0, execution=2.0),
        job("zeta", queue=1.0, execution=2.0),
    ]
    rows = summarize_wall_time_phases(traces)
    assert [row.cohort for row in rows] == ["alpha", "zeta"]
    assert (rows[0].job_count, rows[0].dominant_phase, rows[0].wall_time_s) == (1, "grading", 5.0)
    assert (rows[1].job_count, rows[1].dominant_phase, rows[1].wall_time_s) == (2, "queue_wait", 9.0)


def test_dominant_is_by_cohort_total_not_by_single_job():
    traces = [
        job("c", queue=10.0, execution=1.0),
        job("c", queue=0.0, execution=6.0),
        job("c", queue=0.0, execution=6.0),
    ]
    [row] = summarize_wall_time_phases(traces)
    assert row.dominant_phase == "execution"


def test_tie_goes_to_earlier_phase():
    [row] = summarize_wall_time_phases([job("c", setup=2.0, verification=2.0, grading=2.0)])
    assert row.dominant_phase == "setup"


def test_zero_wall_time_has_no_dominant_phase_and_zero_shares():
    [row] = summarize_wall_time_phases([job("c"), job("c")])
    assert row.wall_time_s == 0.0
    assert row.dominant_phase is None
    assert row.mean_wall_time_s == 0.0
    assert row.phase_shares() == {phase: 0.0 for phase in PHASES}


def test_accepts_objects_and_int_durations():
    [row] = summarize_wall_time_phases([Trace("c", 1, 2, 3, 4, 5)])
    assert row.grading_s == 5.0 and isinstance(row.grading_s, float)
    assert row.wall_time_s == 15.0
    assert row.dominant_phase == "grading"


def test_accepts_generator_and_empty_input():
    assert summarize_wall_time_phases([]) == []
    rows = summarize_wall_time_phases(job("c", execution=1.0) for _ in range(3))
    assert rows[0].job_count == 3


def test_output_is_deterministic_regardless_of_input_order():
    traces = [job(f"c{i % 3}", queue=0.1 * i, execution=0.2, grading=0.3 * (i % 2)) for i in range(30)]
    assert summarize_wall_time_phases(traces) == summarize_wall_time_phases(list(reversed(traces)))


def test_breakdown_is_frozen():
    [row] = summarize_wall_time_phases([job("c", execution=1.0)])
    with pytest.raises(FrozenInstanceError):
        row.execution_s = 2.0


@pytest.mark.parametrize("traces", [None, "abc", b"abc", {"cohort": "c"}])
def test_rejects_non_iterable_traces(traces):
    with pytest.raises(TypeError):
        summarize_wall_time_phases(traces)


@pytest.mark.parametrize("cohort", ["", "   ", 7, None])
def test_rejects_invalid_cohort(cohort):
    with pytest.raises(ValueError, match="trace 0"):
        summarize_wall_time_phases([job(cohort, execution=1.0)])


@pytest.mark.parametrize("field", [f"{phase}_s" for phase in PHASES])
def test_rejects_missing_phase(field):
    trace = job("c", execution=1.0)
    del trace[field]
    with pytest.raises(ValueError, match=f"trace 1: missing required field '{field}'"):
        summarize_wall_time_phases([job("c"), trace])


@pytest.mark.parametrize("value", [-0.5, math.nan, math.inf, True, "1.0", None])
def test_rejects_invalid_duration(value):
    with pytest.raises(ValueError, match="setup_s"):
        summarize_wall_time_phases([job("c", setup=value)])
