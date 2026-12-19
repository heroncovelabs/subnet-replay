import math
from dataclasses import FrozenInstanceError

import pytest

from subnet_replay.wall_time_sla_bucket_report import (
    CohortSlaBuckets,
    WallTimeSample,
    WallTimeSlaReport,
    build_wall_time_sla_buckets,
)


def samples(cohort, *wall_times):
    return [WallTimeSample(cohort, wall_time) for wall_time in wall_times]


def test_buckets_per_cohort_happy_path():
    data = samples("beta", 10, 61, 80, 100) + samples("alpha", 5, 59.5)
    report = build_wall_time_sla_buckets(data, target_s=60, grace_s=30)
    assert isinstance(report, WallTimeSlaReport)
    assert report.cohorts == (
        CohortSlaBuckets("alpha", under_target=2, within_grace=0, breached=0),
        CohortSlaBuckets("beta", under_target=1, within_grace=2, breached=1),
    )
    assert [row.jobs for row in report.cohorts] == [2, 4]
    assert [row.breach_rate for row in report.cohorts] == [0.0, 0.25]


def test_bucket_boundaries_are_inclusive_upper_bounds():
    data = samples("c", 60, 60.0001, 90, 90.0001)
    [row] = build_wall_time_sla_buckets(data, target_s=60, grace_s=30).cohorts
    assert (row.under_target, row.within_grace, row.breached) == (1, 2, 1)


def test_zero_wall_time_is_under_target():
    [row] = build_wall_time_sla_buckets(samples("c", 0), target_s=1, grace_s=0).cohorts
    assert (row.under_target, row.within_grace, row.breached) == (1, 0, 0)


def test_zero_grace_sends_everything_over_target_to_breached():
    [row] = build_wall_time_sla_buckets(samples("c", 10, 10.5, 11), target_s=10, grace_s=0).cohorts
    assert (row.under_target, row.within_grace, row.breached) == (1, 0, 2)
    assert row.breach_rate == pytest.approx(2 / 3)


def test_total_aggregates_all_cohorts():
    data = samples("a", 1, 15) + samples("b", 12, 30, 40)
    total = build_wall_time_sla_buckets(data, target_s=10, grace_s=10).total
    assert total == CohortSlaBuckets("TOTAL", under_target=1, within_grace=2, breached=2)
    assert total.jobs == 5
    assert total.breach_rate == pytest.approx(0.4)


def test_empty_samples_yield_empty_report():
    report = build_wall_time_sla_buckets([], target_s=10, grace_s=5)
    assert report.cohorts == ()
    assert report.total.jobs == 0
    assert report.total.breach_rate is None
    assert report.render() == (
        "# Wall-time SLA buckets (target 10s, grace 5s)\n"
        "\n"
        "| Cohort | Jobs | Under target | Within grace | Breached | Breach rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| TOTAL | 0 | 0 | 0 | 0 | n/a |\n"
    )


def test_render_is_exact_and_sorted():
    data = samples("zeta", 1, 2, 3) + samples("alpha", 1.5, 7, 12)
    report = build_wall_time_sla_buckets(data, target_s=2.5, grace_s=5)
    assert report.render() == (
        "# Wall-time SLA buckets (target 2.5s, grace 5s)\n"
        "\n"
        "| Cohort | Jobs | Under target | Within grace | Breached | Breach rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| alpha | 3 | 1 | 1 | 1 | 33.3% |\n"
        "| zeta | 3 | 2 | 1 | 0 | 0.0% |\n"
        "| TOTAL | 6 | 3 | 2 | 1 | 16.7% |\n"
    )


def test_render_is_deterministic_regardless_of_input_order():
    data = samples("b", 5, 50) + samples("a", 20) + samples("b", 15)
    first = build_wall_time_sla_buckets(data, target_s=10, grace_s=10).render()
    second = build_wall_time_sla_buckets(list(reversed(data)), target_s=10, grace_s=10).render()
    assert first == second


def test_render_escapes_cohort_cells():
    report = build_wall_time_sla_buckets(samples("a|b\nc", 1), target_s=1, grace_s=0)
    assert "| a\\|b c | 1 | 1 | 0 | 0 | 0.0% |" in report.render()


def test_accepts_generator_input():
    report = build_wall_time_sla_buckets(
        (WallTimeSample("g", t) for t in (1, 2, 3)), target_s=2, grace_s=0
    )
    assert report.total == CohortSlaBuckets("TOTAL", 2, 0, 1)


def test_dataclasses_are_frozen():
    sample = WallTimeSample("c", 1.0)
    with pytest.raises(FrozenInstanceError):
        sample.wall_time_s = 2.0
    report = build_wall_time_sla_buckets([sample], target_s=1, grace_s=0)
    with pytest.raises(FrozenInstanceError):
        report.cohorts = ()


@pytest.mark.parametrize("cohort", ["", "   ", None, 7])
def test_sample_rejects_invalid_cohort(cohort):
    with pytest.raises(ValueError, match="cohort"):
        WallTimeSample(cohort, 1.0)


@pytest.mark.parametrize("wall_time", [-0.1, math.inf, math.nan])
def test_sample_rejects_invalid_wall_time_value(wall_time):
    with pytest.raises(ValueError, match="wall_time_s"):
        WallTimeSample("c", wall_time)


@pytest.mark.parametrize("wall_time", [True, "1", None])
def test_sample_rejects_non_numeric_wall_time(wall_time):
    with pytest.raises(TypeError, match="wall_time_s"):
        WallTimeSample("c", wall_time)


@pytest.mark.parametrize("target_s", [0, -1, math.inf, math.nan, True, "10", None])
def test_rejects_invalid_target(target_s):
    with pytest.raises(ValueError, match="target_s"):
        build_wall_time_sla_buckets([], target_s=target_s, grace_s=0)


@pytest.mark.parametrize("grace_s", [-1, math.inf, math.nan, False, "5", None])
def test_rejects_invalid_grace(grace_s):
    with pytest.raises(ValueError, match="grace_s"):
        build_wall_time_sla_buckets([], target_s=10, grace_s=grace_s)


def test_parameters_validated_before_samples_consumed():
    def exploding():
        raise AssertionError("samples consumed")
        yield

    with pytest.raises(ValueError, match="target_s"):
        build_wall_time_sla_buckets(exploding(), target_s=0, grace_s=0)


@pytest.mark.parametrize("bad", [None, "abc", b"abc"])
def test_rejects_non_iterable_samples(bad):
    with pytest.raises(TypeError, match="samples"):
        build_wall_time_sla_buckets(bad, target_s=1, grace_s=0)


def test_rejects_non_sample_items():
    with pytest.raises(TypeError, match="sample 1"):
        build_wall_time_sla_buckets(
            [WallTimeSample("c", 1), {"cohort": "c", "wall_time_s": 1}], target_s=1, grace_s=0
        )
