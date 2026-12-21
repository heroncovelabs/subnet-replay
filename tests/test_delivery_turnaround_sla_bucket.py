import math
from dataclasses import FrozenInstanceError

import pytest

from subnet_replay.delivery_turnaround_sla_bucket import (
    DEFAULT_THRESHOLDS,
    PRIVATE_REPO,
    PUBLIC_REPO,
    REPO_COHORTS,
    CohortTurnaroundBuckets,
    DeliveryTurnaroundSample,
    RepoCohortComparison,
    SlaThresholds,
    TurnaroundSlaReport,
    bucket_delivery_turnaround,
    compare_repo_cohorts,
    turnaround_sla_bucket,
)

PUBLIC = "public repo"
PRIVATE = "private repo"


def samples(cohort, *minutes):
    return [DeliveryTurnaroundSample(cohort, value) for value in minutes]


def test_default_thresholds_match_the_four_sla_buckets():
    assert DEFAULT_THRESHOLDS == SlaThresholds(
        under_minutes=5.0, lower_minutes=15.0, upper_minutes=30.0
    )
    assert REPO_COHORTS == (PRIVATE_REPO, PUBLIC_REPO)
    assert (PUBLIC_REPO, PRIVATE_REPO) == (PUBLIC, PRIVATE)


# --- sample validation ----------------------------------------------------


@pytest.mark.parametrize("cohort", ["", "   ", "\n\t"])
def test_blank_cohort_is_rejected(cohort):
    with pytest.raises(ValueError):
        DeliveryTurnaroundSample(cohort, 1.0)


@pytest.mark.parametrize("cohort", [None, 7, b"public repo"])
def test_non_string_cohort_is_rejected(cohort):
    with pytest.raises(ValueError):
        DeliveryTurnaroundSample(cohort, 1.0)


@pytest.mark.parametrize("minutes", [-0.001, -90.0, math.inf, -math.inf, math.nan])
def test_out_of_range_turnaround_is_rejected(minutes):
    with pytest.raises(ValueError):
        DeliveryTurnaroundSample(PUBLIC, minutes)


@pytest.mark.parametrize("minutes", [True, "5", None, [5], 5j])
def test_non_numeric_turnaround_is_rejected(minutes):
    with pytest.raises(TypeError):
        DeliveryTurnaroundSample(PUBLIC, minutes)


def test_sample_is_frozen_and_strips_cohort_whitespace():
    sample = DeliveryTurnaroundSample(f"  {PUBLIC}\t", 12)
    assert sample.cohort == PUBLIC
    assert sample.turnaround_minutes == 12
    with pytest.raises(FrozenInstanceError):
        sample.turnaround_minutes = 14  # type: ignore[misc]


def test_zero_turnaround_is_valid():
    assert DeliveryTurnaroundSample(PUBLIC, 0).turnaround_minutes == 0.0


# --- threshold validation -------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"under_minutes": 5, "lower_minutes": 5, "upper_minutes": 30},
        {"under_minutes": 20, "lower_minutes": 15, "upper_minutes": 30},
        {"under_minutes": 5, "lower_minutes": 30, "upper_minutes": 30},
        {"under_minutes": 5, "lower_minutes": 15, "upper_minutes": 15},
    ],
)
def test_thresholds_must_be_strictly_increasing(kwargs):
    with pytest.raises(ValueError):
        SlaThresholds(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"under_minutes": 0, "lower_minutes": 15, "upper_minutes": 30},
        {"under_minutes": -1, "lower_minutes": 15, "upper_minutes": 30},
        {"under_minutes": 5, "lower_minutes": 15, "upper_minutes": math.inf},
        {"under_minutes": 5, "lower_minutes": math.nan, "upper_minutes": 30},
    ],
)
def test_thresholds_must_be_finite_and_positive(kwargs):
    with pytest.raises(ValueError):
        SlaThresholds(**kwargs)


@pytest.mark.parametrize("kwargs", [{"under_minutes": True}, {"lower_minutes": "15"}])
def test_thresholds_must_be_numbers(kwargs):
    with pytest.raises(TypeError):
        SlaThresholds(**kwargs)


def test_thresholds_are_frozen():
    thresholds = SlaThresholds()
    with pytest.raises(FrozenInstanceError):
        thresholds.under_minutes = 1  # type: ignore[misc]


# --- bucket classification ------------------------------------------------


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [
        (0, "<5m"),
        (0.0, "<5m"),
        (4.999, "<5m"),
        (5, "5-15m"),
        (5.0, "5-15m"),
        (14.999, "5-15m"),
        (15, "15-30m"),
        (15.0, "15-30m"),
        (29.999, "15-30m"),
        (30, ">=30m"),
        (30.0, ">=30m"),
        (120.5, ">=30m"),
    ],
)
def test_turnaround_sla_bucket_boundaries(minutes, expected):
    assert turnaround_sla_bucket(DeliveryTurnaroundSample(PUBLIC, minutes)) == expected


def test_turnaround_sla_bucket_rejects_other_types():
    with pytest.raises(TypeError):
        turnaround_sla_bucket({"cohort": PUBLIC, "turnaround_minutes": 5})  # type: ignore[arg-type]


def test_happy_path_splits_samples_into_four_buckets_per_cohort():
    data = samples(PUBLIC, 1, 4.5, 5, 10, 15, 30) + samples(PRIVATE, 0, 29.9, 30, 45, 120)
    report = bucket_delivery_turnaround(data)
    assert isinstance(report, TurnaroundSlaReport)
    assert report.thresholds == DEFAULT_THRESHOLDS
    assert report.cohorts == (
        CohortTurnaroundBuckets(
            PRIVATE, under_5m=1, from_5m_to_15m=0, from_15m_to_30m=1, over_30m=3
        ),
        CohortTurnaroundBuckets(
            PUBLIC, under_5m=2, from_5m_to_15m=2, from_15m_to_30m=1, over_30m=1
        ),
    )
    assert [row.deliveries for row in report.cohorts] == [5, 6]


def test_boundary_value_five_goes_to_the_higher_bucket():
    data = samples(PUBLIC, 4.9999, 5, 5.0001)
    [row] = bucket_delivery_turnaround(data).cohorts
    assert (row.under_5m, row.from_5m_to_15m, row.from_15m_to_30m, row.over_30m) == (1, 2, 0, 0)


def test_boundary_value_fifteen_goes_to_the_higher_bucket():
    data = samples(PRIVATE, 14.9999, 15, 15.0001)
    [row] = bucket_delivery_turnaround(data).cohorts
    assert (row.under_5m, row.from_5m_to_15m, row.from_15m_to_30m, row.over_30m) == (0, 1, 2, 0)


def test_boundary_value_thirty_goes_to_the_higher_bucket():
    data = samples(PRIVATE, 29.9999, 30, 30.0001)
    [row] = bucket_delivery_turnaround(data).cohorts
    assert (row.under_5m, row.from_5m_to_15m, row.from_15m_to_30m, row.over_30m) == (0, 0, 1, 2)


def test_zero_turnaround_lands_in_under_five_minutes():
    [row] = bucket_delivery_turnaround(samples(PUBLIC, 0)).cohorts
    assert row.under_5m == 1
    assert row.deliveries == 1


# --- in-SLA rate and shares ------------------------------------------------


def test_in_sla_rate_and_bucket_shares():
    [row] = bucket_delivery_turnaround(
        samples(PUBLIC, 1, 2, 10, 20, 40)
    ).cohorts
    assert row.deliveries == 5
    assert row.in_sla == 3
    assert row.in_sla_rate == pytest.approx(3 / 5)
    assert row.share("under_5m") == pytest.approx(2 / 5)
    assert row.share("from_5m_to_15m") == pytest.approx(1 / 5)
    assert row.share("from_15m_to_30m") == pytest.approx(1 / 5)
    assert row.share("over_30m") == pytest.approx(1 / 5)


def test_share_rejects_an_unknown_bucket():
    [row] = bucket_delivery_turnaround(samples(PUBLIC, 1)).cohorts
    with pytest.raises(ValueError):
        row.share("over_60m")


def test_total_pools_every_cohort():
    data = samples(PUBLIC, 1, 10, 40) + samples(PRIVATE, 2, 20)
    total = bucket_delivery_turnaround(data).total
    assert total == CohortTurnaroundBuckets(
        "TOTAL", under_5m=2, from_5m_to_15m=1, from_15m_to_30m=1, over_30m=1
    )
    assert total.deliveries == 5
    assert total.in_sla_rate == pytest.approx(3 / 5)


def test_for_cohort_lookup_and_missing_cohort():
    report = bucket_delivery_turnaround(samples(PUBLIC, 1) + samples(PRIVATE, 40))
    assert report.for_cohort(PUBLIC) is not None
    assert report.for_cohort(PRIVATE).over_30m == 1  # type: ignore[union-attr]
    assert report.for_cohort("unknown cohort") is None


# --- ordering, emptiness and determinism -----------------------------------


def test_rows_are_sorted_by_ascending_cohort_name():
    data = (
        samples("zeta", 1)
        + samples(PUBLIC, 1)
        + samples("alpha", 1)
        + samples(PRIVATE, 1)
    )
    report = bucket_delivery_turnaround(data)
    assert [row.cohort for row in report.cohorts] == sorted(
        ["zeta", PUBLIC, "alpha", PRIVATE]
    )


def test_repeated_samples_are_aggregated_per_cohort():
    data = samples(PUBLIC, 1, 2) + samples(PUBLIC, 3, 4)
    [row] = bucket_delivery_turnaround(data).cohorts
    assert row.under_5m == 4


def test_empty_samples_yield_an_empty_report():
    report = bucket_delivery_turnaround([])
    assert report.cohorts == ()
    assert report.total.deliveries == 0
    assert report.total.in_sla_rate is None
    assert report.total.share("over_30m") is None


def test_input_is_never_mutated():
    data = samples(PUBLIC, 3, 12, 40)
    before = list(data)
    bucket_delivery_turnaround(data)
    compare_repo_cohorts(data)
    assert data == before


def test_output_is_deterministic_for_shuffled_input():
    data = samples(PUBLIC, 1, 10, 40) + samples(PRIVATE, 2, 20, 55)
    first = bucket_delivery_turnaround(data)
    second = bucket_delivery_turnaround(list(reversed(data)))
    assert first == second
    assert first.render() == second.render()


def test_generator_input_is_consumed_once():
    report = bucket_delivery_turnaround(
        DeliveryTurnaroundSample(PUBLIC, value) for value in (1, 40)
    )
    [row] = report.cohorts
    assert (row.under_5m, row.over_30m) == (1, 1)


# --- invalid collection input ---------------------------------------------


@pytest.mark.parametrize("bad", [None, "public repo", b"xy", 5, object()])
def test_non_iterable_samples_are_rejected(bad):
    with pytest.raises(TypeError):
        bucket_delivery_turnaround(bad)  # type: ignore[arg-type]


def test_unordered_sample_collections_are_rejected():
    with pytest.raises(TypeError):
        bucket_delivery_turnaround({DeliveryTurnaroundSample(PUBLIC, 1)})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        {"cohort": PUBLIC, "turnaround_minutes": 5},
        (PUBLIC, 5),
        "public repo",
        None,
        5,
    ],
)
def test_samples_of_the_wrong_type_are_rejected(bad):
    with pytest.raises(TypeError):
        bucket_delivery_turnaround([DeliveryTurnaroundSample(PUBLIC, 1), bad])  # type: ignore[list-item]


def test_thresholds_must_be_a_sla_thresholds_instance():
    with pytest.raises(TypeError):
        bucket_delivery_turnaround(samples(PUBLIC, 1), thresholds=(5, 15, 30))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compare_repo_cohorts(samples(PUBLIC, 1), thresholds={"under_minutes": 5})  # type: ignore[arg-type]


# --- custom thresholds -----------------------------------------------------


def test_custom_thresholds_rebucket_every_sample():
    thresholds = SlaThresholds(under_minutes=1, lower_minutes=2, upper_minutes=3)
    data = samples(PUBLIC, 0.5, 1, 2, 3)
    [row] = bucket_delivery_turnaround(data, thresholds=thresholds).cohorts
    assert row == CohortTurnaroundBuckets(
        PUBLIC, under_5m=1, from_5m_to_15m=1, from_15m_to_30m=1, over_30m=1
    )


def test_report_records_the_thresholds_used():
    thresholds = SlaThresholds(under_minutes=2, lower_minutes=4, upper_minutes=8)
    report = bucket_delivery_turnaround(samples(PUBLIC, 1), thresholds=thresholds)
    assert report.thresholds is thresholds


# --- render ----------------------------------------------------------------


def test_render_is_exact_and_sorted():
    data = samples("zeta", 1, 20) + samples(PUBLIC, 1.5, 7, 12, 40)
    report = bucket_delivery_turnaround(data)
    assert report.render() == (
        "# Delivery turnaround SLA buckets (<5m, 5-15m, 15-30m, >=30m)\n"
        "\n"
        "| Cohort | Deliveries | <5m | 5-15m | 15-30m | >=30m | In-SLA rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| public repo | 4 | 1 | 2 | 0 | 1 | 75.0% |\n"
        "| zeta | 2 | 1 | 0 | 1 | 0 | 50.0% |\n"
        "| TOTAL | 6 | 2 | 2 | 1 | 1 | 66.7% |\n"
    )


def test_render_empty_report_has_total_only():
    assert bucket_delivery_turnaround([]).render() == (
        "# Delivery turnaround SLA buckets (<5m, 5-15m, 15-30m, >=30m)\n"
        "\n"
        "| Cohort | Deliveries | <5m | 5-15m | 15-30m | >=30m | In-SLA rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| TOTAL | 0 | 0 | 0 | 0 | 0 | n/a |\n"
    )


def test_render_escapes_pipes_and_newlines_in_cohort_names():
    report = bucket_delivery_turnaround(samples("a|b\nc", 1))
    assert "| a\\|b c | 1 | 1 | 0 | 0 | 0 | 100.0% |" in report.render()


# --- public repo vs private repo comparison --------------------------------


def test_compare_repo_cohorts_splits_the_two_cohorts():
    data = samples(PUBLIC, 1, 2, 10, 40) + samples(PRIVATE, 3, 20, 30)
    comparison = compare_repo_cohorts(data)
    assert isinstance(comparison, RepoCohortComparison)
    assert comparison.comparable
    assert comparison.public_repo == CohortTurnaroundBuckets(
        PUBLIC, under_5m=2, from_5m_to_15m=1, from_15m_to_30m=0, over_30m=1
    )
    assert comparison.private_repo == CohortTurnaroundBuckets(
        PRIVATE, under_5m=1, from_5m_to_15m=0, from_15m_to_30m=1, over_30m=1
    )
    assert comparison.cohorts == (comparison.private_repo, comparison.public_repo)


def test_compare_repo_cohorts_deltas_are_public_minus_private():
    data = samples(PUBLIC, 1, 2, 10, 40) + samples(PRIVATE, 3, 20, 30)
    comparison = compare_repo_cohorts(data)
    public_rate = comparison.public_repo.in_sla_rate  # type: ignore[union-attr]
    private_rate = comparison.private_repo.in_sla_rate  # type: ignore[union-attr]
    assert comparison.in_sla_rate_delta == pytest.approx(public_rate - private_rate)
    assert comparison.in_sla_rate_delta == pytest.approx(0.75 - 1 / 3)
    assert comparison.share_delta("under_5m") == pytest.approx(2 / 4 - 1 / 3)
    assert comparison.share_delta("over_30m") == pytest.approx(1 / 4 - 1 / 3)


def test_compare_repo_cohorts_ignores_other_cohorts():
    data = samples(PUBLIC, 1) + samples(PRIVATE, 20, 40) + samples("other cohort", 50)
    comparison = compare_repo_cohorts(data)
    assert comparison.public_repo.deliveries == 1  # type: ignore[union-attr]
    assert comparison.private_repo.deliveries == 2  # type: ignore[union-attr]


def test_compare_repo_cohorts_with_missing_cohort_is_not_comparable():
    only_public = compare_repo_cohorts(samples(PUBLIC, 1, 2))
    assert only_public.public_repo is not None
    assert only_public.private_repo is None
    assert not only_public.comparable
    assert only_public.in_sla_rate_delta is None
    assert only_public.share_delta("under_5m") is None
    assert only_public.cohorts == (only_public.public_repo,)

    only_private = compare_repo_cohorts(samples(PRIVATE, 1))
    assert only_private.public_repo is None
    assert not only_private.comparable
    assert only_private.in_sla_rate_delta is None

    empty = compare_repo_cohorts([])
    assert empty.public_repo is None and empty.private_repo is None
    assert not empty.comparable
    assert empty.cohorts == ()


def test_compare_repo_cohorts_share_delta_rejects_unknown_bucket():
    comparison = compare_repo_cohorts(samples(PUBLIC, 1) + samples(PRIVATE, 1))
    with pytest.raises(ValueError):
        comparison.share_delta("unknown")


def test_compare_repo_cohorts_render():
    data = samples(PUBLIC, 1, 2, 10, 40) + samples(PRIVATE, 3, 20, 30)
    assert compare_repo_cohorts(data).render() == (
        "| Cohort | Deliveries | <5m | 5-15m | 15-30m | >=30m | In-SLA rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| private repo | 3 | 1 | 0 | 1 | 1 | 33.3% |\n"
        "| public repo | 4 | 2 | 1 | 0 | 1 | 75.0% |\n"
        "| Delta (public - private) | | | | | | +41.7pp |\n"
    )


def test_compare_repo_cohorts_render_missing_cohort_shows_na():
    assert compare_repo_cohorts(samples(PUBLIC, 1)).render() == (
        "| Cohort | Deliveries | <5m | 5-15m | 15-30m | >=30m | In-SLA rate |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| public repo | 1 | 1 | 0 | 0 | 0 | 100.0% |\n"
        "| Delta (public - private) | | | | | | n/a |\n"
    )


def test_compare_repo_cohorts_accepts_custom_thresholds():
    thresholds = SlaThresholds(under_minutes=1, lower_minutes=2, upper_minutes=3)
    comparison = compare_repo_cohorts(
        samples(PUBLIC, 0.5, 2.5) + samples(PRIVATE, 1.5, 3), thresholds=thresholds
    )
    assert comparison.public_repo == CohortTurnaroundBuckets(  # type: ignore[union-attr]
        PUBLIC, under_5m=1, from_5m_to_15m=0, from_15m_to_30m=1, over_30m=0
    )
    assert comparison.private_repo == CohortTurnaroundBuckets(  # type: ignore[union-attr]
        PRIVATE, under_5m=0, from_5m_to_15m=1, from_15m_to_30m=0, over_30m=1
    )


def test_bucket_row_to_dict_has_a_fixed_key_order():
    [row] = bucket_delivery_turnaround(samples(PUBLIC, 1, 10)).cohorts
    assert list(row.to_dict()) == [
        "cohort",
        "deliveries",
        "under_5m",
        "from_5m_to_15m",
        "from_15m_to_30m",
        "over_30m",
        "in_sla",
        "in_sla_rate",
    ]
    assert row.to_dict()["in_sla_rate"] == pytest.approx(1.0)
