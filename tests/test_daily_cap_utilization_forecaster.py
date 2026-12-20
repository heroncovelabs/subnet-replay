import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.daily_cap_utilization_forecaster import (
    SECONDS_PER_DAY,
    TIER_CRITICAL,
    TIER_EXCEEDED,
    TIER_OK,
    TIER_WARNING,
    TIER_WATCH,
    CapUtilizationForecast,
    forecastDailyCapUtilization,
)

HOUR = 3600


def sample(offset_s, cumulative_spend):
    return {"offset_s": offset_s, "cumulative_spend": cumulative_spend}


class Sample:
    def __init__(self, offset_s, cumulative_spend):
        self.offset_s = offset_s
        self.cumulative_spend = cumulative_spend


def test_happy_path_projects_average_burn_rate_to_end_of_day():
    result = forecastDailyCapUtilization(
        [sample(3 * HOUR, 10), sample(6 * HOUR, 20)], 100
    )
    assert isinstance(result, CapUtilizationForecast)
    assert result.daily_cap == Decimal(100)
    assert result.sample_count == 2
    assert result.elapsed_s == Decimal(6 * HOUR)
    assert result.current_spend == Decimal(20)
    assert result.current_utilization == Decimal("0.2")
    assert result.projected_spend == Decimal(80)
    assert result.projected_utilization == Decimal("0.8")
    assert result.projected_headroom == Decimal(20)
    assert result.projected_exhaustion_s is None
    assert result.tier == TIER_WATCH


def test_burn_rate_is_spend_per_elapsed_second():
    result = forecastDailyCapUtilization([sample(100, 5)], 1000)
    assert result.burn_rate_per_s == Decimal("0.05")


@pytest.mark.parametrize(
    "spend_at_noon, expected_tier",
    [
        (Decimal("37.4"), TIER_OK),
        (Decimal("37.5"), TIER_WATCH),
        (Decimal("44.9"), TIER_WATCH),
        (Decimal("45"), TIER_WARNING),
        (Decimal("49.9"), TIER_WARNING),
        (Decimal("50"), TIER_CRITICAL),
        (Decimal("99.9"), TIER_CRITICAL),
        (Decimal("100"), TIER_EXCEEDED),
        (Decimal("150"), TIER_EXCEEDED),
    ],
)
def test_tier_boundaries(spend_at_noon, expected_tier):
    # Half the day has elapsed, so projected utilization is twice the current.
    result = forecastDailyCapUtilization([sample(12 * HOUR, spend_at_noon)], 100)
    assert result.tier == expected_tier


def test_float_inputs_are_exact_at_thresholds():
    result = forecastDailyCapUtilization([sample(43200.0, 0.45)], 1.0)
    assert result.projected_utilization == Decimal("0.9")
    assert result.tier == TIER_WARNING


def test_projected_exhaustion_time_within_day():
    # 10 per hour from midnight reaches a cap of 150 at 15:00.
    result = forecastDailyCapUtilization([sample(6 * HOUR, 60)], 150)
    assert result.tier == TIER_CRITICAL
    assert result.projected_exhaustion_s == Decimal(15 * HOUR)
    assert result.projected_spend == Decimal(240)
    assert result.projected_headroom == Decimal(-90)


def test_projected_exhaustion_exactly_at_end_of_day():
    result = forecastDailyCapUtilization([sample(12 * HOUR, 50)], 100)
    assert result.projected_exhaustion_s == Decimal(SECONDS_PER_DAY)
    assert result.projected_utilization == Decimal(1)
    assert result.tier == TIER_CRITICAL


def test_exceeded_reports_first_sample_at_or_above_cap():
    result = forecastDailyCapUtilization(
        [sample(HOUR, 40), sample(2 * HOUR, 100), sample(3 * HOUR, 120)], 100
    )
    assert result.tier == TIER_EXCEEDED
    assert result.projected_exhaustion_s == Decimal(2 * HOUR)
    assert result.current_utilization == Decimal("1.2")


def test_samples_are_sorted_by_offset_regardless_of_input_order():
    ordered = [sample(HOUR, 1), sample(2 * HOUR, 3), sample(4 * HOUR, 8)]
    shuffled = [ordered[2], ordered[0], ordered[1]]
    assert forecastDailyCapUtilization(ordered, 50) == forecastDailyCapUtilization(shuffled, 50)
    assert forecastDailyCapUtilization(shuffled, 50).current_spend == Decimal(8)


def test_object_samples_and_extra_keys_are_accepted():
    from_objects = forecastDailyCapUtilization([Sample(HOUR, 2)], 100)
    from_mappings = forecastDailyCapUtilization(
        [{"offset_s": HOUR, "cumulative_spend": 2, "note": "ignored"}], 100
    )
    assert from_objects == from_mappings


def test_generator_input_is_accepted():
    result = forecastDailyCapUtilization((sample(h * HOUR, h) for h in (1, 2, 3)), 100)
    assert result.sample_count == 3
    assert result.current_spend == Decimal(3)


def test_empty_samples_forecast_zero_spend():
    result = forecastDailyCapUtilization([], 100)
    assert result.sample_count == 0
    assert result.elapsed_s == Decimal(0)
    assert result.current_spend == Decimal(0)
    assert result.burn_rate_per_s is None
    assert result.projected_spend == Decimal(0)
    assert result.projected_utilization == Decimal(0)
    assert result.projected_exhaustion_s is None
    assert result.tier == TIER_OK


def test_sample_at_midnight_has_no_burn_rate():
    result = forecastDailyCapUtilization([sample(0, 5)], 100)
    assert result.burn_rate_per_s is None
    assert result.projected_spend == Decimal(5)
    assert result.tier == TIER_OK


def test_zero_spend_never_exhausts_cap():
    result = forecastDailyCapUtilization([sample(HOUR, 0), sample(2 * HOUR, 0)], 10)
    assert result.burn_rate_per_s == Decimal(0)
    assert result.projected_exhaustion_s is None
    assert result.tier == TIER_OK


def test_sample_at_end_of_day_projects_current_spend():
    result = forecastDailyCapUtilization([sample(SECONDS_PER_DAY, 80)], 100)
    assert result.projected_spend == Decimal(80)
    assert result.tier == TIER_WATCH


def test_flat_spend_is_allowed():
    result = forecastDailyCapUtilization([sample(HOUR, 5), sample(2 * HOUR, 5)], 100)
    assert result.current_spend == Decimal(5)


def test_result_is_frozen():
    result = forecastDailyCapUtilization([sample(HOUR, 1)], 100)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.tier = TIER_OK


def test_independent_of_global_decimal_context():
    expected = forecastDailyCapUtilization([sample(7 * HOUR, 13)], 97)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        assert forecastDailyCapUtilization([sample(7 * HOUR, 13)], 97) == expected


@pytest.mark.parametrize("cap", [0, -1, Decimal("-0.5"), 0.0])
def test_non_positive_cap_rejected(cap):
    with pytest.raises(ValueError):
        forecastDailyCapUtilization([], cap)


@pytest.mark.parametrize("cap", [float("inf"), float("nan"), Decimal("Infinity"), Decimal("NaN")])
def test_non_finite_cap_rejected(cap):
    with pytest.raises(ValueError):
        forecastDailyCapUtilization([], cap)


@pytest.mark.parametrize("cap", ["100", None, True, [100]])
def test_non_numeric_cap_rejected(cap):
    with pytest.raises(TypeError):
        forecastDailyCapUtilization([], cap)


@pytest.mark.parametrize("samples", [None, "abc", b"abc", {"offset_s": 1}, 5])
def test_non_iterable_samples_rejected(samples):
    with pytest.raises(TypeError):
        forecastDailyCapUtilization(samples, 100)


@pytest.mark.parametrize("item", [None, "x", 3, 1.5, Decimal(1)])
def test_non_record_sample_rejected(item):
    with pytest.raises(TypeError, match="sample 0"):
        forecastDailyCapUtilization([item], 100)


@pytest.mark.parametrize(
    "record, field",
    [
        ({"cumulative_spend": 1}, "offset_s"),
        ({"offset_s": 1}, "cumulative_spend"),
    ],
)
def test_missing_field_rejected(record, field):
    with pytest.raises(ValueError, match=field):
        forecastDailyCapUtilization([record], 100)


@pytest.mark.parametrize(
    "record",
    [
        sample("1", 1),
        sample(1, "1"),
        sample(True, 1),
        sample(1, None),
    ],
)
def test_non_numeric_fields_rejected(record):
    with pytest.raises(TypeError):
        forecastDailyCapUtilization([record], 100)


@pytest.mark.parametrize(
    "record",
    [
        sample(-1, 1),
        sample(SECONDS_PER_DAY + 1, 1),
        sample(HOUR, -1),
        sample(float("nan"), 1),
        sample(HOUR, float("inf")),
    ],
)
def test_invalid_values_rejected(record):
    with pytest.raises(ValueError):
        forecastDailyCapUtilization([record], 100)


def test_duplicate_offsets_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        forecastDailyCapUtilization([sample(HOUR, 1), sample(HOUR, 2)], 100)


def test_decreasing_cumulative_spend_rejected():
    with pytest.raises(ValueError, match="decreases"):
        forecastDailyCapUtilization([sample(2 * HOUR, 1), sample(HOUR, 2)], 100)
