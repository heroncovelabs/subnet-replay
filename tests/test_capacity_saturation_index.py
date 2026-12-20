import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.capacity_saturation_index import (
    STATE_OK,
    STATE_SATURATED,
    STATE_WARNING,
    CapacitySaturationReport,
    SaturationInterval,
    capacitySaturationIndex,
)

LIMITS = {"warning": 0.8, "saturated": 1}


def row(interval, load, capacity):
    return {"interval": interval, "load": load, "capacity": capacity}


class Row:
    def __init__(self, interval, load, capacity):
        self.interval = interval
        self.load = load
        self.capacity = capacity


def test_happy_path_flags_each_interval_and_aggregates_index():
    report = capacitySaturationIndex(
        [row(0, 50, 100), row(1, 80, 100), row(2, 120, 100), row(3, 100, 100)], LIMITS
    )
    assert isinstance(report, CapacitySaturationReport)
    assert [item.state for item in report.intervals] == [
        STATE_OK,
        STATE_WARNING,
        STATE_SATURATED,
        STATE_SATURATED,
    ]
    assert [item.utilization for item in report.intervals] == [
        Decimal("0.5"),
        Decimal("0.8"),
        Decimal("1.2"),
        Decimal(1),
    ]
    assert (report.ok_count, report.warning_count, report.saturated_count) == (1, 1, 2)
    assert report.saturation_index == Decimal("0.5")
    assert report.peak_utilization == Decimal("1.2")
    assert report.warning_limit == Decimal("0.8")
    assert report.saturated_limit == Decimal(1)


def test_interval_exposes_headroom_and_saturated_flag():
    report = capacitySaturationIndex([row("a", 30, 40), row("b", 50, 40)], LIMITS)
    first, second = report.intervals
    assert first == SaturationInterval("a", Decimal(30), Decimal(40), Decimal("0.75"), STATE_OK)
    assert first.headroom == Decimal(10) and not first.saturated
    assert second.headroom == Decimal(-10) and second.saturated


def test_thresholds_are_inclusive_and_floats_are_exact():
    report = capacitySaturationIndex(
        [row(0, 0.3, 0.4), row(1, 0.36, 0.4)], {"warning": 0.75, "saturated": 0.9}
    )
    assert [item.state for item in report.intervals] == [STATE_WARNING, STATE_SATURATED]
    assert report.intervals[0].load == Decimal("0.3")


def test_object_records_and_decimal_values_are_accepted():
    report = capacitySaturationIndex(
        [Row(1, Decimal("9.5"), Decimal(10))], {"warning": Decimal("0.9"), "saturated": Decimal("0.95")}
    )
    assert report.intervals[0].state == STATE_SATURATED
    assert report.saturation_index == Decimal(1)


def test_input_order_is_preserved():
    report = capacitySaturationIndex([row(5, 1, 10), row(2, 2, 10), row(9, 3, 10)], LIMITS)
    assert [item.interval for item in report.intervals] == [5, 2, 9]


def test_empty_series_yields_zero_index():
    report = capacitySaturationIndex(iter([]), LIMITS)
    assert report.intervals == ()
    assert report.ok_count == report.warning_count == report.saturated_count == 0
    assert report.saturation_index == Decimal(0)
    assert report.peak_utilization is None


def test_zero_capacity_with_load_is_unbounded_saturation():
    report = capacitySaturationIndex([row(0, 5, 0), row(1, 10, 100)], LIMITS)
    outage = report.intervals[0]
    assert outage.utilization is None
    assert outage.state == STATE_SATURATED
    assert report.peak_utilization is None


def test_zero_capacity_without_load_is_ok():
    report = capacitySaturationIndex([row(0, 0, 0), row(1, -0.0, 10)], LIMITS)
    assert [item.utilization for item in report.intervals] == [Decimal(0), Decimal(0)]
    assert all(item.state == STATE_OK for item in report.intervals)
    assert report.peak_utilization == Decimal(0)


def test_equal_limits_skip_warning_state():
    report = capacitySaturationIndex(
        [row(0, 89, 100), row(1, 90, 100)], {"warning": 0.9, "saturated": 0.9}
    )
    assert [item.state for item in report.intervals] == [STATE_OK, STATE_SATURATED]


def test_index_repeating_fraction_is_deterministic():
    series = [row(0, 1, 1), row(1, 0, 1), row(2, 0, 1)]
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        report = capacitySaturationIndex(series, LIMITS)
    assert report.saturation_index == Decimal(1) / Decimal(3)
    assert report == capacitySaturationIndex(series, LIMITS)


def test_results_are_immutable():
    report = capacitySaturationIndex([row(0, 1, 2)], LIMITS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.saturation_index = Decimal(1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.intervals[0].state = STATE_SATURATED


@pytest.mark.parametrize("series", [None, "abc", {"interval": 0}, 42])
def test_rejects_non_iterable_series(series):
    with pytest.raises(TypeError):
        capacitySaturationIndex(series, LIMITS)


@pytest.mark.parametrize("item", [None, 3, "row", 1.5])
def test_rejects_non_record_items(item):
    with pytest.raises(TypeError):
        capacitySaturationIndex([item], LIMITS)


@pytest.mark.parametrize("field", ["interval", "load", "capacity"])
def test_rejects_missing_fields(field):
    record = row(0, 1, 2)
    del record[field]
    with pytest.raises(ValueError, match=field):
        capacitySaturationIndex([record], LIMITS)


@pytest.mark.parametrize("identifier", [True, 1.5, None, (1,)])
def test_rejects_bad_interval_identifiers(identifier):
    with pytest.raises(TypeError, match="interval"):
        capacitySaturationIndex([row(identifier, 1, 2)], LIMITS)


def test_rejects_duplicate_intervals():
    with pytest.raises(ValueError, match="duplicate"):
        capacitySaturationIndex([row("x", 1, 2), row("x", 1, 2)], LIMITS)


@pytest.mark.parametrize("load, capacity", [(-1, 2), (1, -2)])
def test_rejects_negative_values(load, capacity):
    with pytest.raises(ValueError, match="non-negative"):
        capacitySaturationIndex([row(0, load, capacity)], LIMITS)


@pytest.mark.parametrize("value", [True, "1", None])
def test_rejects_non_numeric_values(value):
    with pytest.raises(TypeError, match="number"):
        capacitySaturationIndex([row(0, value, 2)], LIMITS)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), Decimal("NaN"), Decimal("-Infinity")])
def test_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="finite"):
        capacitySaturationIndex([row(0, 1, value)], LIMITS)


def test_rejects_non_mapping_limits():
    with pytest.raises(TypeError, match="limits"):
        capacitySaturationIndex([], [0.8, 1])


@pytest.mark.parametrize(
    "limits, message",
    [
        ({"saturated": 1}, "warning"),
        ({"warning": 0.8}, "saturated"),
        ({"warning": 0, "saturated": 1}, "positive"),
        ({"warning": 0.5, "saturated": -1}, "positive"),
        ({"warning": 1.2, "saturated": 1}, "must not exceed"),
        ({"warning": float("inf"), "saturated": 1}, "finite"),
    ],
)
def test_rejects_invalid_limits(limits, message):
    with pytest.raises(ValueError, match=message):
        capacitySaturationIndex([row(0, 1, 2)], limits)
