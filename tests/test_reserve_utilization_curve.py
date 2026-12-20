import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.reserve_utilization_curve import (
    DIVISION_PRECISION,
    ReserveUtilizationCurve,
    UtilizationPoint,
    reserveUtilizationCurve,
)


def point(window_id, reserved, settled):
    return {"window_id": window_id, "reserved": reserved, "settled": settled}


class WindowRow:
    """Object-form record, mirroring how TraceRecord-style inputs look."""

    def __init__(self, window_id, reserved, settled, extra=None):
        self.window_id = window_id
        self.reserved = reserved
        self.settled = settled
        if extra:
            self.__dict__.update(extra)


def test_happy_path_reports_utilization_per_window_in_input_order():
    result = reserveUtilizationCurve(
        [
            point("w1", 100, 60),
            point("w2", 100, 80),
            point("w3", 50, 50),
        ]
    )
    assert isinstance(result, ReserveUtilizationCurve)
    assert [p.window_id for p in result.points] == ["w1", "w2", "w3"]
    w1, w2, w3 = result.points
    assert all(isinstance(p, UtilizationPoint) for p in result.points)
    assert w1.reserved == Decimal(100) and w1.settled == Decimal(60)
    assert w1.utilization == Decimal("0.6")
    assert w1.utilization_pct == Decimal("60")
    assert w2.utilization == Decimal("0.8")
    assert w2.utilization_pct == Decimal("80")
    assert w3.utilization == Decimal(1)
    assert w3.utilization_pct == Decimal(0) + Decimal(100)
    assert result.point_count == 3
    assert result.zero_reserve_count == 0
    assert result.peak == w3


def test_peak_is_highest_utilization_then_reserved_then_window_id():
    result = reserveUtilizationCurve(
        [
            point("low", 100, 10),
            point("b", 10, 9),
            point("a", 10, 9),
            point("big", 100, 90),
            point("zero", 0, 0),
        ]
    )
    # big and a share utilization 0.9; big has the larger reserve.
    # a and b tie fully; "a" wins on window_id.
    assert result.peak.window_id == "big"

    result = reserveUtilizationCurve(
        [
            point("b", 10, 9),
            point("a", 10, 9),
            point("low", 100, 10),
        ]
    )
    assert result.peak.window_id == "a"
    assert result.peak == result.by_window()["a"]


def test_zero_reserve_window_has_no_utilization_and_is_never_peak():
    result = reserveUtilizationCurve(
        [
            point("free", 0, 0),
            point("paid", 20, 10),
        ]
    )
    free = result.by_window()["free"]
    assert free.reserved == Decimal(0)
    assert free.settled == Decimal(0)
    assert free.utilization is None
    assert free.utilization_pct is None
    assert free.is_over_utilized is False
    assert result.peak.window_id == "paid"
    assert result.zero_reserve_count == 1


def test_all_zero_reserve_curve_has_no_peak_or_overall_ratio():
    result = reserveUtilizationCurve([point("a", 0, 0), point("b", 0, 0)])
    assert result.total_reserved == Decimal(0)
    assert result.total_settled == Decimal(0)
    assert result.overall_utilization is None
    assert result.overall_utilization_pct is None
    assert result.peak is None
    assert result.zero_reserve_count == 2
    assert [p.window_id for p in result.points] == ["a", "b"]


def test_empty_points_yields_empty_curve():
    result = reserveUtilizationCurve([])
    assert result.points == ()
    assert result.point_count == 0
    assert result.peak is None
    assert result.total_reserved == Decimal(0)
    assert result.total_settled == Decimal(0)
    assert result.overall_utilization is None
    assert result.overall_utilization_pct is None
    assert result.zero_reserve_count == 0
    assert result.by_window() == {}


def test_totals_and_overall_utilization_are_exact():
    result = reserveUtilizationCurve(
        [
            point("w1", 100, 25),
            point("w2", Decimal("50"), Decimal("50")),
            point("w3", 50, 25),
        ]
    )
    assert result.total_reserved == Decimal(200)
    assert result.total_settled == Decimal(100)
    assert result.overall_utilization == Decimal("0.5")
    assert result.overall_utilization_pct == Decimal(50)


def test_over_settlement_is_allowed_and_reported_above_one():
    result = reserveUtilizationCurve(
        [
            point("over", 50, 60),
            point("under", 100, 30),
        ]
    )
    over = result.by_window()["over"]
    assert over.is_over_utilized is True
    assert over.utilization == Decimal("1.2")
    assert over.utilization_pct == Decimal("120")
    assert result.by_window()["under"].is_over_utilized is False
    assert result.peak.window_id == "over"
    # Aggregate: 90 settled against 150 reserved.
    assert result.overall_utilization == Decimal("0.6")
    assert result.overall_utilization_pct == Decimal(60)


def test_zero_reserve_nonzero_settlement_is_rejected():
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("bad", 0, 1)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("bad", 0, Decimal("0.0001"))])


def test_accepts_object_rows_generators_and_ignores_extra_fields():
    rows = (
        WindowRow("w1", 100, 40, extra={"secret": "token", "utilization": 99}),
        {"window_id": "w2", "reserved": 10, "settled": 5, "note": "x"},
    )
    result = reserveUtilizationCurve(iter(rows))
    assert result.by_window()["w1"].reserved == Decimal(100)
    assert result.by_window()["w1"].settled == Decimal(40)
    assert result.by_window()["w1"].utilization == Decimal("0.4")
    assert result.by_window()["w2"].utilization == Decimal("0.5")
    assert not hasattr(result.by_window()["w1"], "secret")
    assert not hasattr(result.by_window()["w2"], "note")


def test_floats_are_converted_through_shortest_repr():
    result = reserveUtilizationCurve([point("w", 0.3, 0.1)])
    p = result.points[0]
    assert p.reserved == Decimal("0.3")
    assert p.settled == Decimal("0.1")
    assert result.total_reserved == Decimal("0.3")
    assert result.total_settled == Decimal("0.1")


def test_amounts_may_mix_numeric_types():
    result = reserveUtilizationCurve([point("w", 100, Decimal("20"))])
    assert result.points[0].utilization == Decimal("0.2")
    result = reserveUtilizationCurve([point("w", Decimal("20.0"), 5)])
    assert result.points[0].utilization == Decimal("0.25")


def test_boolean_amounts_are_rejected():
    with pytest.raises(TypeError):
        reserveUtilizationCurve([point("w", True, 0)])
    with pytest.raises(TypeError):
        reserveUtilizationCurve([point("w", 1, False)])


def test_string_amounts_are_rejected():
    with pytest.raises(TypeError):
        reserveUtilizationCurve([point("w", "100", 0)])
    with pytest.raises(TypeError):
        reserveUtilizationCurve([point("w", 100, "0")])


def test_window_id_validation():
    with pytest.raises(ValueError):
        reserveUtilizationCurve([{"reserved": 1, "settled": 0}])
    with pytest.raises(TypeError):
        reserveUtilizationCurve([{"window_id": 7, "reserved": 1, "settled": 0}])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("   ", 1, 0)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("a", 1, 0), point("a", 2, 0)])


def test_missing_and_invalid_amounts():
    with pytest.raises(ValueError):
        reserveUtilizationCurve([{"window_id": "w", "reserved": 10}])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([{"window_id": "w", "settled": 10}])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("w", -1, 0)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("w", 10, -0.5)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("w", float("nan"), 0)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("w", float("inf"), 0)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("w", Decimal("Infinity"), 0)])
    with pytest.raises(ValueError):
        reserveUtilizationCurve([point("w", Decimal("NaN"), 0)])
    with pytest.raises(TypeError):
        reserveUtilizationCurve([point("w", None, 0)])
    with pytest.raises(TypeError):
        reserveUtilizationCurve([point("w", complex(1, 0), 0)])


def test_points_container_validation():
    with pytest.raises(TypeError):
        reserveUtilizationCurve(None)
    with pytest.raises(TypeError):
        reserveUtilizationCurve("not points")
    with pytest.raises(TypeError):
        reserveUtilizationCurve(b"not points")
    with pytest.raises(TypeError):
        reserveUtilizationCurve({"window_id": "w", "reserved": 1, "settled": 0})
    with pytest.raises(TypeError):
        reserveUtilizationCurve(42)
    with pytest.raises(TypeError):
        reserveUtilizationCurve([None])
    with pytest.raises(TypeError):
        reserveUtilizationCurve([1])
    with pytest.raises(TypeError):
        reserveUtilizationCurve(["point"])


def test_result_is_independent_of_caller_decimal_context():
    pts = [point("a", 100, 1), point("b", 3, 1), point("c", 100, 99)]
    expected = reserveUtilizationCurve(pts)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_FLOOR
        got = reserveUtilizationCurve(pts)
    assert got == expected
    assert got.by_window()["b"].utilization == expected.by_window()["b"].utilization


def test_repeating_utilization_is_bounded_to_division_precision():
    result = reserveUtilizationCurve([point("w", 3, 1)])
    ratio = result.points[0].utilization
    with decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        ctx.rounding = decimal.ROUND_HALF_UP
        assert ratio == Decimal(1) / Decimal(3)
    assert len(ratio.as_tuple().digits) == DIVISION_PRECISION
    assert result.points[0].utilization_pct == Decimal(
        "33.33333333333333333333333333"
    )


def test_result_dataclasses_are_frozen():
    result = reserveUtilizationCurve([point("w", 10, 5)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.point_count = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.points[0].utilization = Decimal(0)


def test_signed_zeros_compare_equal_to_zero():
    result = reserveUtilizationCurve([point("w", Decimal("-0"), Decimal("0"))])
    assert result.points[0].reserved == Decimal(0)
    assert result.points[0].settled == Decimal(0)
    assert result.points[0].utilization is None
    assert result.peak is None


def test_input_is_not_mutated_and_repeated_calls_agree():
    pts = [point("w1", 100, 60), point("w2", 100, 80), point("w3", 50, 50)]
    snapshot = [dict(p) for p in pts]
    first = reserveUtilizationCurve(pts)
    second = reserveUtilizationCurve(pts)
    assert first == second
    assert pts == snapshot


def test_zero_settled_against_positive_reserve_is_zero_utilization():
    result = reserveUtilizationCurve([point("idle", 100, 0), point("w", 3, 1)])
    idle = result.by_window()["idle"]
    assert idle.utilization == Decimal(0)
    assert idle.utilization_pct == Decimal(0)
    assert result.peak.window_id == "w"
    assert result.overall_utilization == Decimal(1) / Decimal(103)
