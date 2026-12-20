import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.reserve_headroom_efficiency_scorer import (
    DIVISION_PRECISION,
    HeadroomScore,
    TaskHeadroomScore,
    scoreReserveHeadroomEfficiency,
)


def row(task_id, reserved, settled):
    return {"task_id": task_id, "reserved_amount": reserved, "settled_amount": settled}


class TaskRow:
    """Object-form record, mirroring how TraceRecord-style inputs look."""

    def __init__(self, task_id, reserved_amount, settled_amount, extra=None):
        self.task_id = task_id
        self.reserved_amount = reserved_amount
        self.settled_amount = settled_amount
        if extra:
            self.__dict__.update(extra)


def test_happy_path_scores_each_task_and_keeps_input_order():
    result = scoreReserveHeadroomEfficiency(
        [
            row("t1", 100, 60),
            row("t2", 100, 80),
            row("t3", 50, 50),
        ]
    )
    assert isinstance(result, HeadroomScore)
    assert [s.task_id for s in result.scores] == ["t1", "t2", "t3"]
    t1, t2, t3 = result.scores
    assert all(isinstance(s, TaskHeadroomScore) for s in result.scores)
    assert t1.reserved == Decimal(100) and t1.settled == Decimal(60)
    assert t1.headroom == Decimal(40)
    assert t1.efficiency_ratio == Decimal("0.6")
    assert t1.waste_pct == Decimal("40")
    assert t1.waste_amount == Decimal(40)
    assert t2.efficiency_ratio == Decimal("0.8")
    assert t2.waste_pct == Decimal("20")
    assert t3.efficiency_ratio == Decimal(1)
    assert t3.waste_pct == Decimal(0)
    assert t3.headroom == Decimal(0)
    assert result.task_count == 3
    assert result.zero_reserve_count == 0


def test_ranked_order_is_descending_efficiency_then_reserved_then_task_id():
    result = scoreReserveHeadroomEfficiency(
        [
            {"task_id": "low", "reserved_amount": 100, "settled_amount": 10},
            {"task_id": "b", "reserved_amount": 10, "settled_amount": 9},
            {"task_id": "a", "reserved_amount": 10, "settled_amount": 9},
            {"task_id": "big", "reserved_amount": 100, "settled_amount": 90},
            {"task_id": "zero", "reserved_amount": 0, "settled_amount": 0},
        ]
    )
    assert [s.task_id for s in result.ranked] == ["big", "a", "b", "low", "zero"]
    # The ranked list holds the very same score objects as ``scores``.
    assert set(result.ranked) == set(result.scores)
    assert result.ranked[0] == result.by_task()["big"]


def test_totals_aggregate_exact_amounts_and_ratio():
    result = scoreReserveHeadroomEfficiency(
        [
            row("t1", 100, 25),
            row("t2", Decimal("50"), Decimal("50")),
            row("t3", 50, 25),
        ]
    )
    assert result.total_reserved == Decimal(200)
    assert result.total_settled == Decimal(100)
    assert result.total_waste_amount == Decimal(100)
    assert result.total_headroom == Decimal(100)
    assert result.total_waste_pct == Decimal(50)
    # Mean efficiency is the unweighted mean of non-zero-reserve ratios only:
    # (0.25 + 1.00 + 0.50) / 3.
    assert result.mean_efficiency_ratio == (Decimal(1) / Decimal(4) + 1 + Decimal(1) / Decimal(2)) / 3


def test_zero_reserve_task_has_no_ratio_and_sorts_last():
    result = scoreReserveHeadroomEfficiency(
        [
            row("free", 0, 0),
            row("paid", 20, 10),
        ]
    )
    free = result.by_task()["free"]
    assert free.reserved == Decimal(0)
    assert free.headroom == Decimal(0)
    assert free.efficiency_ratio is None
    assert free.waste_pct is None
    assert free.waste_amount == Decimal(0)
    assert [s.task_id for s in result.ranked] == ["paid", "free"]
    assert result.zero_reserve_count == 1
    assert result.total_waste_pct == Decimal(50)
    assert result.mean_efficiency_ratio == Decimal("0.5")


def test_zero_reserve_nonzero_settlement_is_rejected():
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("bad", 0, 1)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("bad", 0, -1)])


def test_over_settlement_is_allowed_and_reduces_waste():
    result = scoreReserveHeadroomEfficiency(
        [
            row("over", 50, 60),
            row("under", 100, 30),
        ]
    )
    over = result.by_task()["over"]
    assert over.headroom == Decimal(-10)
    assert over.waste_amount == Decimal(-10)
    assert over.over_settled is True
    assert over.efficiency_ratio == Decimal("1.2")
    assert over.waste_pct == Decimal("-20")
    assert result.by_task()["under"].over_settled is False
    # -10 (over) + 70 (under) = 60 total unused reservation.
    assert result.total_waste_amount == Decimal(60)
    assert result.total_waste_pct == Decimal(40)
    assert result.ranked[0].task_id == "over"


def test_all_zero_reserve_yields_none_aggregate_ratios():
    result = scoreReserveHeadroomEfficiency([row("a", 0, 0), row("b", 0, 0)])
    assert result.total_reserved == Decimal(0)
    assert result.total_waste_amount == Decimal(0)
    assert result.total_waste_pct is None
    assert result.mean_efficiency_ratio is None
    assert [s.task_id for s in result.ranked] == ["a", "b"]


def test_empty_rows_yields_empty_result():
    result = scoreReserveHeadroomEfficiency([])
    assert result.scores == ()
    assert result.ranked == ()
    assert result.task_count == 0
    assert result.total_reserved == Decimal(0)
    assert result.total_settled == Decimal(0)
    assert result.total_waste_amount == Decimal(0)
    assert result.total_headroom == Decimal(0)
    assert result.total_waste_pct is None
    assert result.mean_efficiency_ratio is None
    assert result.zero_reserve_count == 0
    assert result.by_task() == {}


def test_accepts_object_rows_generators_and_ignores_extra_fields():
    rows = (
        TaskRow(
            "t1",
            100,
            40,
            extra={"secret": "token", "reserved": 999},
        ),
        {"task_id": "t2", "reserved_amount": 10, "settled_amount": 5, "note": "x"},
    )
    result = scoreReserveHeadroomEfficiency(iter(rows))
    assert result.by_task()["t1"].reserved == Decimal(100)
    assert result.by_task()["t1"].settled == Decimal(40)
    assert result.by_task()["t2"].efficiency_ratio == Decimal("0.5")
    # Extra fields never reach the result objects.
    assert not hasattr(result.by_task()["t1"], "secret")
    assert not hasattr(result.by_task()["t2"], "note")


def test_floats_are_converted_through_shortest_repr():
    result = scoreReserveHeadroomEfficiency([row("t", 0.3, 0.1)])
    score = result.scores[0]
    assert score.reserved == Decimal("0.3")
    assert score.settled == Decimal("0.1")
    assert score.headroom == Decimal("0.2")
    assert result.total_reserved == Decimal("0.3")


def test_boolean_amounts_are_rejected():
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([row("t", True, 0)])
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([row("t", 1, False)])


def test_amounts_may_mix_numeric_types():
    result = scoreReserveHeadroomEfficiency([row("t", 100, Decimal("20"))])
    assert result.scores[0].efficiency_ratio == Decimal("0.2")
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([row("t", "100", 0)])


def test_task_id_validation():
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([{"reserved_amount": 1, "settled_amount": 0}])
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([{"task_id": 7, "reserved_amount": 1, "settled_amount": 0}])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("   ", 1, 0)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("a", 1, 0), row("a", 2, 0)])


def test_missing_and_invalid_amounts():
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([{"task_id": "t", "reserved_amount": 10}])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([{"task_id": "t", "settled_amount": 10}])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("t", -1, 0)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("t", 10, -0.5)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("t", float("nan"), 0)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("t", float("inf"), 0)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("t", Decimal("Infinity"), 0)])
    with pytest.raises(ValueError):
        scoreReserveHeadroomEfficiency([row("t", Decimal("NaN"), 0)])
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([row("t", None, 0)])
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([row("t", complex(1, 0), 0)])


def test_rows_container_validation():
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency(None)
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency("not rows")
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency(b"not rows")
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency({"task_id": "t", "reserved_amount": 1, "settled_amount": 0})
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency(42)
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([None])
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency([1])
    with pytest.raises(TypeError):
        scoreReserveHeadroomEfficiency(["row"])


def test_result_is_independent_of_caller_decimal_context():
    rows = [row("a", 100, 1), row("b", 3, 1), row("c", 100, 99)]
    expected = scoreReserveHeadroomEfficiency(rows)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_FLOOR
        got = scoreReserveHeadroomEfficiency(rows)
    assert got == expected
    assert got.by_task()["b"].efficiency_ratio == expected.by_task()["b"].efficiency_ratio
    with decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        assert got.by_task()["b"].efficiency_ratio == Decimal(1) / Decimal(3)


def test_repeating_ratio_is_bounded_to_division_precision():
    result = scoreReserveHeadroomEfficiency([row("t", 3, 1)])
    ratio = result.scores[0].efficiency_ratio
    with decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        ctx.rounding = decimal.ROUND_HALF_UP
        assert ratio == Decimal(1) / Decimal(3)
    assert len(ratio.as_tuple().digits) == DIVISION_PRECISION
    # 100 - ratio * 100 -> 66.666... rounded to 28 significant digits.
    assert result.scores[0].waste_pct == Decimal(
        "66.66666666666666666666666667"
    )


def test_result_dataclasses_are_frozen():
    result = scoreReserveHeadroomEfficiency([row("t", 10, 5)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.task_count = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.scores[0].headroom = Decimal(0)


def test_signed_zeros_compare_equal_to_zero():
    result = scoreReserveHeadroomEfficiency([row("t", Decimal("-0"), Decimal("0"))])
    assert result.scores[0].reserved == Decimal(0)
    assert result.scores[0].settled == Decimal(0)
    assert result.scores[0].efficiency_ratio is None
