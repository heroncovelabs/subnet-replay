"""Deterministic tests for the Graded benchmark cost-per-point comparator.

Fixtures use published settled costs only, taken from the public repo; private
repo quotes and unpublished reserve or margin inputs are never part of a
comparison.
"""

import decimal
import json
from dataclasses import FrozenInstanceError, dataclass
from decimal import Decimal

import pytest

from subnet_replay.benchmark_cost_per_point import (
    DIVISION_PRECISION,
    SIGN_OFF,
    BenchmarkPoint,
    CostPerPointReport,
    compare_cost_per_point,
    render_cost_per_point_table,
)


def item(item_id="i1", settled_cost=1, passed=1):
    return {"item_id": item_id, "settled_cost": settled_cost, "passed": passed}


@dataclass
class ItemRow:
    """Attribute-style item, mirroring how trace records are shaped."""

    item_id: str
    settled_cost: object
    passed: object


ITEMS = [
    item("a", 2, 1),
    item("b", 4, 0),
    item("c", 6, 1),
    item("d", 1, 1),
]


# -- constants and module surface -------------------------------------------


def test_constants_are_stable():
    assert DIVISION_PRECISION == 28
    assert SIGN_OFF == "The Ormas team"


# -- BenchmarkPoint ----------------------------------------------------------


def test_benchmark_point_validates_and_exposes_cost_per_point():
    point = BenchmarkPoint(" a ", Decimal("2.50"), 1)
    assert point.item_id == "a"
    assert point.settled_cost == Decimal("2.50")
    assert point.passed == 1
    assert point.passed_item is True
    assert point.cost_per_point == Decimal("2.50")
    assert point == BenchmarkPoint("a", Decimal("2.5"), 1)


def test_failed_point_has_no_cost_per_point_but_keeps_cost():
    point = BenchmarkPoint("miss", Decimal("3"), 0)
    assert point.passed_item is False
    assert point.cost_per_point is None
    assert point.settled_cost == Decimal("3")


def test_benchmark_point_is_frozen():
    point = BenchmarkPoint("a", 1, 1)
    with pytest.raises(FrozenInstanceError):
        point.passed = 0


def test_benchmark_point_accepts_int_float_and_decimal_costs():
    assert BenchmarkPoint("i", 2, 1).settled_cost == Decimal(2)
    assert BenchmarkPoint("i", 0.5, 1).settled_cost == Decimal("0.5")
    assert BenchmarkPoint("i", Decimal("0.125"), 1).settled_cost == Decimal("0.125")
    assert BenchmarkPoint("i", 0, 0).settled_cost == Decimal(0)


def test_benchmark_point_normalizes_signed_zero():
    assert BenchmarkPoint("i", -0.0, 1).settled_cost == Decimal(0)
    assert BenchmarkPoint("i", Decimal("-0"), 0).settled_cost == Decimal(0)


@pytest.mark.parametrize("bad_id, error", [(7, TypeError), (None, TypeError), ("", ValueError), ("  ", ValueError)])
def test_benchmark_point_rejects_bad_item_id(bad_id, error):
    with pytest.raises(error, match="item_id"):
        BenchmarkPoint(bad_id, 1, 1)


@pytest.mark.parametrize("bad_cost, error", [("1", TypeError), (True, TypeError), (-1, ValueError), (float("nan"), ValueError), (float("inf"), ValueError), (Decimal("NaN"), ValueError), (Decimal("Infinity"), ValueError)])
def test_benchmark_point_rejects_bad_cost(bad_cost, error):
    with pytest.raises(error, match="settled_cost"):
        BenchmarkPoint("i", bad_cost, 1)


@pytest.mark.parametrize("bad_passed, error", [(True, TypeError), (1.0, TypeError), ("1", TypeError), (-1, ValueError), (2, ValueError), (None, TypeError)])
def test_benchmark_point_rejects_bad_pass_count(bad_passed, error):
    with pytest.raises(error, match="passed"):
        BenchmarkPoint("i", 1, bad_passed)


def test_benchmark_point_to_dict_uses_decimal_text():
    assert BenchmarkPoint("a", Decimal("0.10"), 1).to_dict() == {
        "item_id": "a",
        "settled_cost": "0.10",
        "passed": 1,
        "passed_item": True,
        "cost_per_point": "0.10",
    }
    assert BenchmarkPoint("b", 2, 0).to_dict()["cost_per_point"] is None


# -- compare_cost_per_point: happy path and totals ----------------------------


def test_compare_happy_path_totals_and_rates():
    report = compare_cost_per_point(ITEMS)
    assert isinstance(report, CostPerPointReport)
    assert [p.item_id for p in report.items] == ["a", "b", "c", "d"]
    assert report.passed_count == 3
    assert report.failed_count == 1
    assert report.points == 3
    # Every settled cost counts in the total, failed items included.
    assert report.total_settled_cost == Decimal("13")
    assert report.total_pass_cost == Decimal("9")
    assert report.mean_cost_per_point == Decimal("3")
    assert report.aggregate_cost_per_point == report.mean_cost_per_point


def test_compare_best_and_worst_items_are_by_item_cost_per_point():
    report = compare_cost_per_point(ITEMS)
    assert report.best_item_id == "d"
    assert report.worst_item_id == "c"
    assert report.cheapest_item.item_id == "d"


def test_compare_ranked_orders_passed_items_by_cost_then_item_id():
    report = compare_cost_per_point(ITEMS)
    assert [p.item_id for p in report.ranked] == ["d", "a", "c"]
    assert all(p.passed_item for p in report.ranked)
    assert [p.cost_per_point for p in report.ranked] == [Decimal(1), Decimal(2), Decimal(6)]


def test_compare_by_id_mapping_keeps_input_order():
    report = compare_cost_per_point(ITEMS)
    assert list(report.by_id()) == ["a", "b", "c", "d"]
    assert report.by_id()["c"].settled_cost == Decimal(6)


def test_report_behaves_like_a_sequence_of_items():
    report = compare_cost_per_point(ITEMS)
    assert len(report) == 4
    assert report[0].item_id == "a"
    assert list(report) == list(report.items)


def test_compare_rows_are_frozen():
    report = compare_cost_per_point(ITEMS)
    with pytest.raises(FrozenInstanceError):
        report.points = 99
    assert isinstance(report.items[0], BenchmarkPoint)


def test_compare_accepts_benchmark_point_instances():
    points = [BenchmarkPoint("a", 1, 1), BenchmarkPoint("b", 3, 0)]
    report = compare_cost_per_point(points)
    assert report.points == 1
    assert report.total_settled_cost == Decimal(4)
    assert report.mean_cost_per_point == Decimal(1)


def test_compare_accepts_attribute_objects():
    rows = [ItemRow("a", 2, 1), ItemRow("b", 4, 0)]
    report = compare_cost_per_point(rows)
    assert report.points == 1
    assert report.total_settled_cost == Decimal(6)
    assert report.mean_cost_per_point == Decimal(2)
    assert report.failed_count == 1


def test_compare_accepts_generators_and_tuples():
    report = compare_cost_per_point(iter(ITEMS))
    assert report.points == 3
    assert compare_cost_per_point(tuple(ITEMS)).to_dict() == report.to_dict()


def test_compare_does_not_mutate_input_records():
    records = [dict(row) for row in ITEMS]
    compare_cost_per_point(records)
    assert records == ITEMS


def test_private_repo_fields_never_reach_the_result():
    private_note = "private repo quote"
    rows = [
        dict(item("a", 1, 1), private_repo_margin=42, reserve_formula=private_note),
        dict(item("b", 2, 0), private_repo_notes=[private_note]),
    ]
    report = compare_cost_per_point(rows)
    text = repr(report) + report.to_json() + render_cost_per_point_table(report)
    assert private_note not in text
    assert "private_repo_margin" not in text
    assert "reserve_formula" not in text
    assert "42" not in text


# -- compare_cost_per_point: placeholder ids, ordering, determinism -----------


def test_missing_item_id_falls_back_to_position():
    report = compare_cost_per_point(
        [{"settled_cost": 1, "passed": 1}, {"settled_cost": 2, "passed": 0}]
    )
    assert [p.item_id for p in report.items] == ["0", "1"]
    assert report.best_item_id == "0"


def test_none_item_id_falls_back_to_position():
    report = compare_cost_per_point([{"item_id": None, "settled_cost": 1, "passed": 1}])
    assert report.items[0].item_id == "0"


def test_whitespace_item_ids_are_stripped_before_dedup():
    with pytest.raises(ValueError, match="duplicate item_id"):
        compare_cost_per_point([item(" a ", 1, 1), item("a", 2, 1)])


def test_ties_for_best_and_worst_resolve_to_first_in_input_order():
    report = compare_cost_per_point(
        [item("z", 1, 1), item("y", 1, 1), item("x", 5, 1), item("w", 5, 1)]
    )
    assert report.best_item_id == "z"
    assert report.worst_item_id == "x"
    # Ranked ties break by ascending item_id, independent of input order.
    assert [p.item_id for p in report.ranked] == ["y", "z", "w", "x"]


def test_compare_is_order_independent_for_aggregates_and_ranked():
    forward = compare_cost_per_point(ITEMS)
    backward = compare_cost_per_point(list(reversed(ITEMS)))
    assert forward.points == backward.points
    assert forward.total_settled_cost == backward.total_settled_cost
    assert forward.mean_cost_per_point == backward.mean_cost_per_point
    assert forward.ranked == backward.ranked


def test_compare_is_deterministic_across_calls():
    first = compare_cost_per_point(ITEMS)
    second = compare_cost_per_point(ITEMS)
    assert first == second
    assert first.to_json() == second.to_json()


def test_compare_survives_hostile_global_decimal_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = decimal.ROUND_FLOOR
        report = compare_cost_per_point(
            [item("a", 1, 1), item("b", 2, 1), item("c", 1, 1)]
        )
    assert report.total_settled_cost == Decimal(4)
    assert report.mean_cost_per_point == Decimal("1.333333333333333333333333333")


def test_exact_sums_use_float_repr_not_binary_approximation():
    report = compare_cost_per_point([item("a", 0.1, 1), item("b", 0.2, 0)])
    # 0.1 is read as exactly Decimal("0.1"), so the sum is exactly 0.3.
    assert report.total_settled_cost == Decimal("0.3")
    assert report.total_pass_cost == Decimal("0.1")
    assert compare_cost_per_point([item("a", 0.1 + 0.2, 1)]).total_settled_cost == Decimal(
        "0.30000000000000004"
    )


# -- empty and degenerate inputs ----------------------------------------------


def test_empty_items_yield_empty_report():
    report = compare_cost_per_point([])
    assert report.items == ()
    assert report.ranked == ()
    assert report.points == 0
    assert report.passed_count == 0
    assert report.failed_count == 0
    assert report.total_settled_cost == Decimal(0)
    assert report.total_pass_cost == Decimal(0)
    assert report.mean_cost_per_point is None
    assert report.aggregate_cost_per_point is None
    assert report.best_item_id is None
    assert report.worst_item_id is None
    assert report.cheapest_item is None
    assert report.by_id() == {}


def test_all_failed_items_report_no_cost_per_point_and_keep_totals():
    report = compare_cost_per_point([item("a", 2, 0), item("b", 3, 0)])
    assert report.points == 0
    assert report.passed_count == 0
    assert report.failed_count == 2
    assert report.total_settled_cost == Decimal(5)
    assert report.total_pass_cost == Decimal(0)
    assert report.mean_cost_per_point is None
    assert report.best_item_id is None
    assert report.worst_item_id is None
    assert report.ranked == ()
    assert report.cheapest_item is None


def test_passed_item_with_zero_settled_cost_counts_as_a_point():
    report = compare_cost_per_point([item("free", 0, 1)])
    assert report.points == 1
    assert report.mean_cost_per_point == Decimal(0)
    assert report.best_item_id == "free"
    assert report.worst_item_id == "free"


def test_mixed_zero_cost_items_and_ties():
    report = compare_cost_per_point([item("b", 0, 1), item("a", 0, 1), item("c", 1, 1)])
    assert [p.item_id for p in report.ranked] == ["a", "b", "c"]
    # ``b`` was listed first and holds the lowest cost per point.
    assert report.best_item_id == "b"
    assert report.worst_item_id == "c"
    assert report.mean_cost_per_point == Decimal("0.3333333333333333333333333333")


# -- input validation ---------------------------------------------------------


@pytest.mark.parametrize("bad", [None, "items", b"items", {"a": 1}, 7, True])
def test_items_must_be_an_iterable(bad):
    with pytest.raises(TypeError, match="items must be an iterable"):
        compare_cost_per_point(bad)


@pytest.mark.parametrize("bad", [None, "row", 5, 2.5, True, Decimal(1), ["a", 1, 1]])
def test_non_record_items_are_rejected(bad):
    with pytest.raises(TypeError, match="item 0 must be a mapping or object"):
        compare_cost_per_point([bad])


def test_item_missing_required_fields_are_rejected():
    with pytest.raises(ValueError, match="item 0: missing required field 'settled_cost'"):
        compare_cost_per_point([{"item_id": "a", "passed": 1}])
    with pytest.raises(ValueError, match="item 0: missing required field 'passed'"):
        compare_cost_per_point([{"item_id": "a", "settled_cost": 1}])


def test_invalid_field_errors_are_prefixed_with_the_item_position():
    with pytest.raises(TypeError, match="item 1.*settled_cost must be a number"):
        compare_cost_per_point([item("ok", 1, 1), {"settled_cost": "1", "passed": 1}])
    with pytest.raises(ValueError, match="item 1.*passed must be 0 or 1"):
        compare_cost_per_point([item("ok", 1, 1), {"settled_cost": 1, "passed": 2}])
    with pytest.raises(ValueError, match="item 1.*item_id must be a non-empty string"):
        compare_cost_per_point([item("ok", 1, 1), item("   ", 1, 1)])


@pytest.mark.parametrize(
    "bad_cost",
    ["1", True, None, -0.01, -1, float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity")],
)
def test_malformed_settled_costs_are_rejected(bad_cost):
    with pytest.raises((TypeError, ValueError), match="settled_cost"):
        compare_cost_per_point([{"item_id": "a", "settled_cost": bad_cost, "passed": 1}])


@pytest.mark.parametrize("bad_passed", [True, False, 1.0, "1", None, -1, 2, Decimal(1)])
def test_malformed_pass_counts_are_rejected(bad_passed):
    with pytest.raises((TypeError, ValueError), match="passed"):
        compare_cost_per_point([{"item_id": "a", "settled_cost": 1, "passed": bad_passed}])


def test_duplicate_item_ids_are_rejected():
    with pytest.raises(ValueError, match="item 1: duplicate item_id 'a'"):
        compare_cost_per_point([item("a", 1, 1), item("a", 2, 1)])


def test_duplicate_check_runs_after_field_validation_of_earlier_items():
    with pytest.raises(TypeError, match="item 1: settled_cost"):
        compare_cost_per_point([item("a", 1, 1), item("a", "x", 1)])


# -- cost_per_point_reduction ------------------------------------------------


def test_cost_per_point_reduction_positive_when_cheaper():
    cheaper = compare_cost_per_point([item("a", 2, 1)])
    pricier = compare_cost_per_point([item("a", 4, 1)])
    assert cheaper.cost_per_point_reduction(pricier) == Decimal("0.5")
    assert pricier.cost_per_point_reduction(cheaper) == Decimal("-1")


def test_cost_per_point_reduction_zero_for_equal_costs():
    left = compare_cost_per_point([item("a", 3, 1)])
    right = compare_cost_per_point([item("a", 3, 1)])
    assert left.cost_per_point_reduction(right) == Decimal(0)


def test_cost_per_point_reduction_accepts_mapping_and_rounds():
    left = compare_cost_per_point([item("a", 1, 1)])
    right = compare_cost_per_point([item("b", 3, 1)])
    expected = Decimal("0.6666666666666666666666666667")
    assert left.cost_per_point_reduction(right) == expected
    assert left.cost_per_point_reduction({"mean_cost_per_point": "3"}) == expected
    assert left.cost_per_point_reduction({"mean_cost_per_point": 3}) == expected


def test_cost_per_point_reduction_is_none_without_a_cost_per_point():
    no_points = compare_cost_per_point([item("a", 1, 0)])
    priced = compare_cost_per_point([item("a", 1, 1)])
    assert no_points.cost_per_point_reduction(priced) is None
    assert priced.cost_per_point_reduction(no_points) is None
    assert priced.cost_per_point_reduction({"mean_cost_per_point": None}) is None


def test_cost_per_point_reduction_rejects_zero_other_cost():
    left = compare_cost_per_point([item("a", 1, 1)])
    with pytest.raises(ValueError, match="strictly positive"):
        left.cost_per_point_reduction(compare_cost_per_point([item("b", 0, 1)]))


def test_cost_per_point_reduction_rejects_malformed_other():
    left = compare_cost_per_point([item("a", 1, 1)])
    with pytest.raises(TypeError, match="CostPerPointReport or mapping"):
        left.cost_per_point_reduction(5)
    with pytest.raises(ValueError, match="missing 'mean_cost_per_point'"):
        left.cost_per_point_reduction({})
    with pytest.raises(ValueError, match="non-negative"):
        left.cost_per_point_reduction({"mean_cost_per_point": -1})


# -- serialization ------------------------------------------------------------


def test_to_dict_is_json_friendly():
    payload = compare_cost_per_point(ITEMS).to_dict()
    assert payload["item_count"] == 4
    assert payload["passed_count"] == 3
    assert payload["failed_count"] == 1
    assert payload["points"] == 3
    assert payload["total_settled_cost"] == "13"
    assert payload["total_pass_cost"] == "9"
    assert payload["mean_cost_per_point"] == "3"
    assert payload["best_item_id"] == "d"
    assert payload["worst_item_id"] == "c"
    assert payload["items"][1]["cost_per_point"] is None
    assert json.loads(json.dumps(payload)) == payload


def test_to_json_is_canonical_and_sorted():
    text = compare_cost_per_point(ITEMS).to_json()
    assert text.endswith("\n")
    assert json.loads(text) == compare_cost_per_point(ITEMS).to_dict()
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"


def test_empty_report_serializes_cleanly():
    payload = compare_cost_per_point([]).to_dict()
    assert payload["items"] == []
    assert payload["mean_cost_per_point"] is None
    assert json.loads(compare_cost_per_point([]).to_json()) == payload


# -- rendering ----------------------------------------------------------------


def test_render_table_is_deterministic_and_signed_off():
    report = compare_cost_per_point(ITEMS)
    text = render_cost_per_point_table(report)
    assert text == render_cost_per_point_table(ITEMS)
    assert text.startswith("## Cost per benchmark point\n")
    assert text.endswith(f"-- {SIGN_OFF}\n")
    assert "| item | settled cost | passed | cost per point |" in text
    assert "| a | 2 | 1 | 2 |" in text
    assert "| b | 4 | 0 | n/a |" in text
    assert "- **Passed points:** 3 of 4" in text
    assert "- **Total settled cost:** 13" in text
    assert "- **Cost per benchmark point:** 3" in text


def test_render_table_handles_empty_report_and_custom_title():
    text = render_cost_per_point_table(compare_cost_per_point([]), title="Graded run")
    assert text.startswith("## Graded run\n")
    assert "- **Cost per benchmark point:** n/a" in text
    assert text.endswith(f"-- {SIGN_OFF}\n")


def test_render_table_escapes_cell_text():
    text = render_cost_per_point_table([item("a|b\\c", 1, 1)], title="t|itle")
    assert "| a\\|b\\\\c |" in text
    assert text.startswith("## t\\|itle\n")


def test_render_table_rejects_non_string_title():
    with pytest.raises(TypeError, match="title must be a string"):
        render_cost_per_point_table(ITEMS, title=7)
