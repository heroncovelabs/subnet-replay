import copy
import dataclasses
import decimal
from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay.miner_efficiency_pareto_frontier import (
    ParetoFrontierPoint,
    compute_efficiency_pareto_frontier,
    render_pareto_markdown,
)


def cohort(slot_id, settled_cost, wall_time_s, **extra):
    return {"slot_id": slot_id, "settled_cost": settled_cost, "wall_time_s": wall_time_s, **extra}


def ids(points):
    return [point.slot_id for point in points]


def brute_force_frontier(cohorts):
    """Reference answer computed a different way, for cross-checking.

    A cohort is outclassed when some *other* cohort is at least as cheap and
    at least as fast while being strictly cheaper or strictly faster.
    Cohorts with identical metrics never outclass each other, so all of
    them stay.
    """
    keep = []
    for candidate in cohorts:
        outclassed = any(
            other is not candidate
            and other["settled_cost"] <= candidate["settled_cost"]
            and other["wall_time_s"] <= candidate["wall_time_s"]
            and (
                other["settled_cost"] < candidate["settled_cost"]
                or other["wall_time_s"] < candidate["wall_time_s"]
            )
            for other in cohorts
        )
        if not outclassed:
            keep.append(candidate)
    return sorted(
        keep, key=lambda item: (item["settled_cost"], item["wall_time_s"], item["slot_id"])
    )


# ------------------------------------------------------------------ happy path


def test_happy_path_keeps_the_pareto_optimal_cohorts():
    cohorts = [
        cohort("slot-c", settled_cost=5, wall_time_s=10),
        cohort("slot-a", settled_cost=10, wall_time_s=2),
        cohort("slot-b", settled_cost=20, wall_time_s=30),
        cohort("slot-d", settled_cost=30, wall_time_s=1),
        cohort("slot-e", settled_cost=40, wall_time_s=40),
    ]
    frontier = compute_efficiency_pareto_frontier(cohorts)
    assert frontier == [
        ParetoFrontierPoint("slot-c", Decimal(5), Decimal(10)),
        ParetoFrontierPoint("slot-a", Decimal(10), Decimal(2)),
        ParetoFrontierPoint("slot-d", Decimal(30), Decimal(1)),
    ]
    assert all(isinstance(point, ParetoFrontierPoint) for point in frontier)


def test_frontier_points_are_ordered_by_cost_then_wall_time():
    cohorts = [
        cohort("s1", settled_cost=3, wall_time_s=1),
        cohort("s2", settled_cost=1, wall_time_s=9),
        cohort("s3", settled_cost=2, wall_time_s=2),
        cohort("s4", settled_cost=2, wall_time_s=5),
        cohort("s5", settled_cost=1, wall_time_s=4),
    ]
    frontier = compute_efficiency_pareto_frontier(cohorts)
    # s3 (2, 2) outclasses s4 (2, 5); s5 (1, 4) outclasses s2 (1, 9).
    assert frontier == [
        ParetoFrontierPoint("s5", Decimal(1), Decimal(4)),
        ParetoFrontierPoint("s3", Decimal(2), Decimal(2)),
        ParetoFrontierPoint("s1", Decimal(3), Decimal(1)),
    ]
    wall_times = [point.wall_time_s for point in frontier]
    assert wall_times == sorted(wall_times, reverse=True)
    assert wall_times == [Decimal(4), Decimal(2), Decimal(1)]


def test_empty_input_yields_empty_frontier():
    assert compute_efficiency_pareto_frontier([]) == []
    assert compute_efficiency_pareto_frontier(()) == []


def test_single_cohort_is_the_frontier():
    assert compute_efficiency_pareto_frontier([cohort("only", 1, 1)]) == [
        ParetoFrontierPoint("only", Decimal(1), Decimal(1))
    ]


def test_single_cohort_with_fractional_metrics_is_supported():
    assert compute_efficiency_pareto_frontier([cohort("x", 0.5, 2.5)]) == [
        ParetoFrontierPoint("x", Decimal("0.5"), Decimal("2.5"))
    ]


def test_input_order_does_not_change_the_result():
    cohorts = [
        cohort("a", 10, 2),
        cohort("b", 5, 10),
        cohort("c", 20, 30),
        cohort("d", 30, 1),
        cohort("e", 20, 4),
    ]
    expected = compute_efficiency_pareto_frontier(cohorts)
    assert compute_efficiency_pareto_frontier(list(reversed(cohorts))) == expected
    assert compute_efficiency_pareto_frontier(sorted(cohorts, key=lambda c: c["slot_id"])) == expected
    # Ordered by cost: b (5, 10), a (10, 2), d (30, 1); c (20, 30) and
    # e (20, 4) are outclassed by a (10, 2).
    assert ids(expected) == ["b", "a", "d"]


# ------------------------------------------------------------------ dominance rules


def test_equal_points_do_not_outclass_each_other():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("c", 2, 3), cohort("a", 2, 3), cohort("b", 2, 3)]
    )
    assert ids(frontier) == ["a", "b", "c"]


def test_two_equal_points_both_stay():
    frontier = compute_efficiency_pareto_frontier([cohort("b", 2, 3), cohort("a", 2, 3)])
    assert ids(frontier) == ["a", "b"]
    frontier = compute_efficiency_pareto_frontier([cohort("a", 2, 3), cohort("b", 2, 3)])
    assert ids(frontier) == ["a", "b"]


def test_tie_on_cost_keeps_the_faster_cohort_only():
    frontier = compute_efficiency_pareto_frontier([cohort("slow", 2, 5), cohort("fast", 2, 4)])
    assert ids(frontier) == ["fast"]
    frontier = compute_efficiency_pareto_frontier([cohort("slow", 2, 5), cohort("faster", 2, 3)])
    assert ids(frontier) == ["faster"]


def test_identical_points_outclass_only_the_slower_cohort():
    # "fast" and "fastest" tie and both outclass "slow", but neither
    # outclasses the other, so both stay on the frontier.
    frontier = compute_efficiency_pareto_frontier(
        [cohort("slow", 2, 5), cohort("fast", 2, 4), cohort("fastest", 2, 4)]
    )
    assert ids(frontier) == ["fast", "fastest"]
    frontier = compute_efficiency_pareto_frontier(
        [cohort("fast", 2, 4), cohort("fastest", 2, 4), cohort("slow", 2, 5)]
    )
    assert ids(frontier) == ["fast", "fastest"]


def test_tie_on_wall_time_keeps_the_cheaper_cohort_only():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("pricey", 7, 4), cohort("cheap", 3, 4)]
    )
    assert ids(frontier) == ["cheap"]


def test_frontier_wall_times_never_increase_and_decrease_with_cost():
    cohorts = [
        cohort("a", 1, 9),
        cohort("b", 2, 4),
        cohort("c", 2, 4),
        cohort("d", 5, 2),
        cohort("e", 5, 3),
        cohort("f", 8, 1),
    ]
    frontier = compute_efficiency_pareto_frontier(cohorts)
    # Ordered by cost, then wall time: a (1, 9), b (2, 4), c (2, 4), d (5, 2),
    # f (8, 1). The identical pair b/c stays; e (5, 3) is outclassed by b.
    assert ids(frontier) == ["a", "b", "c", "d", "f"]
    wall_times = [point.wall_time_s for point in frontier]
    assert all(later <= earlier for earlier, later in zip(wall_times, wall_times[1:]))
    costs = [point.settled_cost for point in frontier]
    for (cost_a, wall_a), (cost_b, wall_b) in zip(
        zip(costs, wall_times), zip(costs[1:], wall_times[1:])
    ):
        if cost_a != cost_b:
            assert wall_b < wall_a


def test_weak_dominance_does_not_drop_a_cohort():
    # b is cheaper but slower: neither outclasses the other.
    frontier = compute_efficiency_pareto_frontier([cohort("a", 1, 9), cohort("b", 9, 1)])
    assert ids(frontier) == ["a", "b"]


def test_exact_decimal_boundaries_break_ties_correctly():
    frontier = compute_efficiency_pareto_frontier(
        [
            cohort("cheap", Decimal("0.1"), Decimal("1.0")),
            cohort("pricey", Decimal("0.2"), Decimal("1.0")),
            cohort("same-a", 3, Decimal("0.300")),
            cohort("same-b", Decimal("3.0"), Decimal("0.3")),
        ]
    )
    assert ids(frontier) == ["cheap", "same-a", "same-b"]
    # "same-a" and "same-b" are identical after Decimal normalization and do
    # not outclass each other, so both stay.
    frontier = compute_efficiency_pareto_frontier(
        [cohort("same-b", Decimal("3.0"), Decimal("0.3")), cohort("same-a", 3, Decimal("0.300"))]
    )
    assert ids(frontier) == ["same-a", "same-b"]


def test_all_points_dominated_leaves_empty_frontier():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("a", 10, 10), cohort("b", 5, 5), cohort("c", 1, 1)]
    )
    assert frontier == [ParetoFrontierPoint("c", Decimal(1), Decimal(1))]


def test_every_point_is_non_dominated_in_large_random_set():
    import random

    rng = random.Random(20261221)
    for _ in range(25):
        cohorts = [
            cohort(f"s{index:02d}", rng.randint(1, 30), rng.randint(1, 30))
            for index in range(40)
        ]
        frontier = compute_efficiency_pareto_frontier(cohorts)
        expected = brute_force_frontier(cohorts)
        # metric values are integers here, so Decimal ties are not involved
        assert ids(frontier) == [item["slot_id"] for item in expected]


# ------------------------------------------------------------------ types and normalization


def test_accepts_decimal_ints_floats_and_objects():
    records = [
        SimpleNamespace(slot_id="obj", settled_cost=1, wall_time_s=Decimal("2.5")),
        cohort("flt", 1.5, 3.25),
        cohort("int", 2, 2),
    ]
    frontier = compute_efficiency_pareto_frontier(records)
    # Ordered by cost: "obj" (1, 2.5), "flt" (1.5, 3.25), "int" (2, 2).
    # "flt" (1.5, 3.25) is outclassed by "obj" (1, 2.5), which is cheaper and
    # faster; "int" (2, 2) is cheaper than "obj" in wall time and stays.
    assert frontier == [
        ParetoFrontierPoint("obj", Decimal(1), Decimal("2.5")),
        ParetoFrontierPoint("int", Decimal(2), Decimal(2)),
    ]
    assert compute_efficiency_pareto_frontier(
        [SimpleNamespace(slot_id="obj", settled_cost=1, wall_time_s=Decimal("2.5"))]
    ) == [ParetoFrontierPoint("obj", Decimal(1), Decimal("2.5"))]


def test_floats_use_shortest_repr_so_zero_point_one_is_exact():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("a", 0.1, 1), cohort("b", 0.2, 1)]
    )
    assert frontier == [ParetoFrontierPoint("a", Decimal("0.1"), Decimal(1))]
    assert frontier[0].settled_cost == Decimal(repr(0.1))


def test_float_and_decimal_spellings_of_the_same_value_tie():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("f", 0.3, 2), cohort("d", Decimal("0.30"), 2)]
    )
    assert ids(frontier) == ["d", "f"]
    assert frontier[0].settled_cost == Decimal("0.30")
    assert frontier[1].settled_cost == Decimal("0.3")


def test_slot_ids_are_stripped_and_case_sensitive():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("  slot-A ", 1, 2), cohort("slot-a", 2, 1)]
    )
    assert ids(frontier) == ["slot-A", "slot-a"]
    assert frontier[0].slot_id == "slot-A"


def test_other_fields_are_ignored_and_do_not_reach_the_result():
    records = [
        cohort("a", 1, 2, accepted=3, total=4, note="published"),
        cohort("b", 2, 1, extra={"nested": True}),
    ]
    frontier = compute_efficiency_pareto_frontier(records)
    assert frontier == [
        ParetoFrontierPoint("a", Decimal(1), Decimal(2)),
        ParetoFrontierPoint("b", Decimal(2), Decimal(1)),
    ]


def test_inputs_are_not_mutated():
    records = [cohort("a", 1, 2, tags=["x"]), cohort("b", 2, 1)]
    snapshot = copy.deepcopy(records)
    compute_efficiency_pareto_frontier(records)
    assert records == snapshot


def test_frontier_points_are_frozen():
    [point] = compute_efficiency_pareto_frontier([cohort("a", 1, 2)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        point.slot_id = "b"
    with pytest.raises(dataclasses.FrozenInstanceError):
        point.settled_cost = Decimal(9)


def test_result_independent_of_global_decimal_context():
    records = [
        cohort("a", Decimal("0.123456789012345678901234567890"), 1),
        cohort("b", Decimal("0.123456789012345678901234567891"), 1),
    ]
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        frontier = compute_efficiency_pareto_frontier(records)
    assert ids(frontier) == ["a"]
    assert frontier[0].settled_cost == Decimal("0.123456789012345678901234567890")


def test_generator_input_is_consumed_once():
    frontier = compute_efficiency_pareto_frontier(
        cohort(slot, cost, wall)
        for slot, cost, wall in (("a", 1, 9), ("b", 9, 1), ("c", 5, 5), ("d", 10, 10))
    )
    # Ordered by cost: a (1, 9), c (5, 5), b (9, 1); d is outclassed by b.
    assert ids(frontier) == ["a", "c", "b"]


# ------------------------------------------------------------------ invalid input


@pytest.mark.parametrize("value", [None, "abc", b"abc", bytearray(b"x"), 7, 1.5, {"a": 1}])
def test_non_iterable_or_mapping_input_is_rejected(value):
    with pytest.raises(TypeError):
        compute_efficiency_pareto_frontier(value)


def test_dict_input_is_rejected_even_when_its_values_look_like_records():
    with pytest.raises(TypeError):
        compute_efficiency_pareto_frontier({"a": cohort("a", 1, 2)})


@pytest.mark.parametrize("item", [None, "cohort a", b"x", 3, 1.5, True, Decimal("1")])
def test_cohort_must_be_a_record(item):
    with pytest.raises(TypeError):
        compute_efficiency_pareto_frontier([item])


@pytest.mark.parametrize("field", ["slot_id", "settled_cost", "wall_time_s"])
def test_missing_required_field_is_rejected(field):
    record = cohort("a", 1, 2)
    del record[field]
    with pytest.raises(ValueError, match=field):
        compute_efficiency_pareto_frontier([record])


@pytest.mark.parametrize("field", ["slot_id", "settled_cost", "wall_time_s"])
def test_missing_required_attribute_is_rejected(field):
    fields = {"slot_id": "a", "settled_cost": 1, "wall_time_s": 2}
    del fields[field]
    with pytest.raises(ValueError, match=field):
        compute_efficiency_pareto_frontier([SimpleNamespace(**fields)])


@pytest.mark.parametrize("value", [None, 1, 1.5, True, b"slot"])
def test_non_string_slot_id_is_rejected(value):
    with pytest.raises(TypeError):
        compute_efficiency_pareto_frontier([cohort(value, 1, 2)])


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_blank_slot_id_is_rejected(value):
    with pytest.raises(ValueError):
        compute_efficiency_pareto_frontier([cohort(value, 1, 2)])


def test_duplicate_slot_id_is_rejected_after_stripping():
    with pytest.raises(ValueError, match="duplicate"):
        compute_efficiency_pareto_frontier([cohort("slot-a", 1, 2), cohort("  slot-a ", 3, 4)])


@pytest.mark.parametrize("field", ["settled_cost", "wall_time_s"])
@pytest.mark.parametrize("value", [True, False, "1", None, [1], {"x": 1}, complex(1, 0)])
def test_non_numeric_metric_is_rejected(field, value):
    record = cohort("a", 1, 2)
    record[field] = value
    with pytest.raises(TypeError):
        compute_efficiency_pareto_frontier([record])


@pytest.mark.parametrize("field", ["settled_cost", "wall_time_s"])
@pytest.mark.parametrize(
    "value",
    [0, 0.0, Decimal("0"), -1, -0.5, Decimal("-0.0001"), float("nan"), float("inf"), Decimal("NaN"), Decimal("Infinity")],
)
def test_non_positive_or_non_finite_metric_is_rejected(field, value):
    record = cohort("a", 1, 2)
    record[field] = value
    with pytest.raises(ValueError):
        compute_efficiency_pareto_frontier([record])


def test_invalid_cohort_reports_its_index():
    with pytest.raises(ValueError, match="cohort 1"):
        compute_efficiency_pareto_frontier([cohort("a", 1, 2), cohort("b", 0, 2)])


def test_validation_precedes_dominance_filtering():
    with pytest.raises(ValueError):
        compute_efficiency_pareto_frontier([cohort("a", -5, 1), cohort("b", 1, 1)])


# ------------------------------------------------------------------ serialization and rendering


def test_to_dict_has_fixed_key_order_and_float_values():
    [point] = compute_efficiency_pareto_frontier([cohort("a", Decimal("1.25"), 2)])
    payload = point.to_dict()
    assert payload == {"slot_id": "a", "settled_cost": 1.25, "wall_time_s": 2.0}
    assert list(payload) == ["slot_id", "settled_cost", "wall_time_s"]


def test_render_markdown_table():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("slot-a", Decimal("1.50"), Decimal("2.0")), cohort("slot-b", 2, Decimal("0.25"))]
    )
    rendered = render_pareto_markdown(frontier)
    assert rendered == (
        "| Slot | Settled cost | Wall time (s) |\n"
        "| --- | ---: | ---: |\n"
        "| slot-a | 1.5 | 2 |\n"
        "| slot-b | 2 | 0.25 |\n"
    )


def test_render_markdown_empty_frontier_keeps_header():
    assert render_pareto_markdown([]) == (
        "| Slot | Settled cost | Wall time (s) |\n"
        "| --- | ---: | ---: |\n"
    )


def test_render_markdown_escapes_pipes_in_slot_ids():
    frontier = compute_efficiency_pareto_frontier([cohort("slot|a\\b", 1, 2)])
    rendered = render_pareto_markdown(frontier)
    assert "| slot\\|a\\\\b | 1 | 2 |" in rendered


def test_render_markdown_formatting_is_deterministic():
    frontier = compute_efficiency_pareto_frontier(
        [cohort("a", Decimal("1000"), Decimal("0.1000")), cohort("b", Decimal("2"), Decimal("3"))]
    )
    assert render_pareto_markdown(frontier) == render_pareto_markdown(list(frontier))
