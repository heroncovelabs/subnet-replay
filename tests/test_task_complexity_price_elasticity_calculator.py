import dataclasses
import decimal
import inspect
import math
from decimal import Decimal

import pytest

from subnet_replay.task_complexity_price_elasticity_calculator import (
    BUCKET_FIELDS,
    DEMAND_ELASTIC,
    DEMAND_INELASTIC,
    DEMAND_UNITARY,
    ELASTICITY_PLACES,
    LOG_PRECISION,
    PriceElasticityRecord,
    calculate_price_elasticity,
    calculatePriceElasticity,
)


def obs(bucket, price, quantity, **extra):
    return {"complexity_bucket": bucket, "price": price, "quantity": quantity, **extra}


def total(bucket, price, quantity, **extra):
    return obs(bucket, price, quantity, total_price=True, **extra)


class Observation:
    """Object observation exposing the same public fields."""

    def __init__(self, bucket, price, quantity, **extra):
        self.complexity_bucket = bucket
        self.price = price
        self.quantity = quantity
        self.__dict__.update(extra)


def float_slope(pairs):
    xs = [math.log(p) for p, _ in pairs]
    ys = [math.log(q) for _, q in pairs]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum((x - mean_x) ** 2 for x in xs)


# --- happy paths ------------------------------------------------------------


def test_unit_elastic_series_reports_exact_minus_one():
    [record] = calculatePriceElasticity(
        [
            obs("medium", 1, 100),
            obs("medium", 2, 50),
            obs("medium", 4, 25),
            obs("medium", 8, 12.5),
        ]
    )
    assert record == PriceElasticityRecord(
        complexity_bucket="medium",
        observation_count=4,
        distinct_price_count=4,
        min_price=Decimal(1),
        max_price=Decimal(8),
        total_quantity=Decimal("187.5"),
        period_start=None,
        period_end=None,
        elasticity=Decimal("-1.000000000000"),
        elasticity_magnitude=Decimal("1.000000000000"),
        demand_class=DEMAND_UNITARY,
    )


def test_elastic_and_inelastic_series_are_classified():
    [elastic] = calculatePriceElasticity([obs("hard", 1, 10), obs("hard", 2, 4)])
    [inelastic] = calculatePriceElasticity([obs("easy", 1, 10), obs("easy", 2, 9)])
    assert elastic.demand_class == DEMAND_ELASTIC
    assert elastic.elasticity < -1
    assert elastic.elasticity_magnitude == -elastic.elasticity
    assert inelastic.demand_class == DEMAND_INELASTIC
    assert -1 < inelastic.elasticity < 0


def test_record_properties_mirror_the_demand_class():
    [unitary] = calculatePriceElasticity([obs("a", 1, 10), obs("a", 2, 5)])
    [unknown] = calculatePriceElasticity([obs("a", 1, 10)])
    assert unitary.identified and unitary.unitary
    assert not unitary.elastic and not unitary.inelastic
    assert unitary.bucket == unitary.complexity_bucket == "a"
    assert not unknown.identified
    assert not unknown.elastic and not unknown.unitary and not unknown.inelastic


def test_buckets_are_reported_in_first_seen_order():
    rows = calculatePriceElasticity(
        [
            obs("hard", 2, 5),
            obs("easy", 1, 10),
            obs("hard", 1, 10),
            obs("easy", 2, 5),
            obs("medium", 1, 10),
            obs("medium", 2, 5),
        ]
    )
    assert [row.complexity_bucket for row in rows] == ["hard", "easy", "medium"]
    assert all(row.elasticity == Decimal("-1") for row in rows)


def test_results_do_not_depend_on_observation_order():
    observations = [
        obs("a", 1, 10),
        obs("a", 2, 7),
        obs("a", 3, 6),
        obs("a", 5, 4),
        obs("a", 8, 3),
    ]
    forward = calculatePriceElasticity(observations)[0]
    backward = calculatePriceElasticity(list(reversed(observations)))[0]
    assert forward == backward


def test_general_series_matches_the_least_squares_log_log_fit():
    pairs = [(1, 10), (2, 7), (3, 6), (5, 4), (8, 3), (13, 2)]
    [record] = calculatePriceElasticity([obs("a", price, quantity) for price, quantity in pairs])
    assert record.elasticity == Decimal("-0.626190845829")
    assert float(record.elasticity) == pytest.approx(float_slope(pairs), abs=1e-11)


def test_non_unit_elasticity_is_exact_for_proportional_series():
    pairs = [(1, 100), (2, 25), (4, 6.25), (8, 1.5625)]
    [record] = calculatePriceElasticity([obs("a", price, quantity) for price, quantity in pairs])
    assert record.elasticity == Decimal("-2")
    assert record.demand_class == DEMAND_ELASTIC


def test_positive_slope_is_reported_when_quantity_rises_with_price():
    [record] = calculatePriceElasticity([obs("a", 1, 4), obs("a", 4, 32), obs("a", 16, 256)])
    assert record.elasticity == Decimal("1.5")
    assert record.demand_class == DEMAND_ELASTIC


def test_two_observations_at_distinct_prices_define_a_slope():
    [record] = calculatePriceElasticity([obs("a", 1, 10), obs("a", 2, 5)])
    assert record.elasticity == Decimal("-1")
    [other] = calculatePriceElasticity([obs("a", 1, 4), obs("a", 4, 2)])
    assert other.elasticity == Decimal("-0.5")


# --- total-price observations ----------------------------------------------


def test_total_price_observations_use_the_per_unit_price():
    # Totals are 10, 20, 40 for 10, 5, 2.5 units: unit prices are 1, 4, 16
    # and quantities 10, 5, 2.5 -- an elasticity of -0.5.
    [record] = calculatePriceElasticity(
        [
            total("a", 10, 10),
            total("a", 20, 5),
            total("a", 40, 2.5),
        ]
    )
    assert record.elasticity == Decimal("-0.5")
    assert record.min_price == Decimal(10)
    assert record.max_price == Decimal(40)
    assert record.total_quantity == Decimal("17.5")


def test_total_price_observations_with_one_unit_price_are_unidentified():
    [record] = calculatePriceElasticity([total("a", 2, 2), total("a", 4, 4), total("a", 6, 6)])
    assert record.elasticity is None
    assert record.elasticity_magnitude is None
    assert record.demand_class is None
    assert record.distinct_price_count == 3
    assert record.observation_count == 3


def test_total_price_and_per_unit_views_of_one_series_agree():
    per_unit = [(1, 100), (2, 50), (4, 25), (8, 12.5)]
    totals = [(price * quantity, quantity) for price, quantity in per_unit]
    [from_unit] = calculatePriceElasticity([obs("a", price, quantity) for price, quantity in per_unit])
    [from_total] = calculatePriceElasticity([total("a", price, quantity) for price, quantity in totals])
    assert from_total.elasticity == from_unit.elasticity == Decimal("-1")


# --- edge cases -------------------------------------------------------------


def test_empty_input_returns_empty_list():
    assert calculatePriceElasticity([]) == []
    assert calculatePriceElasticity(()) == []


def test_single_observation_bucket_is_unidentified():
    [record] = calculatePriceElasticity([obs("a", 3, 7)])
    assert record.elasticity is None
    assert record.elasticity_magnitude is None
    assert record.demand_class is None
    assert record.observation_count == 1
    assert record.distinct_price_count == 1
    assert record.min_price == record.max_price == Decimal(3)
    assert record.total_quantity == Decimal(7)


def test_one_price_for_every_observation_is_unidentified():
    [record] = calculatePriceElasticity([obs("a", 5, 1), obs("a", 5, 10), obs("a", 5, 100)])
    assert record.elasticity is None
    assert record.distinct_price_count == 1
    assert record.total_quantity == Decimal(111)


def test_flat_quantity_has_exactly_zero_elasticity():
    [record] = calculatePriceElasticity([obs("a", 1, 5), obs("a", 2, 5), obs("a", 3, 5)])
    assert record.elasticity == Decimal(0)
    assert record.elasticity_magnitude == Decimal(0)
    assert record.demand_class == DEMAND_INELASTIC


def test_duplicate_observations_do_not_change_the_slope():
    [record] = calculatePriceElasticity([obs("a", 1, 10), obs("a", 2, 5), obs("a", 1, 10), obs("a", 2, 5)])
    assert record.elasticity == Decimal("-1")
    assert record.observation_count == 4
    assert record.distinct_price_count == 2


def test_whitespace_bucket_names_are_stripped():
    [record] = calculatePriceElasticity([obs("  hard  ", 1, 10), obs("hard", 2, 5)])
    assert record.complexity_bucket == "hard"
    assert record.observation_count == 2


def test_task_complexity_alias_names_the_bucket():
    [record] = calculatePriceElasticity(
        [
            {"task_complexity": "easy", "price": 1, "quantity": 10},
            {"task_complexity": "easy", "price": 2, "quantity": 5},
        ]
    )
    assert record.complexity_bucket == "easy"
    assert record.elasticity == Decimal("-1")


def test_extra_fields_are_ignored_and_inputs_are_not_mutated():
    observations = [
        {**obs("a", 1, 10), "private_bid": 4, "note": "x"},
        {**obs("a", 2, 5), "private_bid": 9},
    ]
    snapshot = [dict(row) for row in observations]
    [record] = calculatePriceElasticity(observations)
    assert observations == snapshot
    assert not hasattr(record, "private_bid") and not hasattr(record, "note")


def test_object_observations_and_generators_are_accepted():
    rows = calculatePriceElasticity(
        iter(
            [
                Observation("obj", 1, 10, note="ignored"),
                Observation("obj", 2, 5),
                {**obs("map", 1, 10), "x": 1},
                obs("map", 2, 5),
            ]
        )
    )
    assert [row.complexity_bucket for row in rows] == ["obj", "map"]
    assert all(row.elasticity == Decimal("-1") for row in rows)


def test_prices_may_be_int_float_or_decimal():
    as_int = calculatePriceElasticity([obs("a", 1, 10), obs("a", 4, 5)])[0]
    as_float = calculatePriceElasticity([obs("a", 1.0, 10.0), obs("a", 4.0, 5.0)])[0]
    as_decimal = calculatePriceElasticity(
        [obs("a", Decimal("1"), Decimal("10")), obs("a", Decimal("4"), Decimal("5"))]
    )[0]
    assert as_int == as_float == as_decimal


def test_floats_convert_through_shortest_repr():
    [record] = calculatePriceElasticity([obs("a", 0.1, 0.3), obs("a", 0.2, 0.15)])
    assert record.min_price == Decimal("0.1")
    assert record.max_price == Decimal("0.2")
    assert record.total_quantity == Decimal("0.45")
    assert record.elasticity == Decimal("-1")


def test_total_quantity_is_an_exact_decimal_sum():
    [record] = calculatePriceElasticity([obs("a", 1, 0.1), obs("a", 2, 0.2)])
    assert record.total_quantity == Decimal("0.3")


def test_elasticity_is_rounded_half_even_to_elasticity_places():
    assert ELASTICITY_PLACES == 12
    [record] = calculatePriceElasticity([obs("a", 1, 10), obs("a", 3, 7)])
    expected = round(float_slope([(1, 10), (3, 7)]), 12)
    assert record.elasticity == Decimal(str(expected))
    assert record.elasticity.as_tuple().exponent == -ELASTICITY_PLACES


def test_results_ignore_the_global_decimal_context():
    observations = [obs("a", 1, 10), obs("a", 3, 7), obs("a", 5, 4)]
    expected = calculatePriceElasticity(observations)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        ctx.Emax = 5
        ctx.Emin = -5
        actual = calculatePriceElasticity(observations)
    assert actual == expected


def test_extreme_magnitudes_still_scale_logs_exactly():
    [record] = calculatePriceElasticity(
        [
            obs("a", Decimal("1e-150"), Decimal("1e150")),
            obs("a", Decimal("1e150"), Decimal("1e-150")),
        ]
    )
    assert record.elasticity == Decimal("-1")


def test_periods_report_earliest_and_latest_in_string_order():
    [record] = calculatePriceElasticity(
        [
            obs("a", 1, 10, period="2026-03"),
            obs("a", 2, 5, period="2026-01"),
            obs("a", 4, 2.5, period=2025),
        ]
    )
    assert record.period_start == "2025"
    assert record.period_end == "2026-03"


def test_period_start_and_period_end_aliases_are_read():
    [record] = calculatePriceElasticity(
        [
            obs("a", 1, 10, period_start="2026-01", period_end="2026-02"),
            obs("a", 2, 5),
        ]
    )
    assert record.period_start == "2026-01"
    assert record.period_end == "2026-02"


def test_no_period_reports_none():
    [record] = calculatePriceElasticity([obs("a", 1, 10), obs("a", 2, 5)])
    assert record.period_start is None and record.period_end is None


def test_results_are_frozen_and_deterministic():
    observations = [obs("a", 1, 10), obs("a", 2, 5), obs("b", 3, 4), obs("b", 6, 1)]
    first = calculatePriceElasticity(observations)
    assert first == calculatePriceElasticity(observations)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first[0].elasticity = Decimal(0)


def test_to_dict_reports_a_plain_fixed_key_order():
    [record] = calculatePriceElasticity([obs("a", 1, 10, period="p1"), obs("a", 2, 5)])
    data = record.to_dict()
    assert list(data) == [
        "complexity_bucket",
        "observation_count",
        "distinct_price_count",
        "min_price",
        "max_price",
        "total_quantity",
        "period_start",
        "period_end",
        "elasticity",
        "elasticity_magnitude",
        "demand_class",
    ]
    assert data["elasticity"] == -1.0
    assert data["demand_class"] == DEMAND_UNITARY
    assert data["period_start"] == "p1"


def test_snake_case_alias_is_the_same_function():
    assert calculate_price_elasticity is calculatePriceElasticity


def test_module_exports_and_uses_only_the_standard_library():
    from subnet_replay import task_complexity_price_elasticity_calculator as module

    assert module.__all__ == [
        "BUCKET_FIELDS",
        "DEMAND_ELASTIC",
        "DEMAND_INELASTIC",
        "DEMAND_UNITARY",
        "ELASTICITY_PLACES",
        "LOG_PRECISION",
        "ROUNDING",
        "PriceElasticityRecord",
        "calculatePriceElasticity",
        "calculate_price_elasticity",
    ]
    assert list(inspect.signature(calculatePriceElasticity).parameters) == ["observations"]
    imports = {
        line.split()[1].split(".")[0]
        for line in inspect.getsource(module).splitlines()
        if line.startswith(("import ", "from "))
    }
    assert imports == {"__future__", "decimal", "math", "collections", "dataclasses", "fractions", "typing"}


# --- validation -------------------------------------------------------------


@pytest.mark.parametrize("observations", [None, 42, "obs", b"x", {"complexity_bucket": "a"}, {1, 2}])
def test_invalid_observations_container_is_type_error(observations):
    with pytest.raises(TypeError, match="observations must be an ordered iterable"):
        calculatePriceElasticity(observations)


@pytest.mark.parametrize("entry", [None, 3, "text", 1.5, Decimal(1), True])
def test_observation_that_is_not_mapping_or_object_is_type_error(entry):
    with pytest.raises(TypeError, match="must be a mapping or object"):
        calculatePriceElasticity([entry])


@pytest.mark.parametrize("entry", [{"price": 1, "quantity": 1}, {"price": 1, "quantity": 1, "complexity_bucket": None}])
def test_missing_bucket_is_value_error(entry):
    with pytest.raises(ValueError, match="missing required field 'complexity_bucket'"):
        calculatePriceElasticity([entry])


@pytest.mark.parametrize(
    "bucket, error",
    [("", ValueError), ("   ", ValueError), (5, TypeError), (True, TypeError), (Decimal(1), TypeError)],
)
def test_invalid_bucket_names_are_rejected(bucket, error):
    with pytest.raises(error, match="complexity_bucket|task_complexity"):
        calculatePriceElasticity([obs(bucket, 1, 1)])


@pytest.mark.parametrize("field", ["price", "quantity"])
def test_missing_required_number_is_value_error(field):
    entry = obs("a", 1, 1)
    del entry[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        calculatePriceElasticity([entry])


@pytest.mark.parametrize("bad", ["1", True, [1], {}])
@pytest.mark.parametrize("field", ["price", "quantity"])
def test_non_numeric_price_or_quantity_is_type_error(field, bad):
    entry = {"complexity_bucket": "a", "price": 1, "quantity": 1, field: bad}
    with pytest.raises(TypeError, match=field):
        calculatePriceElasticity([entry])


@pytest.mark.parametrize("field", ["price", "quantity"])
def test_none_price_or_quantity_is_missing_field(field):
    entry = {"complexity_bucket": "a", "price": 1, "quantity": 1, field: None}
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        calculatePriceElasticity([entry])


@pytest.mark.parametrize(
    "bad",
    [
        0,
        -1,
        -0.5,
        Decimal("0"),
        Decimal("-0.01"),
        float("nan"),
        float("inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("-Infinity"),
    ],
)
@pytest.mark.parametrize("field", ["price", "quantity"])
def test_non_positive_or_non_finite_numbers_are_value_errors(field, bad):
    entry = {"complexity_bucket": "a", "price": 1, "quantity": 1, field: bad}
    with pytest.raises(ValueError, match=field):
        calculatePriceElasticity([entry])


@pytest.mark.parametrize("bad", ["", "   ", 1.5, [1]])
def test_blank_or_non_string_periods_are_rejected(bad):
    entry = obs("a", 1, 1, period=bad)
    error = ValueError if isinstance(bad, str) else TypeError
    with pytest.raises(error, match="period"):
        calculatePriceElasticity([entry])


def test_integer_period_is_read_as_string():
    [record] = calculatePriceElasticity([obs("a", 1, 10, period=2025), obs("a", 2, 5, period=2026)])
    assert record.period_start == "2025"
    assert record.period_end == "2026"


@pytest.mark.parametrize("bad", ["true", 1, [True], "false"])
def test_total_price_flag_must_be_a_bool(bad):
    with pytest.raises(TypeError, match="total_price must be true or false"):
        calculatePriceElasticity([obs("a", 1, 1, total_price=bad)])


def test_total_price_flag_defaults_to_false():
    explicit = calculatePriceElasticity([obs("a", 1, 10, total_price=False), obs("a", 2, 5, total_price=False)])
    implicit = calculatePriceElasticity([obs("a", 1, 10), obs("a", 2, 5)])
    assert explicit == implicit
    assert BUCKET_FIELDS == ("complexity_bucket", "task_complexity")
    assert LOG_PRECISION == 60


def test_proportional_series_with_a_fractional_base_is_exact():
    prices = [Decimal(3) ** k / Decimal(2) ** k for k in range(6)]
    quantities = [Decimal(2) ** k for k in range(6)]
    [record] = calculatePriceElasticity([obs("a", p, q) for p, q in zip(prices, quantities)])
    assert record.elasticity == Decimal("1.709511291351")
    assert record.demand_class == DEMAND_ELASTIC


def test_declining_proportional_series_is_exact():
    observations = [
        obs("a", Decimal(1), Decimal(1)),
        obs("a", Decimal("0.5"), Decimal(2)),
        obs("a", Decimal("0.25"), Decimal(4)),
    ]
    assert calculatePriceElasticity(observations)[0].elasticity == Decimal("-1")


def test_flat_quantity_bucket_is_identified_with_zero_elasticity():
    [record] = calculatePriceElasticity([obs("a", 1, 5), obs("a", 3, 5)])
    assert record.identified
    assert record.elasticity == Decimal(0)
    assert record.demand_class == DEMAND_INELASTIC


def test_negative_elasticity_and_its_magnitude_have_opposite_signs():
    [record] = calculatePriceElasticity([obs("a", 1, 10), obs("a", 2, 4)])
    assert record.elasticity < 0
    assert record.elasticity_magnitude == -record.elasticity
    assert record.demand_class == DEMAND_ELASTIC


def test_many_buckets_keep_their_first_seen_order_and_values():
    observations = [
        obs("b", 1, 10),
        obs("a", 1, 100),
        obs("c", 2, 7),
        obs("b", 2, 5),
        obs("a", 2, 50),
        obs("c", 1, 10),
    ]
    rows = calculatePriceElasticity(observations)
    assert [row.complexity_bucket for row in rows] == ["b", "a", "c"]
    assert [row.elasticity for row in rows[:2]] == [Decimal("-1"), Decimal("-1")]
    assert float(rows[2].elasticity) == pytest.approx(float_slope([(1, 10), (2, 7)]), abs=1e-11)


def test_float_and_decimal_inputs_produce_identical_records():
    as_float = calculatePriceElasticity([obs("a", 0.1, 10.0), obs("a", 0.4, 2.5)])
    as_decimal = calculatePriceElasticity(
        [obs("a", Decimal("0.1"), Decimal("10")), obs("a", Decimal("0.4"), Decimal("2.5"))]
    )
    assert as_float == as_decimal
    assert as_float[0].elasticity == Decimal("-1")
