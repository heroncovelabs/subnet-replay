import decimal
from decimal import Decimal

import pytest

from subnet_replay.cohort_cost_efficiency_index import cohort_cost_efficiency_index


def rec(cohort, version, cost, accepted, status="settled", published=True):
    return {
        "cohort": cohort,
        "runner_version": version,
        "settled_cost_usd": cost,
        "accepted_count": accepted,
        "status": status,
        "published": published,
    }


RUN = [
    rec("w1", "v1", 10, 5),
    rec("w1", "v2", 6, 4),
    rec("w2", "v1", 9, 3),
    rec("w2", "v2", 3, 3),
]


def run(records=RUN):
    return cohort_cost_efficiency_index(records, "v1", "v2")


def test_per_cohort_figures():
    w1 = run()["per_cohort"]["w1"]
    assert w1["baseline_cost_per_accepted"] == Decimal(2)
    assert w1["improved_cost_per_accepted"] == Decimal("1.5")
    assert w1["cost_delta_per_accepted"] == Decimal("-0.5")
    assert w1["savings_ratio"] == Decimal("0.25")
    assert w1["efficiency_index"].quantize(Decimal("0.0001")) == Decimal("1.3333")


def test_overall_and_counts():
    out = run()
    assert out["used_record_count"] == 4
    assert out["excluded_record_count"] == 0
    overall = out["overall"]
    assert overall["baseline_cost"] == 19 and overall["baseline_accepted"] == 8
    assert overall["improved_cost"] == 9 and overall["improved_accepted"] == 7
    assert overall["baseline_cost_per_accepted"] == Decimal("2.375")


def test_cohorts_sorted():
    out = run(list(reversed(RUN)))
    assert list(out["per_cohort"]) == ["w1", "w2"]


def test_unpublished_and_unsettled_excluded():
    unmarked = {"cohort": "w1", "runner_version": "v2", "settled_cost_usd": 1,
                "accepted_count": 1, "status": "settled"}
    records = RUN + [
        rec("w1", "v2", 100, 1, published=False),
        rec("w1", "v2", 100, 1, status="pending"),
        unmarked,
        rec("w1", "v2", 100, 1, published="yes"),
    ]
    out = run(records)
    assert out["excluded_record_count"] == 4
    assert out["per_cohort"] == run()["per_cohort"]


def test_other_versions_ignored():
    out = run(RUN + [rec("w1", "v3", 1000, 1), rec("w9", "v3", 1, 1, published=False)])
    assert out["excluded_record_count"] == 0
    assert "w9" not in out["per_cohort"]


def test_one_sided_cohort():
    w1 = run([rec("w1", "v1", 4, 2)])["per_cohort"]["w1"]
    assert w1["baseline_cost_per_accepted"] == 2
    assert w1["improved_cost_per_accepted"] is None
    assert w1["efficiency_index"] is None and w1["savings_ratio"] is None


def test_zero_accepted_gives_none():
    w1 = run([rec("w1", "v1", 4, 0), rec("w1", "v2", 4, 2)])["per_cohort"]["w1"]
    assert w1["baseline_cost_per_accepted"] is None
    assert w1["efficiency_index"] is None


def test_zero_improved_cost_has_no_index():
    w1 = run([rec("w1", "v1", 4, 2), rec("w1", "v2", 0, 2)])["per_cohort"]["w1"]
    assert w1["improved_cost_per_accepted"] == 0
    assert w1["efficiency_index"] is None
    assert w1["savings_ratio"] == 1


def test_regression_gives_index_below_one():
    w1 = run([rec("w1", "v1", 2, 2), rec("w1", "v2", 4, 2)])["per_cohort"]["w1"]
    assert w1["efficiency_index"] == Decimal("0.5")
    assert w1["savings_ratio"] == Decimal("-1")


def test_float_costs_exact():
    records = [rec("w1", "v1", 0.1, 1), rec("w1", "v1", 0.2, 1), rec("w1", "v2", 0.3, 2)]
    w1 = run(records)["per_cohort"]["w1"]
    assert w1["baseline_cost"] == Decimal("0.3")
    assert w1["improved_cost_per_accepted"] == Decimal("0.15")


def test_empty_input():
    out = run([])
    assert out["per_cohort"] == {}
    assert out["overall"]["efficiency_index"] is None


def test_independent_of_global_decimal_context():
    expected = run()
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        assert run() == expected


def test_deterministic_and_generator_input():
    assert run() == run()
    assert run(r for r in RUN) == run()


@pytest.mark.parametrize(
    "bad",
    [
        rec("", "v1", 1, 1),
        rec("w", "", 1, 1),
        rec("w", "v1", -1, 1),
        rec("w", "v1", float("nan"), 1),
        rec("w", "v1", float("inf"), 1),
        rec("w", "v1", Decimal("NaN"), 1),
        rec("w", "v1", True, 1),
        rec("w", "v1", "1", 1),
        rec("w", "v1", 1, -1),
        rec("w", "v1", 1, True),
        rec("w", "v1", 1, 1.5),
    ],
)
def test_malformed_records_rejected(bad):
    with pytest.raises(ValueError):
        run([bad])


def test_non_mapping_record():
    with pytest.raises(TypeError):
        run([["not", "a", "mapping"]])


@pytest.mark.parametrize("base,imp", [("v1", "v1"), ("", "v2"), ("v1", ""), (None, "v2")])
def test_bad_version_arguments(base, imp):
    with pytest.raises(ValueError):
        cohort_cost_efficiency_index(RUN, base, imp)
