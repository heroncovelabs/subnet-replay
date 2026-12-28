import dataclasses
from decimal import Decimal

import pytest

from subnet_replay.swarm_eval.cost_ledger import CostSummary, summarize_costs


def ev(status, cost_usd=None, cost_known=True):
    return {"status": status, "cost_usd": cost_usd, "cost_known": cost_known}


def test_happy_path_counts_and_micros():
    out = summarize_costs([
        ev("accepted", 0.10),
        ev("accepted", 0.20),
        ev("failed", 0.05),
    ])
    assert out.total_jobs == 3
    assert out.accepted_jobs == 2
    assert out.failed_jobs == 1
    assert out.known_cost_jobs == 3
    assert out.unknown_cost_jobs == 0
    assert out.paid_micros == 300_000
    assert out.failed_micros == 50_000
    assert out.all_in_cost_per_accepted_usd == pytest.approx(0.175)
    assert out.known_only_cost_per_accepted_usd == pytest.approx(0.175)


def test_all_in_uses_exact_integer_micros():
    out = summarize_costs([ev("accepted", 1), ev("accepted", 2), ev("rejected", Decimal("0.5"))])
    assert out.paid_micros == 3_000_000
    assert out.failed_micros == 500_000
    assert out.all_in_cost_per_accepted_usd == 3.5 / 2
    assert out.known_only_cost_per_accepted_usd == 3.5 / 2


def test_micro_rounding_of_fractional_costs():
    out = summarize_costs([ev("accepted", 0.0000004), ev("accepted", 0.0000006)])
    assert out.paid_micros == 1  # round(0.4)=0 and round(0.6)=1
    assert out.failed_micros == 0


def test_zero_cost_known_is_preserved_as_zero_micros():
    out = summarize_costs([ev("accepted", 0), ev("failed", 0.0)])
    assert out.paid_micros == 0
    assert out.failed_micros == 0
    assert out.known_cost_jobs == 2
    assert out.all_in_cost_per_accepted_usd == 0.0
    assert out.known_only_cost_per_accepted_usd == 0.0


def test_no_delivery_counts_as_failed_and_does_not_raise():
    out = summarize_costs([ev("accepted", 1), ev("no_delivery", 0.25)])
    assert out.failed_jobs == 1
    assert out.failed_micros == 250_000


@pytest.mark.parametrize("status", ["failed", "no_delivery", "rejected", "error", "timeout", "cancelled"])
def test_every_non_accepted_status_counts_as_failed(status):
    out = summarize_costs([ev("accepted", 1), ev(status, 1)])
    assert out.accepted_jobs == 1
    assert out.failed_jobs == 1


def test_unknown_accepted_cost_makes_paid_none_and_all_in_none():
    out = summarize_costs([ev("accepted", 1), ev("accepted", None, cost_known=False)])
    assert out.paid_micros is None
    assert out.failed_micros == 0
    assert out.unknown_cost_jobs == 1
    assert out.known_cost_jobs == 1
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd == 0.5


def test_unknown_failed_cost_makes_failed_none_and_all_in_none():
    out = summarize_costs([ev("accepted", 1), ev("failed", None, cost_known=False)])
    assert out.failed_micros is None
    assert out.paid_micros == 1_000_000
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd == 1.0


def test_unknown_cost_ignores_cost_usd_value():
    out = summarize_costs([ev("accepted", 5, cost_known=False), ev("accepted", 1)])
    assert out.paid_micros is None
    assert out.known_only_cost_per_accepted_usd == 0.5


def test_known_only_is_none_when_no_known_costs():
    out = summarize_costs([ev("accepted", None, cost_known=False)])
    assert out.known_only_cost_per_accepted_usd is None
    assert out.all_in_cost_per_accepted_usd is None


def test_no_accepted_jobs_gives_none_per_accepted():
    out = summarize_costs([ev("failed", 1), ev("timeout", 2)])
    assert out.accepted_jobs == 0
    assert out.paid_micros == 0
    assert out.failed_micros == 3_000_000
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd is None


def test_empty_events():
    out = summarize_costs([])
    assert out == CostSummary(
        total_jobs=0,
        accepted_jobs=0,
        failed_jobs=0,
        known_cost_jobs=0,
        unknown_cost_jobs=0,
        paid_micros=0,
        failed_micros=0,
        all_in_cost_per_accepted_usd=None,
        known_only_cost_per_accepted_usd=None,
    )


def test_accepts_generator_and_objects():
    class Obj:
        def __init__(self, status, cost_usd, cost_known):
            self.status = status
            self.cost_usd = cost_usd
            self.cost_known = cost_known

    out = summarize_costs(x for x in [Obj("accepted", 2, True), Obj("cancelled", 1, True)])
    assert out.accepted_jobs == 1
    assert out.paid_micros == 2_000_000
    assert out.failed_micros == 1_000_000


def test_summary_is_frozen():
    out = summarize_costs([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.total_jobs = 5


@pytest.mark.parametrize("cost", [-0.01, float("nan"), float("inf"), Decimal("NaN")])
def test_rejects_invalid_known_costs(cost):
    with pytest.raises(ValueError):
        summarize_costs([ev("accepted", cost)])


@pytest.mark.parametrize("cost", [None, "1", True, [1]])
def test_rejects_non_numeric_known_costs(cost):
    with pytest.raises(TypeError):
        summarize_costs([ev("accepted", cost)])


@pytest.mark.parametrize("status", [None, 1, b"accepted"])
def test_rejects_non_string_status(status):
    with pytest.raises(TypeError):
        summarize_costs([ev(status, 1)])


@pytest.mark.parametrize("known", [None, 1, "yes"])
def test_rejects_non_bool_cost_known(known):
    with pytest.raises(TypeError):
        summarize_costs([ev("accepted", 1, cost_known=known)])


def test_unknown_accepted_and_unknown_failed_together():
    out = summarize_costs([ev("accepted", None, cost_known=False), ev("failed", None, cost_known=False), ev("accepted", 2)])
    assert out.paid_micros is None
    assert out.failed_micros is None
    assert out.unknown_cost_jobs == 2
    assert out.known_cost_jobs == 1
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd == 1.0


def test_unknown_failed_as_first_event_only_affects_failed_side():
    out = summarize_costs([ev("failed", None, cost_known=False), ev("accepted", 3), ev("accepted", 1)])
    assert out.failed_micros is None
    assert out.paid_micros == 4_000_000
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd == 2.0


def test_unknown_accepted_as_last_event_nulls_paid():
    out = summarize_costs([ev("accepted", 1), ev("failed", 0), ev("accepted", None, cost_known=False)])
    assert out.paid_micros is None
    assert out.failed_micros == 0
    assert out.failed_jobs == 1
    assert out.known_only_cost_per_accepted_usd == 0.5


def test_zero_known_failed_with_unknown_accepted_keeps_failed_zero():
    out = summarize_costs([ev("rejected", 0), ev("accepted", None, cost_known=False)])
    assert out.failed_micros == 0
    assert out.paid_micros is None


def test_invalid_event_after_valid_events_raises():
    with pytest.raises(ValueError, match="event 2"):
        summarize_costs([ev("accepted", 1), ev("failed", 1), ev("accepted", -1)])


@pytest.mark.parametrize("missing", ["status", "cost_usd", "cost_known"])
def test_rejects_missing_fields(missing):
    event = ev("accepted", 1)
    del event[missing]
    with pytest.raises(ValueError, match="event 0"):
        summarize_costs([event])
