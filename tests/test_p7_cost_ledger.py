import dataclasses
import math
from types import SimpleNamespace

import pytest

from subnet_replay.swarm_eval.cost_ledger import CostSummary, summarize_costs


def ev(status, cost_usd=None, cost_known=True):
    return {"status": status, "cost_usd": cost_usd, "cost_known": cost_known}


def test_empty_events():
    assert summarize_costs([]) == CostSummary(0, 0, 0, 0, 0, 0, 0, None, None)


def test_fully_known_costs():
    out = summarize_costs([ev("accepted", 0.10), ev("accepted", 0.20), ev("failed", 0.30)])
    assert out == CostSummary(
        total_jobs=3,
        accepted_jobs=2,
        failed_jobs=1,
        known_cost_jobs=3,
        unknown_cost_jobs=0,
        paid_micros=300_000,
        failed_micros=300_000,
        all_in_cost_per_accepted_usd=0.3,
        known_only_cost_per_accepted_usd=0.3,
    )


def test_micros_are_exact_integers():
    out = summarize_costs([ev("accepted", 0.1)] * 10 + [ev("failed", 0.000_000_4), ev("failed", 0.000_000_6)])
    assert out.paid_micros == 1_000_000
    assert isinstance(out.paid_micros, int)
    assert out.failed_micros == 1
    assert out.all_in_cost_per_accepted_usd == 1_000_001 / 1e6 / 10


def test_integer_cost_usd_is_accepted():
    out = summarize_costs([ev("accepted", 2)])
    assert out.paid_micros == 2_000_000
    assert out.all_in_cost_per_accepted_usd == 2.0


def test_known_zero_cost_is_preserved():
    out = summarize_costs([ev("accepted", 0.0), ev("failed", 0)])
    assert out.paid_micros == 0
    assert out.failed_micros == 0
    assert out.known_cost_jobs == 2
    assert out.all_in_cost_per_accepted_usd == 0.0
    assert out.known_only_cost_per_accepted_usd == 0.0


def test_unknown_accepted_cost_hides_paid_only():
    out = summarize_costs([ev("accepted", 0.5), ev("accepted", None, False), ev("failed", 0.25)])
    assert out.paid_micros is None
    assert out.failed_micros == 250_000
    assert out.known_cost_jobs == 2
    assert out.unknown_cost_jobs == 1
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd == 0.375


def test_unknown_failed_cost_hides_failed_only():
    out = summarize_costs([ev("accepted", 0.5), ev("failed", 9.99, False)])
    assert out.paid_micros == 500_000
    assert out.failed_micros is None
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd == 0.5


def test_unknown_cost_ignores_cost_usd_value():
    out = summarize_costs([ev("accepted", 0.0, False), ev("accepted", 1.0)])
    assert out.paid_micros is None
    assert out.known_only_cost_per_accepted_usd == 0.5


def test_known_only_is_lower_bound_of_all_in():
    known = [ev("accepted", 0.4), ev("failed", 0.2)]
    partial = summarize_costs(known + [ev("failed", None, False)])
    assert partial.all_in_cost_per_accepted_usd is None
    assert partial.known_only_cost_per_accepted_usd == pytest.approx(0.6)
    full = summarize_costs(known + [ev("failed", 0.1)])
    assert full.all_in_cost_per_accepted_usd == pytest.approx(0.7)
    assert partial.known_only_cost_per_accepted_usd <= full.all_in_cost_per_accepted_usd


def test_all_costs_unknown():
    out = summarize_costs([ev("accepted", None, False), ev("failed", None, False)])
    assert out.known_cost_jobs == 0
    assert out.unknown_cost_jobs == 2
    assert out.paid_micros is None
    assert out.failed_micros is None
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd is None


def test_no_accepted_jobs_gives_no_per_accepted_costs():
    out = summarize_costs([ev("failed", 0.3), ev("failed", 0.2)])
    assert out.accepted_jobs == 0
    assert out.paid_micros == 0
    assert out.failed_micros == 500_000
    assert out.all_in_cost_per_accepted_usd is None
    assert out.known_only_cost_per_accepted_usd is None


def test_accepts_objects_and_generators():
    events = (SimpleNamespace(status=s, cost_usd=c, cost_known=True) for s, c in [("accepted", 1.5), ("failed", 0.5)])
    out = summarize_costs(events)
    assert out.paid_micros == 1_500_000
    assert out.failed_micros == 500_000
    assert out.all_in_cost_per_accepted_usd == 2.0


def test_summary_is_frozen():
    out = summarize_costs([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.total_jobs = 1


@pytest.mark.parametrize("status", ["ok", "ACCEPTED", None])
def test_rejects_unknown_status(status):
    with pytest.raises(ValueError, match="status"):
        summarize_costs([ev(status, 0.1)])


@pytest.mark.parametrize("cost_known", [1, "true", None])
def test_rejects_non_bool_cost_known(cost_known):
    with pytest.raises(TypeError, match="cost_known"):
        summarize_costs([ev("accepted", 0.1, cost_known)])


@pytest.mark.parametrize("cost_usd", [None, "0.1", True])
def test_rejects_non_numeric_known_cost(cost_usd):
    with pytest.raises(TypeError, match="cost_usd"):
        summarize_costs([ev("accepted", cost_usd)])


@pytest.mark.parametrize("cost_usd", [-0.01, math.inf, math.nan])
def test_rejects_invalid_known_cost(cost_usd):
    with pytest.raises(ValueError, match="cost_usd"):
        summarize_costs([ev("accepted", cost_usd)])


@pytest.mark.parametrize("missing", ["status", "cost_usd", "cost_known"])
def test_rejects_missing_fields(missing):
    event = ev("accepted", 0.1)
    del event[missing]
    with pytest.raises(ValueError, match=missing):
        summarize_costs([event])
    obj = SimpleNamespace(**event)
    with pytest.raises(ValueError, match=missing):
        summarize_costs([obj])
