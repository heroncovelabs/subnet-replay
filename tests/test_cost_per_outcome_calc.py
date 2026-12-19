import decimal
import json
from decimal import Decimal

import pytest

from subnet_replay.cost_per_outcome_calc import (
    cost_per_accepted_outcome,
    cost_per_accepted_outcome_jsonl,
)


def attempt(outcome_id, cost, status_code=200):
    return {"outcome_id": outcome_id, "kind": "attempt", "cost_usd": cost, "status_code": status_code}


def verify(outcome_id, cost, accepted):
    return {"outcome_id": outcome_id, "kind": "verification", "cost_usd": cost, "accepted": accepted}


MIXED_RUN = [
    attempt("a", 0.1, 500),
    attempt("a", 0.1),
    verify("a", 0.05, True),
    attempt("b", 0.2),
    verify("b", 0.05, False),
    attempt("c", 0.3, 429),
    attempt("c", 0.3),
    attempt("c", 0.3),
    verify("c", 0.05, False),
    verify("c", 0.05, True),
    attempt("d", 0.4),
]


def test_single_accepted_outcome():
    report = cost_per_accepted_outcome([attempt("t1", 0.5), verify("t1", 0.25, True)])
    assert report["outcome_count"] == 1
    assert report["accepted_count"] == 1
    assert report["total_cost"] == Decimal("0.75")
    assert report["cost_per_accepted_outcome"] == Decimal("0.75")
    assert report["per_outcome"]["t1"]["status"] == "accepted"


def test_mixed_run_totals_include_failures_retries_and_verification():
    report = cost_per_accepted_outcome(MIXED_RUN)
    assert report["outcome_count"] == 4
    assert report["accepted_count"] == 2
    assert report["rejected_count"] == 1
    assert report["unverified_count"] == 1
    assert report["attempt_count"] == 7
    assert report["failed_attempt_count"] == 2
    assert report["retry_count"] == 3
    assert report["verification_count"] == 4
    assert report["attempt_cost"] == Decimal("1.7")
    assert report["failed_attempt_cost"] == Decimal("0.4")
    assert report["verification_cost"] == Decimal("0.20")
    assert report["total_cost"] == Decimal("1.90")
    assert report["cost_per_accepted_outcome"] == Decimal("0.95")


def test_per_outcome_breakdown_in_first_seen_order():
    report = cost_per_accepted_outcome(MIXED_RUN)
    assert list(report["per_outcome"]) == ["a", "b", "c", "d"]
    c = report["per_outcome"]["c"]
    assert c == {
        "status": "accepted",
        "attempt_count": 3,
        "failed_attempt_count": 1,
        "retry_count": 2,
        "verification_count": 2,
        "attempt_cost": Decimal("0.9"),
        "failed_attempt_cost": Decimal("0.3"),
        "verification_cost": Decimal("0.10"),
        "total_cost": Decimal("1.00"),
    }
    assert report["per_outcome"]["b"]["status"] == "rejected"
    assert report["per_outcome"]["d"]["status"] == "unverified"


def test_last_verification_verdict_wins():
    report = cost_per_accepted_outcome([attempt("x", 1), verify("x", 0, True), verify("x", 0, False)])
    assert report["per_outcome"]["x"]["status"] == "rejected"
    assert report["accepted_count"] == 0


def test_no_accepted_outcome_gives_none():
    report = cost_per_accepted_outcome([attempt("x", 1, 503), verify("x", 1, False)])
    assert report["total_cost"] == Decimal(2)
    assert report["cost_per_accepted_outcome"] is None


def test_empty_input():
    report = cost_per_accepted_outcome([])
    assert report["outcome_count"] == 0
    assert report["total_cost"] == Decimal(0)
    assert report["cost_per_accepted_outcome"] is None
    assert report["per_outcome"] == {}


def test_kind_defaults_to_attempt_and_int_ids_are_allowed():
    report = cost_per_accepted_outcome([{"outcome_id": 7, "cost_usd": 2, "status_code": 201}, verify(7, 1, True)])
    assert report["attempt_count"] == 1
    assert report["failed_attempt_count"] == 0
    assert report["cost_per_accepted_outcome"] == Decimal(3)


def test_float_costs_are_exact_and_division_ignores_global_context():
    records = [attempt(i, 0.1) for i in range(3)] + [verify(i, 0, True) for i in range(3)]
    records.append(attempt("extra", 0.1))
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        report = cost_per_accepted_outcome(records)
    assert report["total_cost"] == Decimal("0.4")
    assert report["cost_per_accepted_outcome"] == Decimal("0.1333333333333333333333333333")


def test_decimal_costs_accepted():
    report = cost_per_accepted_outcome([attempt("x", Decimal("1.25")), verify("x", Decimal("0.75"), True)])
    assert report["cost_per_accepted_outcome"] == Decimal("2.00")


def test_deterministic_for_repeated_calls():
    assert cost_per_accepted_outcome(MIXED_RUN) == cost_per_accepted_outcome(list(MIXED_RUN))


def test_input_is_not_mutated():
    records = [dict(r) for r in MIXED_RUN]
    cost_per_accepted_outcome(records)
    assert records == MIXED_RUN


def test_jsonl_from_lines():
    lines = [json.dumps(r) for r in MIXED_RUN]
    lines.insert(2, "   ")
    assert cost_per_accepted_outcome_jsonl(lines) == cost_per_accepted_outcome(MIXED_RUN)


def test_jsonl_from_path(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in MIXED_RUN), encoding="utf-8")
    report = cost_per_accepted_outcome_jsonl(path)
    assert report["cost_per_accepted_outcome"] == Decimal("0.95")


def test_jsonl_strict_and_lenient():
    lines = [json.dumps(attempt("x", 1)), "{not json", json.dumps(verify("x", 1, True))]
    with pytest.raises(ValueError, match="line 2"):
        cost_per_accepted_outcome_jsonl(lines)
    report = cost_per_accepted_outcome_jsonl(lines, strict=False)
    assert report["cost_per_accepted_outcome"] == Decimal(2)


@pytest.mark.parametrize(
    "record, error, message",
    [
        ({"cost_usd": 1, "status_code": 200}, ValueError, "outcome_id"),
        ({"outcome_id": "", "cost_usd": 1, "status_code": 200}, ValueError, "empty"),
        ({"outcome_id": True, "cost_usd": 1, "status_code": 200}, TypeError, "outcome_id"),
        ({"outcome_id": 1.5, "cost_usd": 1, "status_code": 200}, TypeError, "outcome_id"),
        ({"outcome_id": "x", "status_code": 200}, ValueError, "cost_usd"),
        ({"outcome_id": "x", "cost_usd": "1", "status_code": 200}, TypeError, "cost_usd"),
        ({"outcome_id": "x", "cost_usd": True, "status_code": 200}, TypeError, "cost_usd"),
        ({"outcome_id": "x", "cost_usd": -0.01, "status_code": 200}, ValueError, "non-negative"),
        ({"outcome_id": "x", "cost_usd": float("nan"), "status_code": 200}, ValueError, "finite"),
        ({"outcome_id": "x", "cost_usd": float("inf"), "status_code": 200}, ValueError, "finite"),
        ({"outcome_id": "x", "cost_usd": Decimal("Infinity"), "status_code": 200}, ValueError, "finite"),
        ({"outcome_id": "x", "cost_usd": 1}, ValueError, "status_code"),
        ({"outcome_id": "x", "cost_usd": 1, "status_code": "200"}, TypeError, "status_code"),
        ({"outcome_id": "x", "kind": "verification", "cost_usd": 1}, ValueError, "accepted"),
        ({"outcome_id": "x", "kind": "verification", "cost_usd": 1, "accepted": 1}, TypeError, "accepted"),
        ({"outcome_id": "x", "kind": "retry", "cost_usd": 1}, ValueError, "kind"),
    ],
)
def test_malformed_records_raise(record, error, message):
    with pytest.raises(error, match=message):
        cost_per_accepted_outcome([attempt("ok", 1), record])


def test_error_message_reports_record_index():
    with pytest.raises(ValueError, match="record 1"):
        cost_per_accepted_outcome([attempt("ok", 1), {"outcome_id": "x", "cost_usd": -1, "status_code": 200}])


def test_non_mapping_record_raises():
    with pytest.raises(TypeError, match="record 0 must be a mapping"):
        cost_per_accepted_outcome([["outcome_id", "x"]])
