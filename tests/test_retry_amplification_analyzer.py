import dataclasses
import math

import pytest

from subnet_replay.retry_amplification_analyzer import (
    RetryAmplificationReport,
    analyze_retry_amplification,
)


def ok(delivery_id, seconds=1.0):
    return {"delivery_id": delivery_id, "accepted": True, "wall_seconds": seconds}


def fail(delivery_id, reason="timeout", seconds=1.0):
    return {"delivery_id": delivery_id, "accepted": False, "wall_seconds": seconds, "failure_reason": reason}


MIXED_LEDGER = [
    fail("a", "timeout", 2.0),
    fail("b", "rate_limited", 0.5),
    ok("a", 1.0),
    fail("b", "timeout", 1.5),
    ok("b", 0.25),
    ok("c", 3.0),
    fail("d", "timeout", 4.0),
    fail("d", "upstream 5xx", 0.75),
]


def test_mixed_ledger_report():
    report = analyze_retry_amplification(MIXED_LEDGER)
    assert report == RetryAmplificationReport(
        total_attempts=8,
        delivery_count=4,
        accepted_deliveries=3,
        retry_count=4,
        amplification_ratio=8 / 3,
        wasted_wall_seconds=8.75,
        top_failure_reasons=(("timeout", 3), ("rate_limited", 1)),
    )


def test_all_first_try_successes_have_ratio_one():
    report = analyze_retry_amplification([ok("a", 1.5), ok("b", 2.5), ok(7, 0.5)])
    assert report.amplification_ratio == 1.0
    assert report.retry_count == 0
    assert report.wasted_wall_seconds == 0.0
    assert report.top_failure_reasons == ()


def test_empty_ledger():
    report = analyze_retry_amplification([])
    assert report == RetryAmplificationReport(0, 0, 0, 0, None, 0.0, ())


def test_no_accepted_delivery_has_no_ratio_and_all_time_wasted():
    report = analyze_retry_amplification([fail("a", seconds=1.0), fail("a", seconds=2.0)])
    assert report.amplification_ratio is None
    assert report.accepted_deliveries == 0
    assert report.wasted_wall_seconds == 3.0
    assert report.top_failure_reasons == (("timeout", 1),)


def test_final_failure_does_not_trigger_retry():
    report = analyze_retry_amplification([fail("a", "boom"), ok("b")])
    assert report.top_failure_reasons == ()
    assert report.wasted_wall_seconds == 1.0


def test_duplicate_acceptances_are_wasted_but_counted_once():
    report = analyze_retry_amplification([ok("a", 1.0), ok("a", 2.0)])
    assert report.accepted_deliveries == 1
    assert report.amplification_ratio == 2.0
    assert report.wasted_wall_seconds == 2.0


def test_interleaved_deliveries_group_by_id():
    ledger = [fail(1, "x"), fail(2, "y"), fail(1, "x"), ok(2), ok(1)]
    report = analyze_retry_amplification(ledger)
    assert report.delivery_count == 2
    assert report.top_failure_reasons == (("x", 2), ("y", 1))


def test_reason_ties_break_alphabetically_and_top_n_limits():
    ledger = [fail("a", "zeta"), ok("a"), fail("b", "alpha"), ok("b"), fail("c", "mid"), ok("c")]
    report = analyze_retry_amplification(ledger, top_n=2)
    assert report.top_failure_reasons == (("alpha", 1), ("mid", 1))


def test_missing_blank_and_none_reasons_are_unknown():
    ledger = [
        {"delivery_id": "a", "accepted": False, "wall_seconds": 1},
        fail("a", None),
        fail("a", "   "),
        ok("a"),
    ]
    report = analyze_retry_amplification(ledger)
    assert report.top_failure_reasons == (("unknown", 3),)


def test_redacted_reasons_are_grouped_verbatim_after_stripping():
    ledger = [
        fail("a", "auth failed: token=[REDACTED] "),
        fail("a", "auth failed: token=[REDACTED]"),
        ok("a"),
    ]
    report = analyze_retry_amplification(ledger)
    assert report.top_failure_reasons == (("auth failed: token=[REDACTED]", 2),)


def test_accepted_attempt_reason_is_ignored():
    record = dict(ok("a"), failure_reason="stale")
    report = analyze_retry_amplification([fail("a", "timeout"), record])
    assert report.top_failure_reasons == (("timeout", 1),)


def test_wasted_seconds_sum_is_exact():
    ledger = [fail("a", seconds=0.1) for _ in range(10)] + [ok("a")]
    report = analyze_retry_amplification(ledger)
    assert report.wasted_wall_seconds == 1.0


def test_accepts_generator_and_is_deterministic():
    first = analyze_retry_amplification(record for record in MIXED_LEDGER)
    second = analyze_retry_amplification(list(MIXED_LEDGER))
    assert first == second


def test_report_is_frozen():
    report = analyze_retry_amplification([ok("a")])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.total_attempts = 5


def test_input_records_are_not_mutated():
    ledger = [fail("a", " timeout "), ok("a")]
    snapshot = [dict(record) for record in ledger]
    analyze_retry_amplification(ledger)
    assert ledger == snapshot


@pytest.mark.parametrize(
    "record, error",
    [
        ("not a mapping", TypeError),
        ({"accepted": True, "wall_seconds": 1}, ValueError),
        ({"delivery_id": "", "accepted": True, "wall_seconds": 1}, ValueError),
        ({"delivery_id": True, "accepted": True, "wall_seconds": 1}, TypeError),
        ({"delivery_id": 1.5, "accepted": True, "wall_seconds": 1}, TypeError),
        ({"delivery_id": "a", "wall_seconds": 1}, ValueError),
        ({"delivery_id": "a", "accepted": "yes", "wall_seconds": 1}, TypeError),
        ({"delivery_id": "a", "accepted": True}, ValueError),
        ({"delivery_id": "a", "accepted": True, "wall_seconds": "1"}, TypeError),
        ({"delivery_id": "a", "accepted": True, "wall_seconds": False}, TypeError),
        ({"delivery_id": "a", "accepted": True, "wall_seconds": -0.5}, ValueError),
        ({"delivery_id": "a", "accepted": True, "wall_seconds": math.nan}, ValueError),
        ({"delivery_id": "a", "accepted": True, "wall_seconds": math.inf}, ValueError),
        ({"delivery_id": "a", "accepted": False, "wall_seconds": 1, "failure_reason": 503}, TypeError),
    ],
)
def test_malformed_records_raise(record, error):
    with pytest.raises(error):
        analyze_retry_amplification([ok("ok"), record])


@pytest.mark.parametrize("top_n, error", [(0, ValueError), (-1, ValueError), (True, TypeError), (2.0, TypeError)])
def test_invalid_top_n_raises(top_n, error):
    with pytest.raises(error):
        analyze_retry_amplification([], top_n=top_n)
