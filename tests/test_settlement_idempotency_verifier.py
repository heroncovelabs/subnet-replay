import math
from types import SimpleNamespace

import pytest

from subnet_replay.settlement_idempotency_verifier import (
    IdempotencyFinding,
    render_report,
    verify_settlement_idempotency,
)


def sub(seq, settlement_id="stl-1", kind="receipt", amount=10.0, debited=False):
    return {
        "seq": seq,
        "settlement_id": settlement_id,
        "kind": kind,
        "amount": amount,
        "debited": debited,
    }


def test_replayed_submissions_with_single_debit_pass():
    report = verify_settlement_idempotency(
        [
            sub(0, debited=True),
            sub(1, kind="capture"),
            sub(2),
            sub(3, settlement_id="stl-2", amount=5, debited=True),
        ]
    )
    assert report.passed
    assert report.findings == ()
    first, second = report.verdicts
    assert (first.settlement_id, first.submission_count, first.replay_count) == ("stl-1", 3, 2)
    assert first.debit_count == 1 and first.exactly_once and first.debited_amount == 10.0
    assert second.settlement_id == "stl-2" and second.replay_count == 0
    assert report.to_dict() == {
        "passed": True,
        "settlement_count": 2,
        "submission_count": 4,
        "replay_count": 2,
        "debit_count": 2,
        "findings": [],
    }


def test_debit_posted_on_replay_still_counts_as_exactly_once():
    report = verify_settlement_idempotency([sub(0), sub(1, kind="capture", debited=True)])
    assert report.passed
    assert report.verdicts[0].debit_count == 1


def test_duplicate_debit_reports_redundant_amount():
    report = verify_settlement_idempotency(
        [sub(4, debited=True), sub(7, kind="capture", debited=True), sub(9, debited=True), sub(11)]
    )
    assert not report.passed
    assert report.findings == (
        IdempotencyFinding("duplicate_debit", "stl-1", (4, 7, 9), 20.0),
    )
    verdict = report.verdicts[0]
    assert verdict.debit_count == 3 and not verdict.exactly_once
    assert verdict.debited_amount == 30.0


def test_missing_debit_lists_all_submissions():
    report = verify_settlement_idempotency([sub(2), sub(5, kind="capture")])
    assert report.findings == (IdempotencyFinding("missing_debit", "stl-1", (2, 5), 10.0),)
    assert report.verdicts[0].debited_amount == 0.0


def test_amount_mismatch_on_replay():
    report = verify_settlement_idempotency(
        [sub(0, debited=True), sub(1, amount=10), sub(2, amount=12.5)]
    )
    assert report.findings == (IdempotencyFinding("amount_mismatch", "stl-1", (2,), 12.5),)


def test_findings_sorted_by_seq_then_kind():
    report = verify_settlement_idempotency(
        [
            sub(3, settlement_id="b"),
            sub(1, settlement_id="a", debited=True),
            sub(2, settlement_id="a", debited=True, amount=4),
            sub(0, settlement_id="b", amount=1),
        ]
    )
    assert [f.to_dict() for f in report.findings] == [
        {"kind": "missing_debit", "settlement_id": "b", "seqs": [0, 3], "amount": 1.0},
        {"kind": "duplicate_debit", "settlement_id": "a", "seqs": [1, 2], "amount": 4.0},
        {"kind": "amount_mismatch", "settlement_id": "a", "seqs": [2], "amount": 4.0},
        {"kind": "amount_mismatch", "settlement_id": "b", "seqs": [3], "amount": 10.0},
    ]


def test_result_is_independent_of_input_order():
    items = [
        sub(0, debited=True),
        sub(1, debited=True),
        sub(2, settlement_id="x"),
        sub(3, settlement_id="x", amount=3),
    ]
    forward = verify_settlement_idempotency(items)
    backward = verify_settlement_idempotency(list(reversed(items)))
    assert forward == backward
    assert render_report(forward) == render_report(backward)


def test_accepts_objects_and_generators():
    items = (SimpleNamespace(**sub(seq, debited=seq == 0)) for seq in range(3))
    report = verify_settlement_idempotency(items)
    assert report.passed and report.verdicts[0].replay_count == 2


def test_empty_log_passes():
    report = verify_settlement_idempotency([])
    assert report.passed and report.verdicts == ()
    assert report.to_dict()["settlement_count"] == 0


def test_render_report_pass_and_fail():
    passing = render_report(verify_settlement_idempotency([sub(0, debited=True), sub(1)]))
    assert "Result: PASS" in passing
    assert "Submissions: 2 (1 replays)" in passing
    assert "| kind |" not in passing
    assert passing.endswith("-- The Ormas team\n")

    failing = render_report(
        verify_settlement_idempotency([sub(0, debited=True), sub(1, debited=True)])
    )
    assert "Result: FAIL" in failing
    assert "| duplicate_debit | stl-1 | 0, 1 | 10.00 |" in failing
    assert failing.endswith("-- The Ormas team\n")


@pytest.mark.parametrize("submissions", [None, "abc", b"abc", {"seq": 0}, 42])
def test_rejects_non_iterable_input(submissions):
    with pytest.raises(TypeError):
        verify_settlement_idempotency(submissions)


@pytest.mark.parametrize("item", [None, "row", 7, 1.5])
def test_rejects_non_object_submission(item):
    with pytest.raises(TypeError, match="submission 0"):
        verify_settlement_idempotency([item])


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"seq": -1}, "seq"),
        ({"seq": True}, "seq"),
        ({"seq": 1.0}, "seq"),
        ({"settlement_id": ""}, "settlement_id"),
        ({"settlement_id": 5}, "settlement_id"),
        ({"kind": "refund"}, "kind"),
        ({"amount": 0}, "amount"),
        ({"amount": -3}, "amount"),
        ({"amount": True}, "amount"),
        ({"amount": "10"}, "amount"),
        ({"amount": math.nan}, "amount"),
        ({"amount": math.inf}, "amount"),
        ({"debited": 1}, "debited"),
        ({"debited": None}, "debited"),
    ],
)
def test_rejects_malformed_fields(overrides, message):
    item = {**sub(0), **overrides}
    with pytest.raises(ValueError, match=message):
        verify_settlement_idempotency([item])


@pytest.mark.parametrize("field", ["seq", "settlement_id", "kind", "amount", "debited"])
def test_rejects_missing_field(field):
    item = sub(0)
    del item[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        verify_settlement_idempotency([item])


def test_rejects_repeated_seq():
    with pytest.raises(ValueError, match="duplicate seq 3"):
        verify_settlement_idempotency([sub(3, debited=True), sub(3, settlement_id="other")])
