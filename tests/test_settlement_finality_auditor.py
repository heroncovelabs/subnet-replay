import dataclasses
import math
import random
from types import SimpleNamespace

import pytest

from subnet_replay.settlement_finality_auditor import FinalityFinding, auditSettlementFinality


def _entry(seq, settlement_id, status, amount=10):
    return {"seq": seq, "settlement_id": settlement_id, "status": status, "amount": amount}


def _mixed_log():
    return [
        _entry(0, "s1", "pending", 5),
        _entry(1, "s1", "final", 5),
        _entry(2, "s2", "pending", 3),
        _entry(3, "s2", "pending", 4.5),
        _entry(6, "s3", "pending", 8),
        _entry(7, "s3", "final", 8),
        _entry(8, "s3", "final", 8),
        _entry(9, "s3", "final", 2),
    ]


def test_clean_log_has_no_findings():
    log = [
        _entry(10, "a", "pending"),
        _entry(11, "a", "final"),
        _entry(12, "b", "pending"),
        _entry(13, "b", "pending"),
        _entry(14, "b", "final"),
    ]
    assert auditSettlementFinality(log) == ()


def test_empty_and_single_entry_logs():
    assert auditSettlementFinality([]) == ()
    assert auditSettlementFinality([_entry(0, "a", "final")]) == ()


def test_final_without_pending_is_not_a_finding():
    assert auditSettlementFinality([_entry(0, "a", "final"), _entry(1, "b", "final")]) == ()


def test_reports_all_finding_kinds_in_seq_order():
    findings = auditSettlementFinality(_mixed_log())
    assert findings == (
        FinalityFinding("orphaned_balance", "s2", 2, 3, 2, 7.5),
        FinalityFinding("finality_gap", None, 4, 5, 2, None),
        FinalityFinding("duplicate_settlement", "s3", 7, 9, 3, 10.0),
    )


def test_gap_bounds_are_inclusive_missing_run():
    findings = auditSettlementFinality(
        [_entry(5, "a", "final"), _entry(6, "b", "final"), _entry(8, "c", "final"), _entry(20, "d", "final")]
    )
    assert findings == (
        FinalityFinding("finality_gap", None, 7, 7, 1, None),
        FinalityFinding("finality_gap", None, 9, 19, 11, None),
    )


def test_stream_may_start_at_any_seq():
    assert auditSettlementFinality([_entry(1000, "a", "final"), _entry(1001, "b", "final")]) == ()


def test_duplicate_amount_sums_only_redundant_finals():
    findings = auditSettlementFinality(
        [_entry(0, "a", "final", 4), _entry(1, "a", "final", 4), _entry(2, "a", "final", 1)]
    )
    assert findings == (FinalityFinding("duplicate_settlement", "a", 0, 2, 3, 5.0),)


def test_finalized_settlement_with_duplicate_is_not_orphaned():
    findings = auditSettlementFinality(
        [_entry(0, "a", "pending"), _entry(1, "a", "final"), _entry(2, "a", "final")]
    )
    assert [f.kind for f in findings] == ["duplicate_settlement"]


def test_findings_interleave_by_first_seq_not_by_kind_or_id():
    findings = auditSettlementFinality([_entry(0, "z", "pending"), _entry(2, "y", "pending")])
    assert findings == (
        FinalityFinding("orphaned_balance", "z", 0, 0, 1, 10.0),
        FinalityFinding("finality_gap", None, 1, 1, 1, None),
        FinalityFinding("orphaned_balance", "y", 2, 2, 1, 10.0),
    )


def test_result_is_independent_of_input_order():
    log = _mixed_log()
    expected = auditSettlementFinality(log)
    rng = random.Random(1234)
    for _ in range(20):
        shuffled = list(log)
        rng.shuffle(shuffled)
        assert auditSettlementFinality(shuffled) == expected


def test_accepts_objects_and_generators():
    objects = [SimpleNamespace(**entry) for entry in _mixed_log()]
    assert auditSettlementFinality(iter(objects)) == auditSettlementFinality(_mixed_log())


def test_amount_sum_is_exact_for_floats():
    log = [_entry(i, "a", "pending", 0.1) for i in range(10)]
    (finding,) = auditSettlementFinality(log)
    assert finding.amount == 1.0


def test_finding_is_frozen_and_serializes_with_fixed_key_order():
    finding = auditSettlementFinality([_entry(0, "a", "pending", 3)])[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.count = 2
    assert list(finding.to_dict().items()) == [
        ("kind", "orphaned_balance"),
        ("settlement_id", "a"),
        ("first_seq", 0),
        ("last_seq", 0),
        ("count", 1),
        ("amount", 3.0),
    ]


@pytest.mark.parametrize("entries", [None, "log", b"log", {"seq": 0}, 42])
def test_rejects_non_iterable_entries(entries):
    with pytest.raises(TypeError):
        auditSettlementFinality(entries)


@pytest.mark.parametrize("entry", [None, "x", 3, 1.5])
def test_rejects_non_mapping_entry(entry):
    with pytest.raises(TypeError, match="entry 0"):
        auditSettlementFinality([entry])


@pytest.mark.parametrize("field", ["seq", "settlement_id", "status", "amount"])
def test_rejects_missing_field(field):
    entry = _entry(0, "a", "final")
    del entry[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        auditSettlementFinality([entry])


@pytest.mark.parametrize(
    "overrides",
    [
        {"seq": -1},
        {"seq": 1.0},
        {"seq": True},
        {"seq": "1"},
        {"settlement_id": ""},
        {"settlement_id": 7},
        {"status": "settled"},
        {"status": None},
        {"amount": -1},
        {"amount": math.nan},
        {"amount": math.inf},
        {"amount": False},
        {"amount": "5"},
    ],
)
def test_rejects_malformed_fields(overrides):
    entry = {**_entry(0, "a", "final"), **overrides}
    with pytest.raises(ValueError, match="entry 0"):
        auditSettlementFinality([entry])


def test_rejects_repeated_seq():
    with pytest.raises(ValueError, match="duplicate seq 3"):
        auditSettlementFinality([_entry(3, "a", "pending"), _entry(3, "b", "final")])
