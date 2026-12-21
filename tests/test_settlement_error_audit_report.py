import dataclasses
import random
from types import SimpleNamespace

import pytest

from subnet_replay.settlement_error_audit_report import (
    MinerSettlementAudit,
    SettlementErrorAudit,
    auditSettlementErrors,
    renderSettlementErrorAudit,
)


def _receipt(receipt_id, miner_uid, outcome):
    return {"receipt_id": receipt_id, "miner_uid": miner_uid, "outcome": outcome}


def _mixed_receipts():
    return [
        _receipt("r1", 7, "delivered"),
        _receipt("r2", 7, "delivered"),
        _receipt("r3", 7, "gateway_error"),
        _receipt("r4", 7, "store_error"),
        _receipt("r5", 3, "delivered"),
        _receipt("r6", 3, "miner_miss"),
        _receipt("r7", 3, "gateway_error"),
        _receipt("r8", 9, "store_error"),
    ]


def test_settlement_errors_do_not_count_against_miner():
    audit = auditSettlementErrors(_mixed_receipts())
    miner = {m.miner_uid: m for m in audit.miners}[7]
    assert (miner.total, miner.delivered, miner.miner_misses) == (4, 2, 0)
    assert (miner.gateway_errors, miner.store_errors, miner.settlement_errors) == (1, 1, 2)
    assert miner.raw_reliability == 0.5
    assert miner.adjusted_reliability == 1.0


def test_miner_misses_still_count():
    miner = {m.miner_uid: m for m in auditSettlementErrors(_mixed_receipts()).miners}[3]
    assert miner.raw_reliability == pytest.approx(1 / 3)
    assert miner.adjusted_reliability == 0.5


def test_only_settlement_errors_gives_no_adjusted_reliability():
    miner = {m.miner_uid: m for m in auditSettlementErrors(_mixed_receipts()).miners}[9]
    assert miner.raw_reliability == 0.0
    assert miner.adjusted_reliability is None


def test_miners_sorted_and_totals():
    audit = auditSettlementErrors(_mixed_receipts())
    assert [m.miner_uid for m in audit.miners] == [3, 7, 9]
    assert audit.total == 8
    assert audit.miner_misses == 1
    assert (audit.gateway_errors, audit.store_errors, audit.settlement_errors) == (2, 2, 4)


def test_result_is_independent_of_input_order():
    receipts = _mixed_receipts()
    expected = auditSettlementErrors(receipts)
    rng = random.Random(76)
    for _ in range(10):
        shuffled = receipts[:]
        rng.shuffle(shuffled)
        assert auditSettlementErrors(shuffled) == expected


def test_empty_input():
    audit = auditSettlementErrors([])
    assert audit == SettlementErrorAudit(miners=())
    assert audit.to_dict() == {
        "total": 0,
        "miner_misses": 0,
        "gateway_errors": 0,
        "store_errors": 0,
        "settlement_errors": 0,
        "miners": [],
    }


def test_accepts_objects_and_generators():
    receipts = (SimpleNamespace(**r) for r in _mixed_receipts())
    assert auditSettlementErrors(receipts) == auditSettlementErrors(_mixed_receipts())


def test_to_dict_key_order_and_values():
    audit = auditSettlementErrors([_receipt("a", 1, "delivered"), _receipt("b", 1, "store_error")])
    assert audit.to_dict()["miners"] == [
        {
            "miner_uid": 1,
            "total": 2,
            "delivered": 1,
            "miner_misses": 0,
            "gateway_errors": 0,
            "store_errors": 1,
            "settlement_errors": 1,
            "raw_reliability": 0.5,
            "adjusted_reliability": 1.0,
        }
    ]
    assert list(audit.to_dict()) == [
        "total",
        "miner_misses",
        "gateway_errors",
        "store_errors",
        "settlement_errors",
        "miners",
    ]


def test_results_are_frozen():
    miner = auditSettlementErrors(_mixed_receipts()).miners[0]
    assert isinstance(miner, MinerSettlementAudit)
    with pytest.raises(dataclasses.FrozenInstanceError):
        miner.delivered = 99


def test_render_markdown_report():
    text = renderSettlementErrorAudit(auditSettlementErrors(_mixed_receipts()))
    lines = text.splitlines()
    assert lines[0] == "# Settlement-error audit"
    assert "Receipts: 8; miner misses: 1; settlement errors: 4 (gateway 2, store 2)." in lines
    assert "| 3 | 3 | 1 | 1 | 1 | 0 | 0.3333 | 0.5000 |" in lines
    assert "| 7 | 4 | 2 | 0 | 1 | 1 | 0.5000 | 1.0000 |" in lines
    assert "| 9 | 1 | 0 | 0 | 0 | 1 | 0.0000 | n/a |" in lines
    assert lines[-1] == "— The Ormas team"
    assert text == renderSettlementErrorAudit(auditSettlementErrors(_mixed_receipts()))


def test_render_rejects_non_audit():
    with pytest.raises(TypeError):
        renderSettlementErrorAudit({"miners": []})


@pytest.mark.parametrize("receipts", [None, "abc", b"abc", {"receipt_id": "r1"}, 42])
def test_rejects_non_iterable_input(receipts):
    with pytest.raises(TypeError):
        auditSettlementErrors(receipts)


@pytest.mark.parametrize("receipt", [None, "r1", 5, 1.5])
def test_rejects_non_mapping_receipt(receipt):
    with pytest.raises(TypeError):
        auditSettlementErrors([receipt])


@pytest.mark.parametrize(
    "receipt, message",
    [
        ({"miner_uid": 1, "outcome": "delivered"}, "receipt_id"),
        ({"receipt_id": "r1", "outcome": "delivered"}, "miner_uid"),
        ({"receipt_id": "r1", "miner_uid": 1}, "outcome"),
        (_receipt("", 1, "delivered"), "receipt_id"),
        (_receipt(7, 1, "delivered"), "receipt_id"),
        (_receipt("r1", -1, "delivered"), "miner_uid"),
        (_receipt("r1", True, "delivered"), "miner_uid"),
        (_receipt("r1", 1.0, "delivered"), "miner_uid"),
        (_receipt("r1", 1, "timeout"), "outcome"),
        (_receipt("r1", 1, None), "outcome"),
        (_receipt("r1", 1, ["delivered"]), "outcome"),
    ],
)
def test_rejects_malformed_receipt(receipt, message):
    with pytest.raises(ValueError, match=message):
        auditSettlementErrors([receipt])


def test_rejects_duplicate_receipt_id():
    receipts = [_receipt("r1", 1, "delivered"), _receipt("r1", 2, "miner_miss")]
    with pytest.raises(ValueError, match="duplicate receipt_id 'r1'"):
        auditSettlementErrors(receipts)
