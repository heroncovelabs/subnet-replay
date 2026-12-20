import json

import pytest

from subnet_replay.gamma_funded_replay_receipt_exporter import (
    ReplayReceipt,
    build_receipt_bundle,
    export_receipt_json,
)

DIGEST_A = "ABCDEF0123456789" + "ff" * 24
DIGEST_B = "0123456789abcdef" + "00" * 24
DIGEST_C = "FEDCBA9876543210" + "aa" * 24


def _receipts():
    return [
        ReplayReceipt("r-003", "job-c", 0.105, False, DIGEST_C),
        ReplayReceipt("r-001", "job-a", 1.25, True, DIGEST_A),
        ReplayReceipt("r-002", "job-b", 2.333, True, DIGEST_B),
    ]


def test_bundle_totals_and_counts():
    bundle = build_receipt_bundle(_receipts())
    assert bundle["bundle_version"] == 1
    assert bundle["total_gamma"] == 3.69
    assert bundle["accepted_count"] == 2
    assert bundle["rejected_count"] == 1


def test_receipts_sorted_by_receipt_id():
    bundle = build_receipt_bundle(_receipts())
    assert [r["receipt_id"] for r in bundle["receipts"]] == ["r-001", "r-002", "r-003"]
    assert bundle["receipts"][0] == {
        "receipt_id": "r-001",
        "job_id": "job-a",
        "gamma_charged": 1.25,
        "accepted": True,
        "digest": "abcdef0123456789",
    }


def test_digest_prefixes_are_16_lowercase_chars():
    bundle = build_receipt_bundle(_receipts())
    digests = [r["digest"] for r in bundle["receipts"]]
    assert digests == ["abcdef0123456789", "0123456789abcdef", "fedcba9876543210"]
    assert all(len(d) == 16 and d == d.lower() for d in digests)


def test_empty_bundle():
    bundle = build_receipt_bundle([])
    assert bundle["total_gamma"] == 0.0
    assert bundle["accepted_count"] == 0
    assert bundle["rejected_count"] == 0
    assert bundle["receipts"] == []


def test_export_is_canonical_and_order_independent():
    out = export_receipt_json(_receipts())
    assert out == export_receipt_json(list(reversed(_receipts())))
    assert " " not in out
    assert out.startswith('{"accepted_count":2,"bundle_version":1,')
    assert out == json.dumps(json.loads(out), sort_keys=True, separators=(",", ":"))
    assert json.loads(out) == build_receipt_bundle(_receipts())


def test_negative_charge_raises():
    with pytest.raises(ValueError, match="negative"):
        build_receipt_bundle([ReplayReceipt("r-001", "job-a", -0.01, True, DIGEST_A)])


def test_duplicate_receipt_id_raises():
    receipts = _receipts() + [ReplayReceipt("r-002", "job-d", 1.0, False, DIGEST_B)]
    with pytest.raises(ValueError, match="duplicate"):
        build_receipt_bundle(receipts)
    with pytest.raises(ValueError, match="duplicate"):
        export_receipt_json(receipts)


def test_short_digest_raises():
    with pytest.raises(ValueError):
        build_receipt_bundle([ReplayReceipt("r-001", "job-a", 1.0, True, "abc")])
