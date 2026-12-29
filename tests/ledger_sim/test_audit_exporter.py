import json
import sqlite3

import pytest

from subnet_replay.ledger_sim.audit_exporter import (
    build_audit_bundle,
    render_audit_json,
    render_audit_markdown,
)
from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.ledger_store import GENESIS_HASH

NOW = 1_700_000_000.0
BUYER = "buyer:alice"
MINER = "miner:bob"


def _paid_escrow(service, escrow_id, amount, *, cost=None, cost_known=False):
    service.create_and_fund(escrow_id, BUYER, amount, f"fund-{escrow_id}")
    service.lease(escrow_id, MINER, 60.0, f"lease-{escrow_id}")
    service.deliver(
        escrow_id, f"ref-{escrow_id}", f"deliver-{escrow_id}", cost_micros=cost, cost_known=cost_known
    )
    service.settle_paid(escrow_id, f"settle-{escrow_id}")


@pytest.fixture
def make_db(tmp_path):
    def make(*, unknown_cost):
        path = tmp_path / "ledger.db"
        service = EscrowService(path, clock=ManualClock(NOW))
        try:
            service.credit_account(BUYER, 10_000_000, "credit-1")
            _paid_escrow(service, "e1", 2_000_000, cost=500_000, cost_known=True)
            if unknown_cost:
                _paid_escrow(service, "e2", 1_000_000)
            else:
                _paid_escrow(service, "e2", 1_000_000, cost=250_000, cost_known=True)
            service.create_and_fund("e3", BUYER, 3_000_000, "fund-e3")
            service.settle_refund("e3", "refund-e3")
            service.create_and_fund("e4", BUYER, 1_500_000, "fund-e4")
        finally:
            service.close()
        return path

    return make


def test_bundle_reads_balances_chain_and_metrics_from_db(make_db):
    path = make_db(unknown_cost=False)
    bundle = build_audit_bundle(path, now_s=NOW)

    assert bundle["invariants_ok"] is True
    assert bundle["violations"] == []
    assert bundle["chain_ok"] is True
    assert bundle["generated_at_s"] == NOW
    assert bundle["balances"] == {
        BUYER: 5_500_000,
        "escrow:e1": 0,
        "escrow:e2": 0,
        "escrow:e3": 0,
        "escrow:e4": 1_500_000,
        MINER: 3_000_000,
        "system:mint": -10_000_000,
    }
    assert bundle["balances_sum_micros"] == 0

    conn = sqlite3.connect(path)
    head, count = conn.execute(
        "SELECT entry_hash, (SELECT COUNT(*) FROM ledger_entries)"
        " FROM ledger_entries ORDER BY seq_id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    assert bundle["chain_head_hash"] == head
    assert bundle["entry_count"] == count

    metrics = bundle["metrics"]
    assert metrics["total_escrows"] == 4
    assert metrics["paid_count"] == 2
    assert metrics["refunded_count"] == 1
    assert metrics["active_count"] == 1
    assert metrics["settled_paid_micros"] == 3_000_000
    assert metrics["refunded_micros"] == 3_000_000
    # e3 and e4 never had a delivery, so their cost is unknown.
    assert metrics["unknown_cost_count"] == 2
    assert metrics["total_cost_micros"] is None
    assert metrics["avg_cost_per_paid_usd"] is None


def test_bundle_does_not_modify_database(make_db):
    path = make_db(unknown_cost=False)
    before = path.read_bytes()
    build_audit_bundle(path, now_s=NOW)
    assert path.read_bytes() == before


def test_bundle_for_empty_ledger_uses_genesis_hash(tmp_path):
    path = tmp_path / "empty.db"
    EscrowService(path, clock=ManualClock(NOW)).close()
    bundle = build_audit_bundle(path, now_s=NOW)
    assert bundle["chain_head_hash"] == GENESIS_HASH
    assert bundle["balances"] == {}
    assert bundle["invariants_ok"] is True
    assert bundle["metrics"]["total_cost_micros"] == 0


def test_tampered_journal_breaks_chain_and_invariants(make_db):
    path = make_db(unknown_cost=False)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE ledger_entries SET memo = 'edited' WHERE seq_id = 1")
    conn.commit()
    conn.close()

    bundle = build_audit_bundle(path, now_s=NOW)
    assert bundle["chain_ok"] is False
    assert bundle["invariants_ok"] is False
    assert any("hash chain" in violation for violation in bundle["violations"])


def test_mismatched_escrow_hold_is_a_violation(make_db):
    path = make_db(unknown_cost=False)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE escrows SET state = 'settled_paid' WHERE escrow_id = 'e4'")
    conn.commit()
    conn.close()

    bundle = build_audit_bundle(path, now_s=NOW)
    assert bundle["chain_ok"] is True
    assert bundle["invariants_ok"] is False
    assert any("'e4'" in violation for violation in bundle["violations"])


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        build_audit_bundle(path, now_s=NOW)
    assert not path.exists()


@pytest.mark.parametrize("now_s", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_now_is_rejected(make_db, now_s):
    with pytest.raises(ValueError):
        build_audit_bundle(make_db(unknown_cost=False), now_s=now_s)


@pytest.mark.parametrize("now_s", [True, "1", None])
def test_non_numeric_now_is_rejected(make_db, now_s):
    with pytest.raises(TypeError):
        build_audit_bundle(make_db(unknown_cost=False), now_s=now_s)


def test_json_is_canonical_and_deterministic(make_db):
    path = make_db(unknown_cost=True)
    bundle = build_audit_bundle(path, now_s=NOW)
    text = render_audit_json(bundle)

    assert text == render_audit_json(build_audit_bundle(path, now_s=NOW))
    assert text == json.dumps(bundle, sort_keys=True, separators=(",", ":"))
    reordered = dict(reversed(list(bundle.items())))
    assert render_audit_json(reordered) == text

    decoded = json.loads(text)
    assert decoded["chain_head_hash"] == bundle["chain_head_hash"]
    assert decoded["invariants_ok"] is True
    assert decoded["metrics"]["total_cost_micros"] is None


@pytest.mark.parametrize("field", ["invariants_ok", "chain_ok", "chain_head_hash", "balances", "metrics"])
def test_renderers_require_contract_fields(make_db, field):
    bundle = build_audit_bundle(make_db(unknown_cost=False), now_s=NOW)
    del bundle[field]
    with pytest.raises(ValueError, match=field):
        render_audit_json(bundle)
    with pytest.raises(ValueError, match=field):
        render_audit_markdown(bundle)


def test_markdown_renders_unknown_cost_honestly(make_db):
    bundle = build_audit_bundle(make_db(unknown_cost=True), now_s=NOW)
    text = render_audit_markdown(bundle)

    assert "| Total cost | unknown |" in text
    assert "| Avg cost per paid escrow | N/A |" in text
    assert "$0.00" not in text
    assert bundle["chain_head_hash"] in text
    assert "Invariants OK: yes" in text
    assert "| buyer:alice | 5.500000 USD |" in text
    assert "| escrow:e1 | 0.000000 USD |" in text


def test_markdown_renders_known_costs_as_dollars():
    bundle = {
        "invariants_ok": False,
        "violations": ["ledger balances sum to 1 micros, expected 0"],
        "chain_ok": True,
        "chain_head_hash": GENESIS_HASH,
        "balances": {"odd|name": 1},
        "metrics": {
            "total_escrows": 2,
            "paid_count": 2,
            "refunded_count": 0,
            "disputed_count": 0,
            "active_count": 0,
            "settled_paid_micros": 3_000_000,
            "refunded_micros": 0,
            "known_cost_count": 2,
            "unknown_cost_count": 0,
            "total_cost_micros": 750_000,
            "avg_cost_per_paid_usd": 0.375,
            "acceptance_rate": 1.0,
        },
    }
    text = render_audit_markdown(bundle)
    assert "| Total cost | 0.750000 USD |" in text
    assert "| Avg cost per paid escrow | 0.375000 USD |" in text
    assert "| Acceptance rate | 100.00% |" in text
    assert "Invariants OK: no" in text
    assert "- ledger balances sum to 1 micros, expected 0" in text
    assert "| odd\\|name | 0.000001 USD |" in text
