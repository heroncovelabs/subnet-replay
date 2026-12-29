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
from subnet_replay.ledger_sim.ledger_store import GENESIS_HASH, LedgerStore


def _populate(db_path, *, cost_known=True):
    service = EscrowService(db_path, clock=ManualClock(start_s=1_000.0))
    try:
        service.credit_account("alice", 5_000_000, "credit-alice")
        for escrow_id in ("e1", "e2"):
            service.create_and_fund(escrow_id, "alice", 2_000_000, f"fund-{escrow_id}")
            service.lease(escrow_id, "miner", 60, f"lease-{escrow_id}")
        service.deliver("e1", "ref-1", "deliver-e1", cost_micros=1_500_000, cost_known=True)
        service.settle_paid("e1", "settle-e1")
        if cost_known:
            service.deliver("e2", "ref-2", "deliver-e2", cost_micros=0, cost_known=True)
        else:
            service.deliver("e2", "ref-2", "deliver-e2")
        service.settle_refund("e2", "refund-e2")
    finally:
        service.close()


@pytest.fixture
def known_db(tmp_path):
    path = tmp_path / "known.db"
    _populate(path)
    return path


@pytest.fixture
def unknown_db(tmp_path):
    path = tmp_path / "unknown.db"
    _populate(path, cost_known=False)
    return path


def test_bundle_reads_balances_chain_and_metrics_from_db(known_db):
    bundle = build_audit_bundle(known_db, now_s=2_000.0)

    assert bundle["balances"] == {
        "alice": 3_000_000,
        "escrow:e1": 0,
        "escrow:e2": 0,
        "miner": 2_000_000,
        "system:mint": -5_000_000,
    }
    assert bundle["invariants_ok"] is True
    assert bundle["violations"] == []
    assert bundle["journal"] == {"entry_count": 10, "chain_ok": True, "chain_error": None}
    conn = sqlite3.connect(known_db)
    try:
        assert bundle["chain_head_hash"] == LedgerStore(conn).list_entries()[-1].entry_hash
    finally:
        conn.close()

    metrics = bundle["metrics"]
    assert metrics["total_escrows"] == 2
    assert metrics["paid_count"] == 1
    assert metrics["refunded_count"] == 1
    assert metrics["settled_paid_micros"] == 2_000_000
    assert metrics["total_cost_micros"] == 1_500_000
    assert metrics["avg_cost_per_paid_usd"] == 1.5
    assert metrics["acceptance_rate"] == 0.5


def test_bundle_detects_tampered_journal(known_db):
    conn = sqlite3.connect(known_db)
    conn.execute("UPDATE journal_entries SET delta_micros = 1 WHERE seq_id = 1")
    conn.commit()
    conn.close()

    bundle = build_audit_bundle(known_db, now_s=2_000.0)

    assert bundle["journal"]["chain_ok"] is False
    assert "seq_id 1" in bundle["journal"]["chain_error"]
    assert bundle["invariants_ok"] is False
    assert any(v.startswith("hash_chain:") for v in bundle["violations"])
    assert any(v.startswith("conservation:") for v in bundle["violations"])


def test_bundle_flags_funds_left_in_terminal_escrow(known_db):
    conn = sqlite3.connect(known_db)
    LedgerStore(conn).post_entries(
        "stray", [("system:mint", -7), ("escrow:e1", 7)], now_s=1_500.0
    )
    conn.commit()
    conn.close()

    bundle = build_audit_bundle(known_db, now_s=2_000.0)

    assert bundle["invariants_ok"] is False
    assert bundle["violations"] == [
        "escrow_hold: escrow:e1 holds 7 micros in terminal state 'settled_paid'"
    ]


def test_bundle_for_empty_journal_uses_genesis_head(tmp_path):
    path = tmp_path / "empty.db"
    EscrowService(path, clock=ManualClock(start_s=0.0)).close()

    bundle = build_audit_bundle(path, now_s=1.0)

    assert bundle["chain_head_hash"] == GENESIS_HASH
    assert bundle["balances"] == {}
    assert bundle["invariants_ok"] is True
    assert bundle["metrics"]["total_cost_micros"] == 0


def test_bundle_does_not_create_missing_database(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        build_audit_bundle(path, now_s=1.0)
    assert not path.exists()


@pytest.mark.parametrize("now_s", [float("nan"), float("inf"), True, "1.0", None])
def test_bundle_rejects_invalid_now(known_db, now_s):
    with pytest.raises(ValueError):
        build_audit_bundle(known_db, now_s=now_s)


def test_json_is_canonical_and_deterministic(known_db):
    bundle = build_audit_bundle(known_db, now_s=2_000.0)
    text = render_audit_json(bundle)

    assert text == render_audit_json(build_audit_bundle(known_db, now_s=2_000.0))
    assert text == json.dumps(bundle, sort_keys=True, separators=(",", ":"))
    reordered = dict(reversed(list(bundle.items())))
    assert render_audit_json(reordered) == text

    parsed = json.loads(text)
    assert parsed["chain_head_hash"] == bundle["chain_head_hash"]
    assert parsed["invariants_ok"] is True


def test_json_keeps_unknown_cost_as_null(unknown_db):
    parsed = json.loads(render_audit_json(build_audit_bundle(unknown_db, now_s=2_000.0)))
    assert parsed["metrics"]["total_cost_micros"] is None
    assert parsed["metrics"]["avg_cost_per_paid_usd"] is None


def test_markdown_renders_known_costs(known_db):
    text = render_audit_markdown(build_audit_bundle(known_db, now_s=2_000.0))

    assert "| Total cost | 1.500000 USD |" in text
    assert "| Avg cost per paid | 1.500000 USD |" in text
    assert "| system:mint | -5.000000 USD |" in text
    assert "Invariants OK: yes" in text
    assert build_audit_bundle(known_db, now_s=2_000.0)["chain_head_hash"] in text


def test_markdown_renders_unknown_cost_honestly(unknown_db):
    bundle = build_audit_bundle(unknown_db, now_s=2_000.0)
    assert bundle["metrics"]["total_cost_micros"] is None

    text = render_audit_markdown(bundle)

    assert "| Total cost | unknown |" in text
    assert "| Avg cost per paid | N/A |" in text
    assert "$0.00" not in text
    assert "| Total cost | 0" not in text
