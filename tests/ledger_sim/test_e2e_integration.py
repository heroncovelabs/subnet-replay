"""End-to-end integration tests and package public export verification (P8-14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import subnet_replay.ledger_sim as ls


def _req(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = Request(f"{base_url}{path}", data=data, method=method, headers=hdrs)
    with urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_public_exports_all_present() -> None:
    required_symbols = [
        "Money",
        "CurrencyMismatchError",
        "EscrowState",
        "TERMINAL_STATES",
        "InvalidTransitionError",
        "can_transition",
        "require_transition",
        "IdempotencyConflictError",
        "IdempotencyRecord",
        "IdempotencyStore",
        "payload_digest",
        "UnbalancedJournalError",
        "InsufficientFundsError",
        "JournalEntry",
        "LedgerStore",
        "ManualClock",
        "SystemClock",
        "RetryPolicy",
        "next_retry_delay_s",
        "is_lease_expired",
        "sign_webhook",
        "verify_webhook",
        "EscrowRecord",
        "EscrowService",
        "ReconcileReport",
        "reconcile_database",
        "WebhookEvent",
        "WebhookQueue",
        "MetricsSnapshot",
        "compute_metrics",
        "create_wsgi_app",
        "start_http_server",
        "build_audit_bundle",
        "render_audit_json",
        "render_audit_markdown",
        "main",
    ]
    for name in required_symbols:
        assert hasattr(ls, name), f"Missing public export: {name}"


def test_e2e_http_webhooks_reconciler_audit_and_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e.db"
    clock = ls.ManualClock(1_700_000_000.0)
    secret = "whsec_e2e_secret"

    with ls.EscrowService(db_path, clock=clock) as svc:
        server, _, base_url = ls.start_http_server(
            svc, host="127.0.0.1", port=0, webhook_secret=secret
        )
        try:
            # 1. Credit buyer via HTTP
            amount_10 = ls.Money.from_usd("10.00").micros
            code, _ = _req(
                base_url,
                "POST",
                "/accounts/credit",
                {"account": "buyer:alpha", "amount_micros": amount_10},
                headers={"Idempotency-Key": "e2e-credit"},
            )
            assert code == 200

            # 2. Escrow 1: paid with known cost
            e1_amt = ls.Money.from_usd("3.00").micros
            code, _ = _req(
                base_url,
                "POST",
                "/escrows",
                {
                    "escrow_id": "e2e-1",
                    "buyer_account": "buyer:alpha",
                    "amount_micros": e1_amt,
                },
            )
            assert code == 201
            _req(
                base_url,
                "POST",
                "/escrows/e2e-1/lease",
                {"miner_account": "miner:one", "lease_ttl_s": 120.0},
            )
            clock.advance(15.0)
            _req(
                base_url,
                "POST",
                "/escrows/e2e-1/deliver",
                {"delivery_ref": "git://commit/111"},
            )
            _req(
                base_url,
                "POST",
                "/escrows/e2e-1/settle-paid",
                {"settled_cost_micros": ls.Money.from_usd("2.50").micros},
            )

            # 3. Escrow 2: leased and left to expire for reconciler
            e2_amt = ls.Money.from_usd("2.00").micros
            _req(
                base_url,
                "POST",
                "/escrows",
                {
                    "escrow_id": "e2e-2",
                    "buyer_account": "buyer:alpha",
                    "amount_micros": e2_amt,
                },
            )
            _req(
                base_url,
                "POST",
                "/escrows/e2e-2/lease",
                {"miner_account": "miner:two", "lease_ttl_s": 30.0},
            )

            # 4. Escrow 3: disputed and resolved paid with known cost
            e3_amt = ls.Money.from_usd("1.50").micros
            _req(
                base_url,
                "POST",
                "/escrows",
                {
                    "escrow_id": "e2e-3",
                    "buyer_account": "buyer:alpha",
                    "amount_micros": e3_amt,
                },
            )
            _req(
                base_url,
                "POST",
                "/escrows/e2e-3/lease",
                {"miner_account": "miner:three", "lease_ttl_s": 120.0},
            )
            _req(
                base_url,
                "POST",
                "/escrows/e2e-3/deliver",
                {"delivery_ref": "git://commit/333"},
            )
            _req(base_url, "POST", "/escrows/e2e-3/dispute", {"reason": "verify"})
            _req(
                base_url,
                "POST",
                "/escrows/e2e-3/resolve",
                {
                    "pay_miner": True,
                    "settled_cost_micros": ls.Money.from_usd("1.50").micros,
                },
            )
        finally:
            server.shutdown()
            server.server_close()

    # Advance past e2e-2 lease expiry and reconcile
    reconcile_time = 1_700_000_200.0
    report = ls.reconcile_database(db_path, now_s=reconcile_time)
    assert report.expired_leases_refunded == 1
    assert report.webhooks_enqueued == 1  # e2e-2 settled_refunded webhook
    assert report.invariants_ok is True

    # Deliver all queued webhooks and verify signatures
    with ls.EscrowService(db_path) as svc:
        queue = ls.WebhookQueue(svc.connection, secret=secret)
        verified_events: list[str] = []

        def receiver(
            ev: ls.WebhookEvent, headers: dict[str, str], payload: bytes
        ) -> bool:
            assert ls.verify_webhook(
                secret,
                headers["X-Ormas-Signature"],
                payload,
                now_s=reconcile_time + 5.0,
            )
            verified_events.append(f"{ev.escrow_id}:{ev.event_type}")
            return True

        delivered = queue.deliver_due(reconcile_time + 5.0, receiver)
        assert len(delivered) == 3
        assert all(ev.status == "delivered" for ev in delivered)
        assert set(verified_events) == {
            "e2e-1:escrow.settled_paid",
            "e2e-2:escrow.settled_refunded",
            "e2e-3:escrow.resolved_paid",
        }

    # Audit exporter & CLI verification
    bundle = ls.build_audit_bundle(db_path, now_s=reconcile_time + 10.0)
    assert bundle["invariants_ok"] is True
    assert bundle["metrics"]["paid_count"] == 2
    assert bundle["metrics"]["refunded_count"] == 1
    assert bundle["metrics"]["total_cost_micros"] == 4_000_000
    assert bundle["webhook_summary"]["delivered"] == 3

    md = ls.render_audit_markdown(bundle)
    assert "$4.000000" in md
    assert ls.main(["verify-invariants", "--db", str(db_path)]) == 0
