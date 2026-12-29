"""Unit tests for pure-stdlib WSGI/HTTP JSON API (P8-11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.http_api import create_wsgi_app, start_http_server


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = (
        json.dumps(payload).encode("utf-8") if payload is not None else None
    )
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = Request(f"{base_url}{path}", data=data, method=method, headers=req_headers)
    try:
        with urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_http_api_full_lifecycle_idempotency_and_status_codes(tmp_path: Path) -> None:
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(tmp_path / "api.db", clock=clock) as svc:
        server, thread, base_url = start_http_server(
            svc, host="127.0.0.1", port=0, webhook_secret="whsec_api"
        )
        try:
            assert thread.is_alive()
            assert create_wsgi_app(svc) is not None

            code, body = _http_json(base_url, "GET", "/health")
            assert code == 200
            assert body == {"status": "ok"}

            # Credit buyer with Idempotency-Key replay + conflict check
            code, body = _http_json(
                base_url,
                "POST",
                "/accounts/credit",
                {"account": "buyer:1", "amount_micros": 5_000_000},
                headers={"Idempotency-Key": "credit-k1"},
            )
            assert code == 200
            assert body["balance_micros"] == 5_000_000

            code, replay_body = _http_json(
                base_url,
                "POST",
                "/accounts/credit",
                {"account": "buyer:1", "amount_micros": 5_000_000},
                headers={"Idempotency-Key": "credit-k1"},
            )
            assert code == 200
            assert replay_body == body

            code, _ = _http_json(
                base_url,
                "POST",
                "/accounts/credit",
                {"account": "buyer:1", "amount_micros": 9_999_999},
                headers={"Idempotency-Key": "credit-k1"},
            )
            assert code == 409

            # Create & fund escrow
            code, esc = _http_json(
                base_url,
                "POST",
                "/escrows",
                {
                    "escrow_id": "e1",
                    "buyer_account": "buyer:1",
                    "amount_micros": 2_000_000,
                },
                headers={"Idempotency-Key": "create-e1"},
            )
            assert code == 201
            assert esc["state"] == "funded"

            # Lease -> deliver -> settle-paid
            code, esc = _http_json(
                base_url,
                "POST",
                "/escrows/e1/lease",
                {"miner_account": "miner:1", "lease_ttl_s": 120.0},
            )
            assert code == 200 and esc["state"] == "leased"

            code, esc = _http_json(
                base_url,
                "POST",
                "/escrows/e1/deliver",
                {"delivery_ref": "artifact://1"},
            )
            assert code == 200 and esc["state"] == "delivered"

            code, esc = _http_json(
                base_url,
                "POST",
                "/escrows/e1/settle-paid",
                {"settled_cost_micros": 1_500_000},
            )
            assert code == 200 and esc["state"] == "settled_paid"

            # Duplicate settlement -> 409
            code, _ = _http_json(base_url, "POST", "/escrows/e1/settle-paid", {})
            assert code == 409

            # Dispute + resolve flow on e2
            code, _ = _http_json(
                base_url,
                "POST",
                "/escrows",
                {
                    "escrow_id": "e2",
                    "buyer_account": "buyer:1",
                    "amount_micros": 1_000_000,
                },
            )
            assert code == 201
            _http_json(base_url, "POST", "/escrows/e2/lease", {"miner_account": "miner:2"})
            _http_json(base_url, "POST", "/escrows/e2/deliver", {"delivery_ref": "art-2"})
            code, esc2 = _http_json(base_url, "POST", "/escrows/e2/dispute", {"reason": "bad"})
            assert code == 200 and esc2["state"] == "disputed"
            code, esc2 = _http_json(
                base_url, "POST", "/escrows/e2/resolve", {"pay_miner": False}
            )
            assert code == 200 and esc2["state"] == "resolved_refunded"

            # Refund directly from funded on e3
            _http_json(
                base_url,
                "POST",
                "/escrows",
                {
                    "escrow_id": "e3",
                    "buyer_account": "buyer:1",
                    "amount_micros": 500_000,
                },
            )
            code, esc3 = _http_json(base_url, "POST", "/escrows/e3/settle-refund", {})
            assert code == 200 and esc3["state"] == "settled_refunded"

            # GET escrow, GET balance, GET audit
            code, fetched = _http_json(base_url, "GET", "/escrows/e1")
            assert code == 200 and fetched["escrow_id"] == "e1"

            code, bal = _http_json(base_url, "GET", "/balances/miner%3A1")
            assert code == 200 and bal["balance_micros"] == 2_000_000

            code, audit = _http_json(base_url, "GET", "/audit")
            assert code == 200
            assert audit["invariants_ok"] is True
            assert audit["metrics"]["paid_count"] == 1
            assert audit["metrics"]["refunded_count"] == 2

            # 404 & 400 checks
            code, _ = _http_json(base_url, "GET", "/escrows/missing")
            assert code == 404
            code, _ = _http_json(base_url, "GET", "/unknown-route")
            assert code == 404
            code, _ = _http_json(base_url, "POST", "/accounts/credit", {"account": "buyer:1"})
            assert code == 400
        finally:
            server.shutdown()
            server.server_close()
