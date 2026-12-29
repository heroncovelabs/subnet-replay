"""Unit tests for HMAC-SHA256 webhook signing and replay verification (P8-06)."""

from __future__ import annotations

import hashlib
import hmac
import pytest

from subnet_replay.ledger_sim.webhook_signer import sign_webhook, verify_webhook


def test_sign_and_verify_webhook_exact_format() -> None:
    secret = "whsec_super_secret"
    ts = 1_700_000_123
    payload = b'{"escrow_id":"e1","state":"settled_paid"}'

    header = sign_webhook(secret, ts, payload)
    expected_sig = hmac.new(
        secret.encode("utf-8"),
        f"{ts}.".encode("ascii") + payload,
        hashlib.sha256,
    ).hexdigest()
    assert header == f"t={ts},v1={expected_sig}"

    assert verify_webhook(secret, header, payload, now_s=ts, tolerance_s=300.0) is True
    assert (
        verify_webhook(secret, header, payload, now_s=ts + 300.0, tolerance_s=300.0)
        is True
    )
    assert (
        verify_webhook(secret, header, payload, now_s=ts - 300.0, tolerance_s=300.0)
        is True
    )


def test_verify_webhook_rejects_replay_tamper_wrong_secret_and_malformed() -> None:
    secret = "whsec_1"
    ts = 1_700_000_000
    payload = b'{"amount":100}'
    header = sign_webhook(secret, ts, payload)

    # Expired replay (outside tolerance)
    assert (
        verify_webhook(secret, header, payload, now_s=ts + 300.1, tolerance_s=300.0)
        is False
    )
    assert (
        verify_webhook(secret, header, payload, now_s=ts - 300.1, tolerance_s=300.0)
        is False
    )
    # Wrong secret
    assert verify_webhook("whsec_wrong", header, payload, now_s=ts) is False
    # Tampered body
    assert verify_webhook(secret, header, b'{"amount":101}', now_s=ts) is False
    # Malformed headers
    assert verify_webhook(secret, "", payload, now_s=ts) is False
    assert verify_webhook(secret, "t=1700000000", payload, now_s=ts) is False
    assert verify_webhook(secret, "v1=deadbeef", payload, now_s=ts) is False
    assert verify_webhook(secret, "t=abc,v1=deadbeef", payload, now_s=ts) is False
    assert verify_webhook(secret, f"{header},v1=dup", payload, now_s=ts) is False

    with pytest.raises(ValueError):
        sign_webhook("", ts, payload)
