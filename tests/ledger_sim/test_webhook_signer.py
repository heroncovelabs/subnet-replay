import hashlib
import hmac
import re

import pytest

from subnet_replay.ledger_sim import webhook_signer
from subnet_replay.ledger_sim.webhook_signer import sign_webhook, verify_webhook

SECRET = "hunter2"
PAYLOAD = b'{"event":"settled","amount":42}'
TS = 1_700_000_000


def test_sign_produces_canonical_header():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert re.fullmatch(r"t=1700000000,v1=[0-9a-f]{64}", header)
    expected = hmac.new(
        SECRET.encode(), b"1700000000." + PAYLOAD, hashlib.sha256
    ).hexdigest()
    assert header == f"t={TS},v1={expected}"


def test_sign_is_deterministic():
    assert sign_webhook(SECRET, TS, PAYLOAD) == sign_webhook(SECRET, TS, PAYLOAD)


@pytest.mark.parametrize("bad_ts", [1.5, "1700000000", True, None])
def test_sign_rejects_non_int_timestamp(bad_ts):
    with pytest.raises(TypeError):
        sign_webhook(SECRET, bad_ts, PAYLOAD)


def test_verify_accepts_valid_signature():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 10.5)


def test_verify_rejects_tampered_payload():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert not verify_webhook(SECRET, header, PAYLOAD + b" ", now_s=TS)


def test_verify_rejects_wrong_secret():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert not verify_webhook("not-" + SECRET, header, PAYLOAD, now_s=TS)


def test_verify_rejects_tampered_timestamp():
    sig = sign_webhook(SECRET, TS, PAYLOAD).split(",v1=")[1]
    assert not verify_webhook(SECRET, f"t={TS + 1},v1={sig}", PAYLOAD, now_s=TS)


def test_verify_tolerance_boundaries():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 300)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS - 300)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 300.001)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS - 300.001)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 61, tolerance_s=60)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 61, tolerance_s=61)


@pytest.mark.parametrize("now_s", [float("nan"), float("inf"), float("-inf")])
def test_verify_rejects_non_finite_now(now_s):
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=now_s)


def test_verify_rejects_nan_tolerance():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert not verify_webhook(
        SECRET, header, PAYLOAD, now_s=TS, tolerance_s=float("nan")
    )


def _malformed_headers():
    sig = sign_webhook(SECRET, TS, PAYLOAD).split(",v1=")[1]
    return [
        "",
        f"t={TS}",
        f"v1={sig}",
        f"t={TS},v1={sig}\n",
        f" t={TS},v1={sig}",
        f"t={TS},v1={sig} ",
        f"t={TS}, v1={sig}",
        f"v1={sig},t={TS}",
        f"t={TS},v1={sig},v0=abc",
        f"t=,v1={sig}",
        f"t=0{TS},v1={sig}",
        f"t=+{TS},v1={sig}",
        f"t=-0,v1={sig}",
        f"t={TS}.0,v1={sig}",
        f"t={TS},v1={sig[:-1]}",
        f"t={TS},v1={sig}0",
        f"t={TS},v1={sig.upper()}",
        f"t={TS},v1={'g' * 64}",
        f"t={TS},v1=",
        f"T={TS},v1={sig}",
        f"t={TS};v1={sig}",
        "t=١٢,v1=" + sig,
    ]


@pytest.mark.parametrize("header", _malformed_headers())
def test_verify_rejects_malformed_headers(header):
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS)


@pytest.mark.parametrize("header", [None, b"t=1,v1=00", 123])
def test_verify_rejects_non_str_header(header):
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS)


def test_verify_uses_compare_digest(monkeypatch):
    calls = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(webhook_signer.hmac, "compare_digest", spy)
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS)
    assert len(calls) == 1


def test_negative_and_zero_timestamps_round_trip():
    for ts in (0, -5):
        header = sign_webhook(SECRET, ts, PAYLOAD)
        assert verify_webhook(SECRET, header, PAYLOAD, now_s=ts)
