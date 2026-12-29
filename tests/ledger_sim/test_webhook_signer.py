import hashlib
import hmac
import re
from unittest import mock

import pytest

from subnet_replay.ledger_sim import webhook_signer
from subnet_replay.ledger_sim.webhook_signer import sign_webhook, verify_webhook

SECRET = "hunter2"
TS = 1_700_000_000
PAYLOAD = b'{"event":"settled","amount":42}'


def test_sign_is_canonical_and_matches_hmac():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert re.fullmatch(r"t=[0-9]+,v1=[0-9a-f]{64}", header)
    expected = hmac.new(
        SECRET.encode(), f"{TS}.".encode("ascii") + PAYLOAD, hashlib.sha256
    ).hexdigest()
    assert header == f"t={TS},v1={expected}"


def test_sign_is_deterministic_and_depends_on_inputs():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert header == sign_webhook(SECRET, TS, PAYLOAD)
    assert header != sign_webhook(SECRET, TS + 1, PAYLOAD)
    assert header != sign_webhook("other", TS, PAYLOAD)
    assert header != sign_webhook(SECRET, TS, PAYLOAD + b" ")


@pytest.mark.parametrize("ts", [-1, 10**18, True, 1.5, "1"])
def test_sign_rejects_bad_timestamp(ts):
    with pytest.raises((TypeError, ValueError)):
        sign_webhook(SECRET, ts, PAYLOAD)


def test_sign_rejects_empty_secret():
    with pytest.raises(ValueError):
        sign_webhook("", TS, PAYLOAD)


def test_verify_accepts_valid_signature():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 0.5)


def test_verify_uses_compare_digest():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    with mock.patch.object(
        webhook_signer.hmac, "compare_digest", wraps=hmac.compare_digest
    ) as spy:
        assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS)
    spy.assert_called_once()


def test_verify_rejects_tampered_payload():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert not verify_webhook(SECRET, header, PAYLOAD.replace(b"42", b"43"), now_s=TS)
    assert not verify_webhook(SECRET, header, b"", now_s=TS)


def test_verify_rejects_wrong_secret():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert not verify_webhook("hunter3", header, PAYLOAD, now_s=TS)


def test_verify_rejects_swapped_timestamp():
    sig = sign_webhook(SECRET, TS, PAYLOAD).split(",v1=")[1]
    assert not verify_webhook(SECRET, f"t={TS + 1},v1={sig}", PAYLOAD, now_s=TS)


def test_verify_tolerance_window_both_directions():
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 300)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS - 300)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 300.001)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS - 300.001)
    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 11, tolerance_s=10)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + 10, tolerance_s=10)


def _malformed_headers():
    good = sign_webhook(SECRET, TS, PAYLOAD)
    sig = good.split(",v1=")[1]
    return [
        "",
        "t=,v1=" + sig,
        f"t={TS},v1=",
        f"t={TS}",
        f"v1={sig}",
        f"t={TS},v1={sig[:-1]}",
        f"t={TS},v1={sig}0",
        f"t={TS},v1={sig.upper()}",
        f"t={TS},v1={sig[:-1]}g",
        f"t=0{TS},v1={sig}",
        f"t=-{TS},v1={sig}",
        f"t=+{TS},v1={sig}",
        f"t={TS}.0,v1={sig}",
        f"t={TS},v1={sig}\n",
        f" t={TS},v1={sig}",
        f"t={TS}, v1={sig}",
        f"t={TS},v1={sig},",
        f"t={TS},v1={sig},v0={sig}",
        f"v1={sig},t={TS}",
        f"t=١٢,v1={sig}",
        f"t={'9' * 400},v1={sig}",
        None,
        b"t=1,v1=" + sig.encode(),
    ]


@pytest.mark.parametrize("header", _malformed_headers())
def test_verify_rejects_malformed_headers(header):
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS) is False


@pytest.mark.parametrize("now_s", [float("nan"), float("inf"), True])
def test_verify_rejects_invalid_now(now_s):
    header = sign_webhook(SECRET, TS, PAYLOAD)
    with pytest.raises(ValueError):
        verify_webhook(SECRET, header, PAYLOAD, now_s=now_s)


@pytest.mark.parametrize("tolerance_s", [float("nan"), float("inf"), -1])
def test_verify_rejects_invalid_tolerance(tolerance_s):
    header = sign_webhook(SECRET, TS, PAYLOAD)
    with pytest.raises(ValueError):
        verify_webhook(SECRET, header, PAYLOAD, now_s=TS, tolerance_s=tolerance_s)
