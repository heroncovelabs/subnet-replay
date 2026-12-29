"""HMAC-SHA256 webhook signing and constant-time replay-window verification."""

from __future__ import annotations

import hashlib
import hmac
import math


def _to_secret_bytes(secret: str | bytes) -> bytes:
    if isinstance(secret, bytes):
        if not secret:
            raise ValueError("secret must be non-empty")
        return secret
    if isinstance(secret, str):
        if not secret:
            raise ValueError("secret must be non-empty")
        return secret.encode("utf-8")
    raise TypeError(f"secret must be str or bytes, got {type(secret).__name__}")


def sign_webhook(
    secret: str | bytes,
    timestamp_s: int | float,
    payload_bytes: bytes,
) -> str:
    """Sign payload_bytes at timestamp_s and return 't=<ts>,v1=<hex_hmac_sha256>'."""
    if isinstance(timestamp_s, bool) or not isinstance(timestamp_s, (int, float)):
        raise TypeError("timestamp_s must be int or float")
    if not math.isfinite(timestamp_s):
        raise ValueError("timestamp_s must be finite")
    if not isinstance(payload_bytes, (bytes, bytearray)):
        raise TypeError("payload_bytes must be bytes")

    secret_bytes = _to_secret_bytes(secret)
    ts_str = str(timestamp_s)
    signed_payload = f"{ts_str}.".encode("ascii") + bytes(payload_bytes)
    sig = hmac.new(secret_bytes, signed_payload, hashlib.sha256).hexdigest()
    return f"t={ts_str},v1={sig}"


def verify_webhook(
    secret: str | bytes,
    header: str,
    payload_bytes: bytes,
    *,
    now_s: float,
    tolerance_s: float = 300.0,
) -> bool:
    """Verify an HMAC-SHA256 signature header within the replay tolerance window."""
    if not isinstance(header, str) or not header.strip():
        return False
    if not isinstance(payload_bytes, (bytes, bytearray)):
        return False
    if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s):
        return False
    if (
        isinstance(tolerance_s, bool)
        or not isinstance(tolerance_s, (int, float))
        or not math.isfinite(tolerance_s)
        or tolerance_s < 0
    ):
        return False

    try:
        secret_bytes = _to_secret_bytes(secret)
    except (TypeError, ValueError):
        return False

    parts: dict[str, str] = {}
    for segment in header.split(","):
        if "=" not in segment:
            return False
        k, v = segment.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k or not v or k in parts:
            return False
        parts[k] = v

    ts_str = parts.get("t")
    provided_sig = parts.get("v1")
    if ts_str is None or provided_sig is None:
        return False

    try:
        ts_val = float(ts_str)
    except ValueError:
        return False
    if not math.isfinite(ts_val):
        return False

    if abs(float(now_s) - ts_val) > float(tolerance_s):
        return False

    signed_payload = f"{ts_str}.".encode("ascii") + bytes(payload_bytes)
    expected_sig = hmac.new(secret_bytes, signed_payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected_sig, provided_sig)
