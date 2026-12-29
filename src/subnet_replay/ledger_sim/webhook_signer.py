"""HMAC-SHA256 webhook signing and verification (pure stdlib).

Header format: ``t=<int>,v1=<64-char lowercase hex>`` where the signature is
``HMAC-SHA256(secret, f"{timestamp_s}." + payload_bytes)``.
"""

from __future__ import annotations

import hashlib
import hmac
import re

__all__ = ["sign_webhook", "verify_webhook"]

_HEADER_RE = re.compile(r"t=(0|-?[1-9][0-9]*),v1=([0-9a-f]{64})")


def _signature(secret: str, timestamp_s: int, payload_bytes: bytes) -> str:
    message = f"{timestamp_s}.".encode("ascii") + payload_bytes
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def sign_webhook(secret: str, timestamp_s: int, payload_bytes: bytes) -> str:
    """Return the canonical ``t=<ts>,v1=<hex>`` signature header."""
    if isinstance(timestamp_s, bool) or not isinstance(timestamp_s, int):
        raise TypeError("timestamp_s must be an int")
    return f"t={timestamp_s},v1={_signature(secret, timestamp_s, payload_bytes)}"


def verify_webhook(
    secret: str,
    header: str,
    payload_bytes: bytes,
    *,
    now_s: float,
    tolerance_s: float = 300.0,
) -> bool:
    """Return True only for a well-formed, authentic header within tolerance."""
    if not isinstance(header, str):
        return False
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return False
    timestamp_s = int(match.group(1))
    # Written as ``not <=`` so NaN values for now_s/tolerance_s are rejected.
    if not abs(now_s - timestamp_s) <= tolerance_s:
        return False
    expected = _signature(secret, timestamp_s, payload_bytes)
    return hmac.compare_digest(expected, match.group(2))
