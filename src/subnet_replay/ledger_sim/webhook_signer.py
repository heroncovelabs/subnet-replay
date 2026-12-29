"""HMAC-SHA256 webhook signing and verification (pure stdlib).

Header format: ``t=<timestamp_s>,v1=<hex_hmac_sha256>`` where the MAC is
computed over ``f"{timestamp_s}.".encode("ascii") + payload_bytes``.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re

# Canonical form only: no sign, no leading zeros, lowercase hex, nothing extra.
# The timestamp is capped at 18 digits so float arithmetic cannot overflow.
_HEADER_RE = re.compile(r"t=(0|[1-9][0-9]{0,17}),v1=([0-9a-f]{64})")


def _signature(secret: str, timestamp_s: int, payload_bytes: bytes) -> str:
    message = f"{timestamp_s}.".encode("ascii") + payload_bytes
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def sign_webhook(secret: str, timestamp_s: int, payload_bytes: bytes) -> str:
    """Return the ``t=<ts>,v1=<hex>`` signature header for ``payload_bytes``."""
    if not isinstance(secret, str) or not secret:
        raise ValueError("secret must be a non-empty string")
    if isinstance(timestamp_s, bool) or not isinstance(timestamp_s, int):
        raise TypeError("timestamp_s must be an int")
    if not 0 <= timestamp_s < 10**18:
        raise ValueError("timestamp_s must be in [0, 10**18)")
    if not isinstance(payload_bytes, (bytes, bytearray)):
        raise TypeError("payload_bytes must be bytes")
    return f"t={timestamp_s},v1={_signature(secret, timestamp_s, bytes(payload_bytes))}"


def verify_webhook(
    secret: str,
    header: str,
    payload_bytes: bytes,
    *,
    now_s: float,
    tolerance_s: float = 300.0,
) -> bool:
    """Return True only if ``header`` is a valid, fresh signature of ``payload_bytes``.

    Malformed headers, wrong signatures and timestamps more than
    ``tolerance_s`` away from ``now_s`` (in either direction) are rejected.
    """
    if not isinstance(secret, str) or not secret:
        raise ValueError("secret must be a non-empty string")
    if not isinstance(payload_bytes, (bytes, bytearray)):
        raise TypeError("payload_bytes must be bytes")
    if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s):
        raise ValueError("now_s must be a finite number")
    if (
        isinstance(tolerance_s, bool)
        or not isinstance(tolerance_s, (int, float))
        or not math.isfinite(tolerance_s)
        or tolerance_s < 0
    ):
        raise ValueError("tolerance_s must be a finite, non-negative number")

    if not isinstance(header, str):
        return False
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return False
    timestamp_s = int(match.group(1))
    if abs(now_s - timestamp_s) > tolerance_s:
        return False
    expected = _signature(secret, timestamp_s, bytes(payload_bytes))
    return hmac.compare_digest(expected, match.group(2))
