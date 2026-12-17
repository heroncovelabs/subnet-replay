"""Secret redaction and offline, network-free replay of recorded subnet traces."""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Iterable, Mapping

from .trace import canonical_step_key

REDACTED = "[REDACTED]"

_SENSITIVE_KEYS = frozenset({"authorization", "x-api-key"})

_TOKEN_PATTERNS = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]+"),
    re.compile(r"\bghp_[A-Za-z0-9_]+"),
    re.compile(r"\bormas_[A-Za-z0-9_-]+"),
)

# SS58 addresses are base58 strings (no 0, O, I, l) of 47-48 characters.
_SS58_PATTERN = re.compile(r"(?<![A-Za-z0-9])[1-9A-HJ-NP-Za-km-z]{47,48}(?![A-Za-z0-9])")


def _mask_ss58(match: re.Match[str]) -> str:
    address = match.group(0)
    return f"{address[:6]}...{address[-4:]}"


def _redact_string(text: str) -> str:
    for pattern in _TOKEN_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return _SS58_PATTERN.sub(_mask_ss58, text)


def _is_sensitive_key(key: Any) -> bool:
    return isinstance(key, str) and key.strip().lower().replace("_", "-") in _SENSITIVE_KEYS


def _redact(obj: Any, active: set[int]) -> Any:
    if isinstance(obj, str):
        return _redact_string(obj)
    if isinstance(obj, (bytes, bytearray)):
        return _redact_string(bytes(obj).decode("utf-8", errors="replace"))
    if not isinstance(obj, (Mapping, list, tuple)):
        return obj
    if id(obj) in active:
        raise ValueError("cannot redact a self-referencing structure")
    active.add(id(obj))
    try:
        if isinstance(obj, Mapping):
            return {
                _redact(key, active): REDACTED if _is_sensitive_key(key) else _redact(value, active)
                for key, value in obj.items()
            }
        items = [_redact(item, active) for item in obj]
        return tuple(items) if isinstance(obj, tuple) else items
    finally:
        active.discard(id(obj))


def redact_headers_and_body(obj: Any) -> Any:
    """Return a redacted deep copy of ``obj``; the input is never mutated.

    Values under ``Authorization`` / ``X-API-Key`` keys (case-insensitive) are
    replaced wholesale, Bearer/``sk-``/``ghp_``/``ormas_`` tokens inside any
    string are replaced, and SS58 addresses are masked to ``first6...last4``.
    Bytes are decoded as UTF-8 so they cannot smuggle secrets through.
    """
    return _redact(obj, set())


class ReplayMissError(KeyError):
    """Raised when no recorded step matches an incoming request."""


class OfflineTraceReplayer:
    """Serve recorded responses keyed by ``canonical_step_key`` with no network I/O.

    Payloads and responses are redacted before being stored, and incoming
    payloads are redacted before keying, so recordings never hold secrets and
    a replay matches regardless of which credentials the caller presents.
    """

    def __init__(self, steps: Iterable[Mapping[str, Any]] = ()) -> None:
        self._responses: dict[str, Any] = {}
        for step in steps:
            if not isinstance(step, Mapping):
                raise ValueError(f"trace step must be a mapping, got {type(step).__name__}")
            missing = {"subnet_uid", "operation", "payload", "response"} - step.keys()
            if missing:
                raise ValueError(f"trace step missing fields: {sorted(missing)}")
            self.record(step["subnet_uid"], step["operation"], step["payload"], step["response"])

    @classmethod
    def from_json(cls, text: str) -> "OfflineTraceReplayer":
        try:
            steps = json.loads(text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid trace JSON: {exc}") from exc
        if not isinstance(steps, list):
            raise ValueError("trace JSON must be a list of steps")
        return cls(steps)

    def __len__(self) -> int:
        return len(self._responses)

    def __contains__(self, key: object) -> bool:
        return key in self._responses

    def step_key(self, subnet_uid: int, operation: str, payload: Mapping[str, Any]) -> str:
        if isinstance(subnet_uid, bool) or not isinstance(subnet_uid, int) or subnet_uid < 0:
            raise ValueError(f"subnet_uid must be a non-negative int, got {subnet_uid!r}")
        if not isinstance(operation, str) or not operation:
            raise ValueError(f"operation must be a non-empty string, got {operation!r}")
        if not isinstance(payload, Mapping):
            raise ValueError(f"payload must be a mapping, got {type(payload).__name__}")
        try:
            return canonical_step_key(subnet_uid, operation, redact_headers_and_body(payload))
        except TypeError as exc:
            raise ValueError(f"payload is not JSON-serializable: {exc}") from exc

    def record(self, subnet_uid: int, operation: str, payload: Mapping[str, Any], response: Any) -> str:
        """Store a redacted response and return its step key.

        Re-recording an identical response is a no-op; a conflicting one raises.
        """
        key = self.step_key(subnet_uid, operation, payload)
        redacted = redact_headers_and_body(response)
        if key in self._responses and self._responses[key] != redacted:
            raise ValueError(f"conflicting response already recorded for step {key}")
        self._responses[key] = redacted
        return key

    def replay(self, subnet_uid: int, operation: str, payload: Mapping[str, Any]) -> Any:
        """Return a copy of the recorded response, or raise ``ReplayMissError``."""
        key = self.step_key(subnet_uid, operation, payload)
        try:
            return copy.deepcopy(self._responses[key])
        except KeyError:
            raise ReplayMissError(
                f"no recorded step for subnet {subnet_uid} operation {operation!r} (key {key})"
            ) from None
