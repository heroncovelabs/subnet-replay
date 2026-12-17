"""Core trace record structure and deterministic request keying."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TraceRecord:
    subnet_uid: int
    operation: str
    request_digest: str
    status_code: int
    latency_ms: float
    cost_usd: float


def canonical_step_key(subnet_uid: int, operation: str, payload: Mapping[str, Any]) -> str:
    raw = json.dumps({"subnet_uid": subnet_uid, "operation": operation, "payload": payload}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
