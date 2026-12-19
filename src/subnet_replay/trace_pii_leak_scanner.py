"""Last-chance leak scan of redacted trace bundles before gallery publishing (stdlib only).

:func:`scan_bundle_for_leaks` walks a JSON-like bundle payload (mappings,
lists, tuples, strings, bytes and scalars) and reports every string fragment
that still looks like personal data or a credential:

* ``email`` - e-mail addresses;
* ``bearer_token`` - ``Bearer <token>`` credentials;
* ``api_token`` - well-known API key formats (``sk-...``, ``ghp_...``,
  ``xox?-...``) and ``api_key=...``/``token: ...`` style assignments;
* ``private_key`` - PEM ``-----BEGIN ... PRIVATE KEY-----`` blocks;
* ``aws_access_key_id`` - ``AKIA``/``ASIA`` access key IDs;
* ``ss58_address`` - checksum-valid SS58 addresses, only when hotkey
  redaction is required (see :func:`scan_bundle_for_leaks`).

Redaction masks (``[REDACTED]``, ``[KEY-0123456789ab]`` ...) never match.
Findings never contain the matched text: they carry the JSON path, the
character span inside that string and a short SHA-256 fingerprint, so the
scan report is itself safe to publish. Results are deterministic: values are
visited in payload order and findings within one string are ordered by span.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .redactor import _is_ss58_address

__all__ = ["LeakScanFinding", "scan_bundle_for_leaks"]

# Patterns in priority order: when matches overlap, the earlier kind wins.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----(?:.*?-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----)?",
            re.DOTALL,
        ),
    ),
    ("bearer_token", re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE)),
    ("aws_access_key_id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "api_token",
        re.compile(
            r"\b(?:(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9-]{10,})"
            r"|(?<![A-Za-z0-9])(?:api[_-]?key|(?:access|auth|refresh)[_-]?token|client[_-]?secret|token|secret)"
            r"[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9._~+/-]{8,}",
            re.IGNORECASE,
        ),
    ),
    (
        "email",
        re.compile(r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"),
    ),
)
_SS58_CANDIDATE = re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{47,48}(?![1-9A-HJ-NP-Za-km-z])")

# Top-level payload flag that declares whether hotkeys had to be redacted.
_HOTKEY_FLAG = "redact_hotkeys"


@dataclass(frozen=True)
class LeakScanFinding:
    """One suspected leak; never holds the leaked text itself.

    ``path`` is JSON-path-like (``$.records[0].headers.Authorization``, with a
    ``(key)`` suffix for leaks inside mapping keys; a leaky key is shown only
    as ``<key sha256:...>``), ``start``/``end`` is the
    character span inside that string and ``fingerprint`` is the first 12 hex
    digits of the SHA-256 of the match, so repeated leaks can be correlated.
    """

    kind: str
    path: str
    start: int
    end: int
    fingerprint: str

    def __str__(self) -> str:
        return f"{self.path}[{self.start}:{self.end}]: {self.kind} sha256:{self.fingerprint}"


def _fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]


def _scan_text(text: str, path: str, include_ss58: bool) -> list[LeakScanFinding]:
    matches = [(kind, match) for kind, pattern in _PATTERNS for match in pattern.finditer(text)]
    if include_ss58:
        matches.extend(
            ("ss58_address", match) for match in _SS58_CANDIDATE.finditer(text) if _is_ss58_address(match.group(0))
        )
    taken: list[tuple[int, int]] = []
    findings: list[LeakScanFinding] = []
    for kind, match in matches:
        start, end = match.span()
        # One leak can match several patterns (``Bearer sk-...``); report it once.
        if any(start < other_end and other_start < end for other_start, other_end in taken):
            continue
        taken.append((start, end))
        findings.append(LeakScanFinding(kind, path, start, end, _fingerprint(match.group(0))))
    return sorted(findings, key=lambda finding: (finding.start, finding.end))


def _walk(obj: Any, path: str, include_ss58: bool, active: set[int]) -> Iterator[LeakScanFinding]:
    if isinstance(obj, str):
        yield from _scan_text(obj, path, include_ss58)
        return
    if isinstance(obj, (bytes, bytearray)):
        yield from _scan_text(bytes(obj).decode("utf-8", errors="replace"), path, include_ss58)
        return
    if obj is None or isinstance(obj, (bool, int, float)):
        return
    if not isinstance(obj, (Mapping, list, tuple)):
        raise TypeError(f"cannot scan value of type {type(obj).__name__} at {path}")
    if id(obj) in active:
        raise ValueError(f"cannot scan a self-referencing structure at {path}")
    active.add(id(obj))
    try:
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                key_findings = _scan_text(key, "", include_ss58) if isinstance(key, str) else []
                # A leaky key must not reach any path, so it is named by its fingerprint.
                child = f"{path}.<key sha256:{_fingerprint(key)}>" if key_findings else f"{path}.{key}"
                for finding in key_findings:
                    yield replace(finding, path=f"{child} (key)")
                yield from _walk(value, child, include_ss58, active)
        else:
            for index, item in enumerate(obj):
                yield from _walk(item, f"{path}[{index}]", include_ss58, active)
    finally:
        active.discard(id(obj))


def scan_bundle_for_leaks(payload: Any, *, redact_hotkeys: bool | None = None) -> list[LeakScanFinding]:
    """Return every suspected leak in a redacted bundle ``payload``.

    Raw SS58 addresses count as leaks only when hotkey redaction is required:
    ``redact_hotkeys`` decides when given, otherwise a top-level boolean
    ``"redact_hotkeys"`` entry of a mapping payload does (default ``False``).
    An empty list means the bundle is safe to publish. Raises
    :class:`TypeError` for unsupported values or a non-boolean flag and
    :class:`ValueError` for self-referencing data.
    """
    if redact_hotkeys is None:
        redact_hotkeys = payload.get(_HOTKEY_FLAG, False) if isinstance(payload, Mapping) else False
    if not isinstance(redact_hotkeys, bool):
        raise TypeError(f"redact_hotkeys must be a bool, got {type(redact_hotkeys).__name__}")
    return list(_walk(payload, "$", redact_hotkeys, set()))
