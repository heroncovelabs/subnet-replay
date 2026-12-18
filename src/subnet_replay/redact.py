"""Deterministic, stdlib-only secret scrubbing for recorded trace records.

Every function returns a new structure and never mutates its input. Mapping
keys, container types (dict/list/tuple), numbers, booleans, ``None`` and
timestamps are preserved; only secret material inside values is replaced.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from .replayer import REDACTED

# Compared after lower-casing and mapping "-" to "_".
_SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "client_secret",
        "passwd",
        "password",
        "private_key",
        "proxy_authorization",
        "refresh_token",
        "secret",
        "secret_key",
        "token",
        "x_api_key",
    }
)

# Structural fields whose values are content digests, not secrets.
_PRESERVED_KEYS = frozenset({"request_digest"})

_SECRET_PARAM = r"api[_-]?key|access[_-]?token|token|secret|passw(?:or)?d|pwd"

# (pattern, replacement) pairs applied in order to every string value.
_STRING_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # "Authorization: <anything>" header lines embedded in text.
    (re.compile(r"\b((?:proxy-)?authorization\s*[:=]\s*)[^\r\n]+", re.IGNORECASE), r"\g<1>" + REDACTED),
    (re.compile(r"\b(bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\g<1>" + REDACTED),
    # Credentials embedded in a URL authority: scheme://user:pass@host.
    (re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/?#\s@]+@", re.IGNORECASE), r"\g<1>" + REDACTED + "@"),
    # key=value / key: value pairs such as query strings or log lines.
    (re.compile(rf"\b((?:{_SECRET_PARAM})\s*[=:]\s*)[^\s&;,]+", re.IGNORECASE), r"\g<1>" + REDACTED),
    # Well-known API key formats.
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}"), REDACTED),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}"), REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{8,}"), REDACTED),
    # Raw 64-character hex secrets (e.g. hex-encoded 256-bit keys).
    (re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])"), REDACTED),
)


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _redact_string(text: str) -> str:
    for pattern, replacement in _STRING_RULES:
        text = pattern.sub(replacement, text)
    return text


def _redact_value(obj: Any, sensitive: frozenset[str], active: set[int]) -> Any:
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
            return {key: _redact_item(key, value, sensitive, active) for key, value in obj.items()}
        items = [_redact_value(item, sensitive, active) for item in obj]
        return tuple(items) if isinstance(obj, tuple) else items
    finally:
        active.discard(id(obj))


def _redact_item(key: Any, value: Any, sensitive: frozenset[str], active: set[int]) -> Any:
    if isinstance(key, str):
        normalized = _normalize_key(key)
        if normalized in _PRESERVED_KEYS and isinstance(value, str):
            return value
        if normalized in sensitive and value is not None:
            return REDACTED
    return _redact_value(value, sensitive, active)


def redact_trace_record(record: Mapping[str, Any], *, extra_keys: Iterable[str] = ()) -> dict:
    """Return a scrubbed copy of one trace record; ``record`` is not mutated.

    Values under sensitive keys (``Authorization``, ``api_key``, ``password``,
    ``token`` ... plus any ``extra_keys``, matched case-insensitively with
    ``-``/``_`` treated alike) are replaced wholesale with ``[REDACTED]``,
    at any nesting depth. Inside every other string, Bearer tokens,
    ``Authorization:`` headers, URL credentials, ``key=value`` secrets,
    well-known API key formats and 64-character hex secrets are replaced.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"trace record must be a mapping, got {type(record).__name__}")
    if isinstance(extra_keys, str):
        raise TypeError("extra_keys must be an iterable of strings, not a string")
    extra = list(extra_keys)
    for key in extra:
        if not isinstance(key, str):
            raise TypeError(f"extra_keys entries must be strings, got {type(key).__name__}")
    sensitive = _SENSITIVE_KEYS | {_normalize_key(key) for key in extra}
    return _redact_value(record, sensitive, set())


def redact_trace_stream(records: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Redact every record in ``records`` in order and return them as a list."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of trace record mappings")
    return [redact_trace_record(record) for record in records]
