"""Post-redaction audit of replay bundles before they are shared (stdlib only).

Redaction is the first line of defence; this module is the second. It scans
already-redacted data for anything that still looks sensitive and reports
each hit as a :class:`Finding`:

* ``api_key`` - well-known API key formats (``sk-...``, ``ghp_...``,
  ``AKIA...``, ``xox?-...``), ``key=value`` secrets in text, URL userinfo and
  unmasked values under sensitive mapping keys (``api_key``, ``password`` ...);
* ``bearer`` - ``Bearer``/``Basic`` credentials;
* ``private_url`` - URLs whose host is private (loopback, RFC 1918,
  link-local, ``localhost``, ``*.internal`` ...) and bare private IPv4
  addresses;
* ``ss58`` - checksum-valid SS58 addresses such as Bittensor hotkeys.

Masks left by the redactors (``[REDACTED]`` and pseudonyms such as
``[TOKEN-1f2e3d4c5b6a]``) are never reported. Findings carry only a short
masked excerpt, never the full secret, so an audit report is itself safe to
share. Results are deterministic: bundle files are scanned in sorted order and
findings keep the order in which they were found.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .redactor import _SENSITIVE_KEYS, _is_private_host, _is_ss58_address, _normalize_key

__all__ = [
    "AuditReport",
    "Finding",
    "SanitizationError",
    "audit_bundle",
    "audit_text",
    "audit_value",
    "verify_bundle",
]

# ``[REDACTED]``, ``[HOTKEY]`` or a redactor pseudonym such as ``[KEY-0123456789ab]``.
_MASK = r"\[[A-Z][A-Z_]*(?:-[0-9a-f]{12})?\]"
_IS_MASK = re.compile(_MASK)
_NOT_MASK = rf"(?!{_MASK})"

_URL = re.compile(r"(?<![\w.+-])[a-z][a-z0-9+.-]*://[^\s\"'<>`]+", re.IGNORECASE)
_MASKED_USERINFO = re.compile(r"^([a-z][a-z0-9+.-]*://)" + _MASK + "@", re.IGNORECASE)
_URL_USERINFO = re.compile(r"\b[a-z][a-z0-9+.-]*://" + _NOT_MASK + r"([^/?#\s@\"'\[]+)@", re.IGNORECASE)
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?![\w.])")
_AUTH_SCHEME = re.compile(r"\b(?:bearer|basic)\s+([A-Za-z0-9._~+/=-]+)", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"(?<![A-Za-z0-9])(?:api[_-]?key|(?:access|auth|refresh)[_-]?token|client[_-]?secret|secret|token"
    r"|passw(?:or)?d|(?:proxy-)?authorization)[\"']?\s*[=:]\s*[\"']?"
    + _NOT_MASK
    + r"(?!(?:bearer|basic)\s)([^\s&;,\"'<>\[\]{}]+)",
    re.IGNORECASE,
)
_KNOWN_KEY_FORMATS = re.compile(
    r"\b(?:(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{8,})"
)
_SS58_CANDIDATE = re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{47,48}(?![1-9A-HJ-NP-Za-km-z])")

_TRAILING_PUNCTUATION = ".,;:!?)]}"
_JSON_SUFFIXES = (".json",)
_JSONL_SUFFIXES = (".jsonl", ".ndjson")


@dataclass(frozen=True)
class Finding:
    """One residual secret: what it is, where it is and a masked excerpt."""

    kind: str
    location: str
    excerpt: str

    def __str__(self) -> str:
        return f"{self.location}: {self.kind} {self.excerpt}"


@dataclass(frozen=True)
class AuditReport:
    """Outcome of an audit; ``clean`` is true when nothing was found."""

    findings: tuple[Finding, ...]
    scanned_files: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.findings

    def counts(self) -> dict[str, int]:
        """Return the number of findings per kind, sorted by kind."""
        counts: dict[str, int] = {}
        for finding in self.findings:
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
        return dict(sorted(counts.items()))


class SanitizationError(ValueError):
    """Raised by :func:`verify_bundle` when a bundle is not safe to share."""

    def __init__(self, report: AuditReport) -> None:
        self.report = report
        lines = "\n".join(f"  {finding}" for finding in report.findings)
        super().__init__(f"bundle is not safe to share ({len(report.findings)} finding(s)):\n{lines}")


def _mask(secret: str) -> str:
    """Return a short excerpt of ``secret`` that does not reveal it."""
    return f"{secret[:4]}... ({len(secret)} chars)"


def _strip_trailing(url: str) -> str:
    return url.rstrip(_TRAILING_PUNCTUATION)


def _is_private_url(url: str) -> bool:
    # The redactor leaves masked userinfo (``https://[KEY-...]@host``) whose
    # brackets would otherwise be parsed as an IPv6 literal.
    url = _MASKED_USERINFO.sub(r"\1", url, count=1)
    try:
        host = urlsplit(url).hostname
    except ValueError:
        # Malformed authority (e.g. an unbalanced IPv6 bracket): fail closed.
        return True
    return host is not None and _is_private_host(host)


def _scan_text(text: str) -> Iterator[tuple[str, str]]:
    """Yield ``(kind, secret)`` for every residual secret in ``text``."""
    url_spans: list[tuple[int, int]] = []
    for match in _URL.finditer(text):
        url_spans.append(match.span())
        url = _strip_trailing(match.group(0))
        if _is_private_url(url):
            yield "private_url", url
    for match in _IPV4.finditer(text):
        address = match.group(0)
        # Addresses inside a URL were already judged as part of that URL.
        inside_url = any(start <= match.start() < end for start, end in url_spans)
        if not inside_url and _is_private_host(address.split(":", 1)[0]):
            yield "private_url", address
    for match in _URL_USERINFO.finditer(text):
        yield "api_key", match.group(1)
    for match in _AUTH_SCHEME.finditer(text):
        yield "bearer", match.group(1)
    for match in _KEY_VALUE.finditer(text):
        yield "api_key", match.group(1)
    for match in _KNOWN_KEY_FORMATS.finditer(text):
        yield "api_key", match.group(0)
    for match in _SS58_CANDIDATE.finditer(text):
        if _is_ss58_address(match.group(0)):
            yield "ss58", match.group(0)


def audit_text(text: str, *, location: str = "<text>") -> list[Finding]:
    """Return the findings in a single string, each tagged with ``location``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for kind, secret in _scan_text(text):
        # One secret can match several patterns (e.g. ``token=sk-...``); report it once.
        if (kind, secret) not in seen:
            seen.add((kind, secret))
            findings.append(Finding(kind, location, _mask(secret)))
    return findings


def _is_masked(value: Any) -> bool:
    if value is None or value == "":
        return True
    return isinstance(value, str) and _IS_MASK.fullmatch(value.strip()) is not None


def _walk(obj: Any, path: str, active: set[int]) -> Iterator[Finding]:
    if isinstance(obj, str):
        yield from audit_text(obj, location=path)
        return
    if isinstance(obj, (bytes, bytearray)):
        yield from audit_text(bytes(obj).decode("utf-8", errors="replace"), location=path)
        return
    if obj is None or isinstance(obj, (bool, int, float)):
        return
    if not isinstance(obj, (Mapping, list, tuple)):
        raise TypeError(f"cannot audit value of type {type(obj).__name__} at {path}")
    if id(obj) in active:
        raise ValueError(f"cannot audit a self-referencing structure at {path}")
    active.add(id(obj))
    try:
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                child = f"{path}.{key}"
                if isinstance(key, str):
                    yield from audit_text(key, location=f"{child} (key)")
                    if _normalize_key(key) in _SENSITIVE_KEYS and not _is_masked(value):
                        shown = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=repr)
                        yield Finding("api_key", child, _mask(shown))
                        continue
                yield from _walk(value, child, active)
        else:
            for index, item in enumerate(obj):
                yield from _walk(item, f"{path}[{index}]", active)
    finally:
        active.discard(id(obj))


def audit_value(obj: Any, *, location: str = "$") -> list[Finding]:
    """Return the findings in JSON-like data (mappings, sequences, scalars).

    Locations are JSON-path-like (``$.request.headers.Authorization``).
    Unmasked values under sensitive mapping keys are reported even when they
    match no secret pattern. Raises :class:`TypeError` for unsupported values
    and :class:`ValueError` for self-referencing data.
    """
    return list(_walk(obj, location, set()))


def _audit_file(path: Path, name: str) -> list[Finding]:
    text = path.read_bytes().decode("utf-8", errors="replace")
    suffix = path.suffix.lower()
    if suffix in _JSON_SUFFIXES:
        try:
            return audit_value(json.loads(text), location=f"{name}:$")
        except json.JSONDecodeError:
            pass
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if suffix in _JSONL_SUFFIXES and line.strip():
            try:
                findings.extend(audit_value(json.loads(line), location=f"{name}:{number}:$"))
                continue
            except json.JSONDecodeError:
                pass
        findings.extend(audit_text(line, location=f"{name}:{number}"))
    return findings


def audit_bundle(path: str | Path) -> AuditReport:
    """Audit a bundle directory (every regular file, recursively) or one file.

    ``.json`` files and ``.jsonl``/``.ndjson`` lines are parsed so sensitive
    mapping keys are checked too; everything else (or unparsable JSON) is
    scanned line by line as UTF-8 text. Symbolic links are skipped so the
    audit never leaves the bundle. Locations are ``file:line`` or
    ``file[:line]:$.json.path`` with paths relative to the bundle.
    """
    root = Path(path)
    if root.is_file():
        files = [(root, root.name)]
    elif root.is_dir():
        files = sorted(
            ((file, file.relative_to(root).as_posix()) for file in root.rglob("*")
             if file.is_file() and not file.is_symlink()),
            key=lambda entry: entry[1],
        )
    else:
        raise FileNotFoundError(f"bundle not found: {root}")
    findings: list[Finding] = []
    for file, name in files:
        findings.extend(_audit_file(file, name))
    return AuditReport(tuple(findings), tuple(name for _, name in files))


def verify_bundle(path: str | Path) -> AuditReport:
    """Return the clean :class:`AuditReport` for ``path`` or raise :class:`SanitizationError`."""
    report = audit_bundle(path)
    if not report.clean:
        raise SanitizationError(report)
    return report
