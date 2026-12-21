"""Uniqueness audit of delivery artifact digests across retry attempts (stdlib only).

A Graded job may be retried; each retry attempt is expected to deliver a new
patch.  This module detects attempts that re-submit a patch identical to an
earlier attempt of the same job, whether the job targets a public repo or a
private repo.  Only digests are compared, never patch content, so a report is
safe to share.

Each attempt is a mapping or an object exposing the same attributes:

``job_id``
    Non-empty ``str`` naming the job the attempt belongs to.
``attempt``
    Positive ``int`` (``bool`` rejected), unique within a job.
``digest``
    SHA-256 hex digest of the delivered artifact (64 hex characters; case is
    normalized to lower case).  :func:`artifact_digest` computes it.

``audit_digest_uniqueness(attempts)`` returns a :class:`DigestUniquenessReport`
whose findings each name a job, a repeated digest and every attempt that
delivered it.  Attempts are processed in ``(job_id, attempt)`` order, so the
report depends only on the set of attempts, never on their input order.
Findings are sorted by ``(job_id, first attempt)``.

:class:`TypeError` is raised when ``attempts`` is not an iterable of mappings
or objects, and :class:`ValueError` for a malformed attempt or a repeated
``(job_id, attempt)`` pair.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DigestUniquenessReport",
    "DuplicateDigestFinding",
    "artifact_digest",
    "audit_digest_uniqueness",
]

_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_MISSING = object()


@dataclass(frozen=True)
class DuplicateDigestFinding:
    """One digest delivered by more than one attempt of the same job."""

    job_id: str
    digest: str
    attempts: tuple[int, ...]

    @property
    def first_attempt(self) -> int:
        return self.attempts[0]

    @property
    def resubmissions(self) -> int:
        """Attempts that repeated the digest after its first delivery."""
        return len(self.attempts) - 1

    def to_dict(self) -> dict[str, Any]:
        """The finding as a plain dict with a fixed key order."""
        return {
            "job_id": self.job_id,
            "digest": self.digest,
            "attempts": list(self.attempts),
            "resubmissions": self.resubmissions,
        }


@dataclass(frozen=True)
class DigestUniquenessReport:
    """Outcome of an audit; ``unique`` is true when no patch was re-submitted."""

    findings: tuple[DuplicateDigestFinding, ...]
    total_attempts: int
    unique_digests: int

    @property
    def unique(self) -> bool:
        return not self.findings

    @property
    def resubmissions(self) -> int:
        """Total attempts that re-submitted an already delivered patch."""
        return sum(finding.resubmissions for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """The report as a plain dict with a fixed key order."""
        return {
            "unique": self.unique,
            "total_attempts": self.total_attempts,
            "unique_digests": self.unique_digests,
            "resubmissions": self.resubmissions,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class _Attempt:
    job_id: str
    attempt: int
    digest: str


def artifact_digest(artifact: str | bytes | bytearray | memoryview) -> str:
    """Return the SHA-256 hex digest of a delivered artifact (``str`` is UTF-8 encoded)."""
    if isinstance(artifact, str):
        artifact = artifact.encode("utf-8")
    elif isinstance(artifact, (bytearray, memoryview)):
        artifact = bytes(artifact)
    elif not isinstance(artifact, bytes):
        raise TypeError(f"artifact must be str or bytes, got {type(artifact).__name__}")
    return hashlib.sha256(artifact).hexdigest()


def audit_digest_uniqueness(attempts: Iterable[Any]) -> DigestUniquenessReport:
    """Audit ``attempts`` for identical patches re-submitted within the same job."""
    if attempts is None or isinstance(attempts, (str, bytes, Mapping)):
        raise TypeError(
            f"attempts must be an iterable of mappings or objects, got {type(attempts).__name__}"
        )
    try:
        iterator = iter(attempts)
    except TypeError:
        raise TypeError(
            f"attempts must be an iterable of mappings or objects, got {type(attempts).__name__}"
        ) from None

    parsed = [_parse(attempt, index) for index, attempt in enumerate(iterator)]
    parsed.sort(key=lambda entry: (entry.job_id, entry.attempt))
    for previous, current in zip(parsed, parsed[1:]):
        if (previous.job_id, previous.attempt) == (current.job_id, current.attempt):
            raise ValueError(f"job {current.job_id!r}: duplicate attempt {current.attempt}")

    groups: dict[tuple[str, str], list[int]] = {}
    for entry in parsed:
        groups.setdefault((entry.job_id, entry.digest), []).append(entry.attempt)

    findings = [
        DuplicateDigestFinding(job_id=job_id, digest=digest, attempts=tuple(numbers))
        for (job_id, digest), numbers in groups.items()
        if len(numbers) > 1
    ]
    findings.sort(key=lambda finding: (finding.job_id, finding.first_attempt))
    return DigestUniquenessReport(
        findings=tuple(findings),
        total_attempts=len(parsed),
        unique_digests=len(groups),
    )


def _parse(entry: Any, index: int) -> _Attempt:
    label = f"attempt entry {index}"
    job_id = _field(entry, "job_id", label)
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError(f"{label}: job_id must be a non-empty str, got {job_id!r}")
    attempt = _field(entry, "attempt", label)
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError(f"{label}: attempt must be a positive int, got {attempt!r}")
    digest = _field(entry, "digest", label)
    if not isinstance(digest, str) or _HEX_DIGEST.fullmatch(digest) is None:
        raise ValueError(f"{label}: digest must be a 64-character SHA-256 hex string, got {digest!r}")
    return _Attempt(job_id=job_id, attempt=attempt, digest=digest.lower())


def _field(entry: Any, name: str, label: str) -> Any:
    if isinstance(entry, Mapping):
        value = entry.get(name, _MISSING)
    elif entry is None or isinstance(entry, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(entry).__name__}")
    else:
        value = getattr(entry, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value
