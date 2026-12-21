"""Content-addressed SHA-256 deduplicator for replay artifacts across evaluation sweeps.

Stdlib only. Each evaluation sweep produces a sequence of replay artifacts
(bundles, traces, logs, diffs). Artifacts are content addressed by the SHA-256
digest of their raw bytes, so identical artifacts produced by repeated sweeps
are stored once.

:func:`deduplicate_artifacts` returns a :class:`DeduplicationReport` describing

``unique_artifacts``
    One entry per distinct content digest, sorted by digest. Each entry records
    the stored size, the number of occurrences and the names of the artifacts
    that matched it (sorted, in ascending order).
``total_artifacts`` / ``unique_artifact_count`` / ``duplicate_artifacts``
    Total artifact count, distinct digest count, and the number of artifacts
    that repeat an earlier digest.
``logical_bytes`` / ``stored_bytes`` / ``saved_bytes``
    Bytes before deduplication, bytes actually stored, and their difference.
    ``saved_bytes`` is always ``logical_bytes - stored_bytes``.
``savings_ratio``
    ``saved_bytes / logical_bytes`` as a rounded ratio, or ``0.0`` when there
    are no bytes at all.

Input artifacts
---------------
``artifacts`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other keys are ignored.

``name``
    Non-empty string identifying the artifact within the input. Duplicate names
    are rejected because ambiguous provenance would make the report unreliable.
``content``
    ``bytes``, ``bytearray`` or ``memoryview`` holding the artifact payload.
    The declared ``sha256`` (optional) is checked against it when present.

The same content may appear under several names; that is exactly the case the
deduplicator collapses. Digest comparison is exact and independent of
iteration order: results are identical for any ordering of the input.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

__all__ = [
    "ArtifactInputError",
    "DeduplicationReport",
    "StoredArtifact",
    "artifact_digest",
    "deduplicate_artifacts",
    "duplicate_candidates",
]

_HEX = frozenset("0123456789abcdef")
_MISSING = object()
_BYTES_LIKE = (bytes, bytearray, memoryview)


class ArtifactInputError(ValueError):
    """Raised when an artifact input is malformed."""


@dataclass(frozen=True)
class StoredArtifact:
    """One unique piece of content stored once.

    ``digest`` is the lowercase hexadecimal SHA-256 of ``content``, ``size``
    the payload length in bytes, ``occurrences`` how many input artifacts
    matched it, and ``names`` the sorted artifact names that matched it.
    """

    digest: str
    size: int
    occurrences: int
    names: tuple[str, ...]

    @property
    def name(self) -> str:
        """The first matching artifact name in ascending order."""
        return self.names[0]

    @property
    def duplicate_count(self) -> int:
        return self.occurrences - 1

    @property
    def bytes_saved(self) -> int:
        return self.size * self.duplicate_count


@dataclass(frozen=True)
class DeduplicationReport:
    """Result of :func:`deduplicate_artifacts` for one or more sweeps."""

    total_artifacts: int
    logical_bytes: int
    stored_bytes: int
    unique_artifacts: tuple[StoredArtifact, ...]

    @property
    def unique_artifact_count(self) -> int:
        return len(self.unique_artifacts)

    @property
    def duplicate_artifacts(self) -> int:
        return self.total_artifacts - self.unique_artifact_count

    @property
    def saved_bytes(self) -> int:
        return self.logical_bytes - self.stored_bytes

    @property
    def savings_ratio(self) -> float:
        if self.logical_bytes == 0:
            return 0.0
        return round(self.saved_bytes / self.logical_bytes, 6)

    def digests(self) -> tuple[str, ...]:
        """Distinct digests in ascending order (same as ``unique_artifacts`` order)."""
        return tuple(item.digest for item in self.unique_artifacts)

    def lookup(self, digest: str) -> StoredArtifact | None:
        """Return the stored entry for ``digest``, or ``None`` when absent."""
        normalized = _normalize_digest(digest)
        for item in self.unique_artifacts:
            if item.digest == normalized:
                return item
        return None


def artifact_digest(content: bytes | bytearray | memoryview) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``content``.

    Raises :class:`TypeError` for anything that is not a bytes-like value.
    """
    return sha256(_as_bytes(content, "content")).hexdigest()


def deduplicate_artifacts(artifacts: Iterable[Any]) -> DeduplicationReport:
    """Deduplicate ``artifacts`` by SHA-256 content digest across all sweeps.

    ``artifacts`` may be a single iterable or an iterable of iterables (for
    example one sequence per sweep); both forms are flattened and treated as
    one stream. An empty input yields an empty report.

    Raises :class:`TypeError` when ``artifacts`` (or a sweep within it) is a
    string, bytes-like object, mapping or other non-iterable, and
    :class:`ArtifactInputError` (a :class:`ValueError`) for artifacts whose
    ``name`` is missing, empty or not a string, whose ``name`` repeats, whose
    ``content`` is not bytes-like, or whose optional ``sha256`` does not match
    the content.
    """
    grouped: dict[str, list[str]] = {}
    sizes: dict[str, int] = {}
    seen_names: set[str] = set()
    total = 0

    for item in _iter_artifacts(artifacts):
        if isinstance(item, _BYTES_LIKE):
            raise TypeError("artifact items must be mappings or objects with name/content")
        name, payload, declared = _read_artifact(item)
        if name in seen_names:
            raise ArtifactInputError(f"duplicate artifact name: {name!r}")
        seen_names.add(name)
        digest = sha256(payload).hexdigest()
        if declared is not None and _normalize_digest(declared) != digest:
            raise ArtifactInputError(
                f"artifact {name!r} declares sha256 {declared!r} but content hashes to {digest}"
            )
        grouped.setdefault(digest, []).append(name)
        sizes[digest] = len(payload)
        total += 1

    stored = tuple(
        StoredArtifact(
            digest=digest,
            size=sizes[digest],
            occurrences=len(names),
            names=tuple(sorted(names)),
        )
        for digest, names in sorted(grouped.items())
    )
    logical = sum(item.size * item.occurrences for item in stored)
    kept = sum(item.size for item in stored)
    return DeduplicationReport(
        total_artifacts=total,
        logical_bytes=logical,
        stored_bytes=kept,
        unique_artifacts=stored,
    )


def duplicate_candidates(artifacts: Iterable[Any]) -> tuple[tuple[str, ...], ...]:
    """Group artifact names by digest, returning only groups with repeats.

    Groups are ordered by digest; names inside a group are sorted. Useful for
    surfacing which artifacts across sweeps collapsed onto one stored copy.
    """
    report = deduplicate_artifacts(artifacts)
    return tuple(item.names for item in report.unique_artifacts if item.occurrences > 1)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _as_bytes(value: Any, field: str) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"{field} must be bytes-like, got {type(value).__name__}")


def _is_artifact_like(item: Any) -> bool:
    if isinstance(item, Mapping):
        return "name" in item or "content" in item
    return hasattr(item, "name") or hasattr(item, "content")


def _iter_artifacts(artifacts: Any) -> Iterable[Any]:
    """Yield artifact items from either a flat stream or nested sweeps."""
    if artifacts is None or isinstance(artifacts, (str, bytes, bytearray, memoryview)):
        raise TypeError("artifacts must be an iterable of artifact items or sweeps")
    if isinstance(artifacts, Mapping):
        raise TypeError("artifacts must be an iterable of artifacts, not a mapping")
    try:
        iterator = iter(artifacts)
    except TypeError as exc:
        raise TypeError("artifacts must be iterable") from exc

    for item in iterator:
        if _is_artifact_like(item):
            yield item
            continue
        if isinstance(item, (str, bytes, bytearray, memoryview, Mapping)):
            # A mapping without name/content, or a raw string, is malformed.
            yield item
            continue
        try:
            inner = iter(item)
        except TypeError:
            yield item
            continue
        for sub in inner:
            yield sub


def _get_field(item: Any, key: str) -> Any:
    if isinstance(item, Mapping):
        if key in item:
            return item[key]
        return _MISSING
    return getattr(item, key, _MISSING)


def _read_artifact(item: Any) -> tuple[str, bytes, str | None]:
    name = _get_field(item, "name")
    if name is _MISSING:
        raise ArtifactInputError("artifact is missing required field 'name'")
    if not isinstance(name, str):
        raise ArtifactInputError(f"artifact name must be a string, got {type(name).__name__}")
    stripped = name.strip()
    if not stripped:
        raise ArtifactInputError("artifact name must be a non-empty string")

    content = _get_field(item, "content")
    if content is _MISSING:
        raise ArtifactInputError(f"artifact {name!r} is missing required field 'content'")
    if not isinstance(content, _BYTES_LIKE):
        raise ArtifactInputError(
            f"artifact {name!r} content must be bytes-like, got {type(content).__name__}"
        )
    payload = _as_bytes(content, f"artifact {name!r} content")

    declared = _get_field(item, "sha256")
    if declared is not _MISSING and declared is not None:
        if not isinstance(declared, str):
            raise ArtifactInputError(
                f"artifact {name!r} sha256 must be a string, got {type(declared).__name__}"
            )
        return stripped, payload, declared
    return stripped, payload, None


def _normalize_digest(digest: Any) -> str:
    if not isinstance(digest, str):
        raise TypeError(f"digest must be a string, got {type(digest).__name__}")
    lowered = digest.strip().lower()
    if len(lowered) != 64 or not all(ch in _HEX for ch in lowered):
        raise ValueError(f"digest must be 64 hexadecimal characters, got {digest!r}")
    return lowered
