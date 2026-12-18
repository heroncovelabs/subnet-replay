"""SHA-256 corpus manifests for reproducible CI trace suites.

A manifest records, for each trace file in a corpus, its SHA-256 digest and
byte size, plus a corpus-level digest over the sorted ``(path, digest)`` pairs.
``created_at`` is supplied by the caller so that building a manifest is fully
deterministic. Verification reports which paths are missing, unexpected, or
changed relative to the manifest.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Union

MANIFEST_VERSION = 1
ALGORITHM = "sha256"

Content = Union[bytes, bytearray, str]


def _as_bytes(path: str, content: Content) -> bytes:
    if isinstance(content, str):
        return content.encode("utf-8")
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    raise TypeError(f"content for {path!r} must be bytes or str, got {type(content).__name__}")


def _file_entries(files_map: Mapping[str, Content]) -> dict[str, dict[str, Any]]:
    if not isinstance(files_map, Mapping):
        raise TypeError("files_map must be a mapping of path -> content")
    entries: dict[str, dict[str, Any]] = {}
    for path in sorted(files_map):
        if not isinstance(path, str) or not path:
            raise ValueError("file paths must be non-empty strings")
        data = _as_bytes(path, files_map[path])
        entries[path] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    return entries


def _corpus_digest(entries: Mapping[str, Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for path in sorted(entries):
        h.update(path.encode("utf-8"))
        h.update(b"\0")
        h.update(str(entries[path]["sha256"]).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def build_corpus_manifest(files_map: Mapping[str, Content], *, created_at: str) -> dict:
    """Build a manifest with per-file SHA-256 digests and sizes, sorted by path."""
    if not isinstance(created_at, str) or not created_at:
        raise ValueError("created_at must be a non-empty string")
    entries = _file_entries(files_map)
    return {
        "version": MANIFEST_VERSION,
        "algorithm": ALGORITHM,
        "created_at": created_at,
        "file_count": len(entries),
        "corpus_sha256": _corpus_digest(entries),
        "files": entries,
    }


def verify_corpus_manifest(files_map: Mapping[str, Content], manifest: Mapping[str, Any]) -> dict:
    """Compare ``files_map`` against ``manifest``.

    Returns a dict with sorted lists ``missing`` (in manifest, not files_map),
    ``extra`` (in files_map, not manifest), ``changed`` (digest or size
    differs), and ``ok`` (True when all three are empty).
    """
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("files"), Mapping):
        raise ValueError("manifest must be a mapping with a 'files' mapping")
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"unsupported manifest version: {manifest.get('version')!r}")
    if manifest.get("algorithm") != ALGORITHM:
        raise ValueError(f"unsupported manifest algorithm: {manifest.get('algorithm')!r}")
    expected = manifest["files"]
    actual = _file_entries(files_map)

    missing = sorted(p for p in expected if p not in actual)
    extra = sorted(p for p in actual if p not in expected)
    changed = sorted(
        p
        for p in actual
        if p in expected
        and (
            actual[p]["sha256"] != expected[p].get("sha256")
            or actual[p]["size"] != expected[p].get("size")
        )
    )
    return {
        "ok": not (missing or extra or changed),
        "missing": missing,
        "extra": extra,
        "changed": changed,
        "corpus_sha256": _corpus_digest(actual),
    }


__all__ = ["ALGORITHM", "MANIFEST_VERSION", "build_corpus_manifest", "verify_corpus_manifest"]
