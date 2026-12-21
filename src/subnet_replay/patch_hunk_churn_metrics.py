"""Hunk count, churn and file-locality metrics for delivered Graded patches.

Stdlib only. A delivered patch is a unified diff (plain ``diff -u`` or
``git diff`` output) produced against a public repo or private repo checkout.
:func:`extract_patch_churn_metrics` parses it and reports:

* the number of hunks and the inserted / deleted line counts, per file and in
  total;
* the insertion/deletion ratio (``None`` when nothing was deleted, since the
  ratio is then undefined);
* touched-file locality: the share of touched files living in the most
  populated parent directory (``1.0`` means every file sits in one directory),
  plus the number of distinct parent directories and their longest common
  directory prefix.

Hunk bodies are consumed using the line counts in each ``@@`` header, so
content lines such as ``--- x`` inside a hunk are never mistaken for file
headers. Results depend only on the diff text: files are reported sorted by
path and ratios are rounded to :data:`RATIO_DIGITS` decimal places.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RATIO_DIGITS",
    "FileChurn",
    "PatchChurnMetrics",
    "parse_unified_diff",
    "extract_patch_churn_metrics",
]

RATIO_DIGITS = 4

DEV_NULL = "/dev/null"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# ``git format-patch`` ends with a ``-- `` line before the version trailer.
_SIGNATURE_SEPARATOR = "-- "


@dataclass(frozen=True)
class FileChurn:
    """Hunk and line churn for a single touched file."""

    path: str
    hunks: int
    insertions: int
    deletions: int

    @property
    def churn(self) -> int:
        return self.insertions + self.deletions


@dataclass(frozen=True)
class PatchChurnMetrics:
    """Aggregate churn and locality metrics for one delivered patch."""

    files: tuple[FileChurn, ...]
    hunk_count: int
    insertions: int
    deletions: int
    insertion_deletion_ratio: float | None
    directory_count: int
    common_directory: str
    locality: float

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def churn(self) -> int:
        return self.insertions + self.deletions

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view with a stable key order."""
        return {
            "file_count": self.file_count,
            "hunk_count": self.hunk_count,
            "insertions": self.insertions,
            "deletions": self.deletions,
            "churn": self.churn,
            "insertion_deletion_ratio": self.insertion_deletion_ratio,
            "directory_count": self.directory_count,
            "common_directory": self.common_directory,
            "locality": self.locality,
            "files": [
                {
                    "path": f.path,
                    "hunks": f.hunks,
                    "insertions": f.insertions,
                    "deletions": f.deletions,
                }
                for f in self.files
            ],
        }


def parse_unified_diff(diff: str) -> tuple[FileChurn, ...]:
    """Parse ``diff`` into per-file churn, sorted by path.

    Files that appear more than once are merged. Files touched without any
    hunk (binary changes, pure renames, mode changes announced by a
    ``diff --git`` header) are reported with zero counts.

    Raises :class:`TypeError` when ``diff`` is not a ``str`` and
    :class:`ValueError` for malformed input: an unparsable ``@@`` header, an
    empty hunk, a hunk before any file header, a ``---`` header without its
    ``+++`` partner, hunk bodies that are truncated or overrun their header
    counts, or a diff that touches no file at all.
    """
    if not isinstance(diff, str):
        raise TypeError(f"diff must be a str, got {type(diff).__name__}")

    # path -> [hunks, insertions, deletions]
    totals: dict[str, list[int]] = {}
    current: str | None = None
    pending_old: str | None = None
    hunk_stats: list[int] = []
    old_left = new_left = 0

    for lineno, line in enumerate(diff.splitlines(), start=1):
        if old_left or new_left:
            tag = line[:1]
            if tag == "\\":
                continue
            if tag == "+":
                new_left -= 1
                hunk_stats[1] += 1
            elif tag == "-":
                old_left -= 1
                hunk_stats[2] += 1
            elif tag in (" ", ""):
                # Some tools strip the space from blank context lines.
                old_left -= 1
                new_left -= 1
            else:
                raise ValueError(f"line {lineno}: unexpected line inside hunk: {line!r}")
            if old_left < 0 or new_left < 0:
                raise ValueError(f"line {lineno}: hunk body exceeds its header line counts")
            continue

        if line.startswith("diff --git "):
            _require_no_pending(pending_old, lineno)
            current = _git_header_path(line, lineno)
            totals.setdefault(current, [0, 0, 0])
        elif line.startswith("--- "):
            _require_no_pending(pending_old, lineno)
            pending_old = _header_path(line[4:], lineno)
        elif line.startswith("+++ "):
            if pending_old is None:
                raise ValueError(f"line {lineno}: '+++' header without preceding '---' header")
            new_path = _header_path(line[4:], lineno)
            current = pending_old if new_path == DEV_NULL else new_path
            if current == DEV_NULL:
                raise ValueError(f"line {lineno}: both sides of the file header are {DEV_NULL}")
            totals.setdefault(current, [0, 0, 0])
            pending_old = None
        elif line.startswith("@@"):
            _require_no_pending(pending_old, lineno)
            if current is None:
                raise ValueError(f"line {lineno}: hunk header before any file header")
            match = _HUNK_RE.match(line)
            if match is None:
                raise ValueError(f"line {lineno}: malformed hunk header: {line!r}")
            old_left = 1 if match.group(2) is None else int(match.group(2))
            new_left = 1 if match.group(4) is None else int(match.group(4))
            if old_left == 0 and new_left == 0:
                raise ValueError(f"line {lineno}: hunk header declares no lines")
            hunk_stats = totals[current]
            hunk_stats[0] += 1
        elif (
            current is not None
            and line[:1] in ("+", "-")
            and line != _SIGNATURE_SEPARATOR
        ):
            raise ValueError(f"line {lineno}: hunk body exceeds its header line counts")
        # Anything else (index lines, mode lines, commit preamble) is metadata.

    if old_left or new_left:
        raise ValueError("diff ends inside a truncated hunk")
    _require_no_pending(pending_old, None)
    if not totals:
        raise ValueError("diff touches no files")

    return tuple(
        FileChurn(path, hunks, insertions, deletions)
        for path, (hunks, insertions, deletions) in sorted(totals.items())
    )


def extract_patch_churn_metrics(diff: str) -> PatchChurnMetrics:
    """Compute hunk, churn and locality metrics for the unified diff ``diff``.

    Raises the same errors as :func:`parse_unified_diff`.
    """
    files = parse_unified_diff(diff)
    insertions = sum(f.insertions for f in files)
    deletions = sum(f.deletions for f in files)
    ratio = round(insertions / deletions, RATIO_DIGITS) if deletions else None

    parents = [_parent_directory(f.path) for f in files]
    per_directory = Counter(parents)
    locality = round(max(per_directory.values()) / len(files), RATIO_DIGITS)

    return PatchChurnMetrics(
        files=files,
        hunk_count=sum(f.hunks for f in files),
        insertions=insertions,
        deletions=deletions,
        insertion_deletion_ratio=ratio,
        directory_count=len(per_directory),
        common_directory=_common_directory(parents),
        locality=locality,
    )


def _require_no_pending(pending_old: str | None, lineno: int | None) -> None:
    if pending_old is not None:
        where = f"line {lineno}: " if lineno is not None else ""
        raise ValueError(f"{where}'---' header without following '+++' header")


def _strip_side_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _header_path(raw: str, lineno: int) -> str:
    # Plain ``diff -u`` appends a tab and a timestamp after the path.
    path = raw.split("\t", 1)[0].strip()
    if len(path) >= 2 and path[0] == path[-1] == '"':
        path = path[1:-1]
    if path != DEV_NULL:
        path = _strip_side_prefix(path)
    if not path:
        raise ValueError(f"line {lineno}: file header has an empty path")
    return path


def _git_header_path(line: str, lineno: int) -> str:
    rest = line[len("diff --git "):].strip()
    split_at = rest.rfind(" b/")
    if split_at >= 0:
        path = rest[split_at + 3:]
    else:
        parts = rest.split()
        if len(parts) != 2:
            raise ValueError(f"line {lineno}: malformed 'diff --git' header: {line!r}")
        path = parts[1]
    if not path:
        raise ValueError(f"line {lineno}: 'diff --git' header has an empty path")
    return path


def _parent_directory(path: str) -> str:
    head, _, _ = path.rpartition("/")
    return head


def _common_directory(directories: list[str]) -> str:
    split = [d.split("/") if d else [] for d in directories]
    common: list[str] = []
    for parts in zip(*split):
        if any(part != parts[0] for part in parts):
            break
        common.append(parts[0])
    return "/".join(common)
