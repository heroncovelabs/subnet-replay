"""Byte budget checker for replay artifacts (bundles, diff patches, log attachments).

Stdlib only. :func:`check_artifact_budgets` takes a mapping of artifact path to
size in bytes and checks it against two inclusive budgets:

``max_file_bytes``
    No single artifact may be larger than this.
``max_total_bytes``
    The artifacts together may not be larger than this.

When a budget is exceeded the result recommends a truncation target for each
artifact that must shrink. Targets are computed deterministically:

1. every artifact is capped at ``max_file_bytes``;
2. if the capped total still exceeds ``max_total_bytes``, the largest
   artifacts are trimmed down to a common level ("water filling"), so small
   artifacts are kept intact. Any leftover bytes below that level go one byte
   each to the trimmed artifacts in ascending path order.

The recommended targets always satisfy both budgets.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BudgetCheckResult",
    "TruncationTarget",
    "check_artifact_budgets",
]


@dataclass(frozen=True)
class TruncationTarget:
    """Recommendation to shrink ``path`` from ``size_bytes`` to ``target_bytes``."""

    path: str
    size_bytes: int
    target_bytes: int

    @property
    def trim_bytes(self) -> int:
        return self.size_bytes - self.target_bytes


@dataclass(frozen=True)
class BudgetCheckResult:
    """Outcome of :func:`check_artifact_budgets`.

    ``oversized_files`` lists artifacts above ``max_file_bytes``, largest first
    (ties by path). ``truncations`` lists every artifact whose recommended
    size is below its current size, sorted by path.
    """

    file_count: int
    total_bytes: int
    max_file_bytes: int
    max_total_bytes: int
    oversized_files: tuple[str, ...]
    total_excess_bytes: int
    truncations: tuple[TruncationTarget, ...]

    @property
    def within_budget(self) -> bool:
        return not self.oversized_files and self.total_excess_bytes == 0

    @property
    def bytes_to_trim(self) -> int:
        return sum(truncation.trim_bytes for truncation in self.truncations)


def check_artifact_budgets(
    file_sizes: Mapping[str, int],
    *,
    max_file_bytes: int,
    max_total_bytes: int,
) -> BudgetCheckResult:
    """Check ``file_sizes`` (path -> bytes) against per-file and total budgets.

    Raises :class:`TypeError` or :class:`ValueError` for a non-mapping input,
    empty or non-string paths, and sizes or budgets that are not
    non-negative integers.
    """
    _check_budget("max_file_bytes", max_file_bytes)
    _check_budget("max_total_bytes", max_total_bytes)
    if not isinstance(file_sizes, Mapping):
        raise TypeError("file_sizes must be a mapping of path to size in bytes")
    for path, size in file_sizes.items():
        if not isinstance(path, str) or not path:
            raise ValueError(f"artifact path must be a non-empty string, got {path!r}")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"size of {path!r} must be an int, got {size!r}")
        if size < 0:
            raise ValueError(f"size of {path!r} must be >= 0, got {size!r}")

    total_bytes = sum(file_sizes.values())
    oversized = sorted(
        (path for path, size in file_sizes.items() if size > max_file_bytes),
        key=lambda path: (-file_sizes[path], path),
    )
    targets = _truncation_targets(file_sizes, max_file_bytes, max_total_bytes)
    truncations = tuple(
        TruncationTarget(path=path, size_bytes=file_sizes[path], target_bytes=targets[path])
        for path in sorted(file_sizes)
        if targets[path] < file_sizes[path]
    )
    return BudgetCheckResult(
        file_count=len(file_sizes),
        total_bytes=total_bytes,
        max_file_bytes=max_file_bytes,
        max_total_bytes=max_total_bytes,
        oversized_files=tuple(oversized),
        total_excess_bytes=max(0, total_bytes - max_total_bytes),
        truncations=truncations,
    )


def _check_budget(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def _truncation_targets(sizes: Mapping[str, int], max_file_bytes: int, max_total_bytes: int) -> dict[str, int]:
    capped = {path: min(size, max_file_bytes) for path, size in sizes.items()}
    if sum(capped.values()) <= max_total_bytes:
        return capped

    def filled(level: int) -> int:
        return sum(min(size, level) for size in capped.values())

    # Highest common level whose filled total fits; filled(0) == 0 always fits.
    low, high = 0, max_file_bytes
    while low < high:
        mid = (low + high + 1) // 2
        if filled(mid) <= max_total_bytes:
            low = mid
        else:
            high = mid - 1

    targets = {path: min(size, low) for path, size in capped.items()}
    # The leftover is smaller than the number of artifacts above ``low``,
    # otherwise ``low + 1`` would also have fitted.
    leftover = max_total_bytes - filled(low)
    for path in sorted(path for path, size in capped.items() if size > low)[:leftover]:
        targets[path] += 1
    return targets
