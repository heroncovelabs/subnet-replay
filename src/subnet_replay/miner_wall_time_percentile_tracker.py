"""Miner wall-time p50/p90/p95 and acceptance-rate rollups (pure stdlib).

Each record is a mapping with:

``miner``
    Non-empty str identity. It is never reported; it is replaced by a
    neutral slot label ``slot-`` plus 8 hex digits of its SHA-256 digest.
``size_class``
    Non-empty str task size class (for example ``"small"``).
``repo_tier``
    Either ``"public repo"`` or ``"private repo"``.
``wall_time_s``
    Finite, non-negative wall time in seconds.
``accepted``
    Bool: whether the result was Graded as accepted.

Rows are grouped by ``(size_class, repo_tier)`` and then by slot label; a
per-group rollup row with slot ``"all"`` is also produced. Percentiles use
nearest-rank (value at 1-based rank ``ceil(p / 100 * n)``), so they are
observed values. Output is sorted, so input order never matters.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["REPO_TIERS", "ROLLUP_SLOT", "WallTimeRollup", "track_wall_time_percentiles", "render_rollup_md"]

REPO_TIERS = ("public repo", "private repo")
ROLLUP_SLOT = "all"
SLOT_PREFIX = "slot-"
SLOT_HEX_DIGITS = 8


@dataclass(frozen=True)
class WallTimeRollup:
    size_class: str
    repo_tier: str
    slot: str
    count: int
    accepted_count: int
    acceptance_rate: float
    p50_s: float
    p90_s: float
    p95_s: float


def _slot_label(identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return SLOT_PREFIX + digest[:SLOT_HEX_DIGITS]


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def _text(record: Mapping[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"record {index}: {key} must be a non-empty string")
    return value


def _parse(record: Any, index: int) -> tuple[str, str, str, float, bool]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index}: must be a mapping, got {type(record).__name__}")
    slot = _slot_label(_text(record, "miner", index))
    size_class = _text(record, "size_class", index)
    tier = record.get("repo_tier")
    if tier not in REPO_TIERS:
        raise ValueError(f"record {index}: repo_tier must be 'public repo' or 'private repo'")
    if "wall_time_s" not in record:
        raise ValueError(f"record {index}: missing required field 'wall_time_s'")
    wall = record["wall_time_s"]
    if isinstance(wall, bool) or not isinstance(wall, (int, float)):
        raise ValueError(f"record {index}: wall_time_s must be a number")
    if not math.isfinite(wall) or wall < 0:
        raise ValueError(f"record {index}: wall_time_s must be finite and non-negative")
    accepted = record.get("accepted")
    if not isinstance(accepted, bool):
        raise ValueError(f"record {index}: accepted must be a bool")
    return size_class, tier, slot, float(wall), accepted


def _rollup(size_class: str, tier: str, slot: str, samples: list[tuple[float, bool]]) -> WallTimeRollup:
    ordered = sorted(wall for wall, _ in samples)
    accepted = sum(1 for _, ok in samples if ok)
    return WallTimeRollup(
        size_class=size_class,
        repo_tier=tier,
        slot=slot,
        count=len(samples),
        accepted_count=accepted,
        acceptance_rate=accepted / len(samples),
        p50_s=_nearest_rank(ordered, 50),
        p90_s=_nearest_rank(ordered, 90),
        p95_s=_nearest_rank(ordered, 95),
    )


def track_wall_time_percentiles(records: Iterable[Any]) -> list[WallTimeRollup]:
    """Roll ``records`` up per (size class, repo tier, slot) plus a group total.

    Rows are sorted by size class, repo tier, then slot, with the ``"all"``
    rollup first in each group. Raises :class:`TypeError` for a non-iterable
    input or non-mapping record and :class:`ValueError` for a malformed one.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    groups: dict[tuple[str, str], dict[str, list[tuple[float, bool]]]] = {}
    for index, raw in enumerate(records):
        size_class, tier, slot, wall, accepted = _parse(raw, index)
        groups.setdefault((size_class, tier), {}).setdefault(slot, []).append((wall, accepted))

    rows: list[WallTimeRollup] = []
    for (size_class, tier) in sorted(groups):
        by_slot = groups[(size_class, tier)]
        everything = [sample for slot in by_slot for sample in by_slot[slot]]
        rows.append(_rollup(size_class, tier, ROLLUP_SLOT, everything))
        for slot in sorted(by_slot):
            rows.append(_rollup(size_class, tier, slot, by_slot[slot]))
    return rows


def render_rollup_md(rows: Iterable[WallTimeRollup]) -> str:
    """Render ``rows`` as a Markdown table in the given order."""
    header = ["size class", "repo tier", "slot", "count", "acceptance rate", "p50 (s)", "p90 (s)", "p95 (s)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [
            row.size_class,
            row.repo_tier,
            row.slot,
            str(row.count),
            f"{row.acceptance_rate * 100:.2f}%",
            f"{row.p50_s:.3f}",
            f"{row.p90_s:.3f}",
            f"{row.p95_s:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
