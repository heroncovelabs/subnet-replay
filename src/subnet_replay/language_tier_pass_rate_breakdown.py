"""Break down task pass rates by language and task tier (pure stdlib).

Each row is a mapping with:

* ``language`` (non-empty str, surrounding whitespace is stripped)
* ``tier`` (non-empty str, surrounding whitespace is stripped)
* ``passed`` (bool)

Rows are grouped into one :class:`PassRateCell` per observed
``(language, tier)`` pair. Cells are ordered by ``language`` then ``tier``
and the summary table lists them in the same order followed by an overall
total, so identical inputs always yield identical output regardless of the
order of the rows.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PassRateCell", "breakdownLanguageTierPassRate"]


@dataclass(frozen=True)
class PassRateCell:
    """Pass/fail counts for one ``(language, tier)`` pair."""

    language: str
    tier: str
    total: int
    passed: int

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total


def _require_label(row: Mapping[str, Any], key: str, index: int) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"row {index}: {key} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], list[int]]:
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("rows must be an iterable of mappings")
    counts: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index}: must be a mapping, got {type(row).__name__}")
        language = _require_label(row, "language", index)
        tier = _require_label(row, "tier", index)
        passed = row.get("passed")
        if not isinstance(passed, bool):
            raise ValueError(f"row {index}: passed must be a bool, got {passed!r}")
        total_passed = counts.setdefault((language, tier), [0, 0])
        total_passed[0] += 1
        total_passed[1] += passed
    return counts


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _format_rate(passed: int, total: int) -> str:
    return "n/a" if total == 0 else f"{passed / total * 100:.2f}%"


def _format_table(cells: list[PassRateCell]) -> str:
    header = ["language", "tier", "total", "passed", "failed", "pass rate"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for cell in cells:
        values = [_escape(cell.language), _escape(cell.tier), cell.total, cell.passed, cell.failed]
        lines.append("| " + " | ".join(map(str, values)) + f" | {_format_rate(cell.passed, cell.total)} |")
    total = sum(cell.total for cell in cells)
    passed = sum(cell.passed for cell in cells)
    values = ["**overall**", "", total, passed, total - passed]
    lines.append("| " + " | ".join(map(str, values)) + f" | {_format_rate(passed, total)} |")
    return "\n".join(lines) + "\n"


def breakdownLanguageTierPassRate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Group ``rows`` by ``(language, tier)`` and summarize their pass rates.

    Returns ``{"cells": [...], "table": str}`` where ``cells`` is the list of
    :class:`PassRateCell` sorted by ``(language, tier)`` and ``table`` is a
    Markdown summary with one line per cell plus an overall line (whose pass
    rate is ``n/a`` when there are no rows).

    Raises :class:`TypeError` when ``rows`` is not an iterable of mappings and
    :class:`ValueError` for a malformed row.
    """
    counts = _parse(rows)
    cells = [
        PassRateCell(language, tier, total, passed)
        for (language, tier), (total, passed) in sorted(counts.items())
    ]
    return {"cells": cells, "table": _format_table(cells)}
