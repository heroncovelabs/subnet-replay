"""Build a pass-rate matrix of Graded outcomes (pure stdlib).

Each row is a mapping with:

* ``language`` (non-empty str, whitespace stripped)
* ``size_class`` (non-empty str, whitespace stripped)
* ``category`` (non-empty str, verification category, whitespace stripped)
* ``passed`` (bool)

Rows are grouped per ``(language, size_class, category)``. Output is sorted
and therefore deterministic regardless of input order. Works the same for
public repo and private repo outcomes.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["HeatmapCell", "buildEvalCategoryHeatmap"]


@dataclass(frozen=True)
class HeatmapCell:
    """Counts for one ``(language, size_class, category)`` group."""

    language: str
    size_class: str
    category: str
    total: int
    passed: int

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total


def _label(row: Mapping[str, Any], key: str, index: int) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"row {index}: {key} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str, str], list[int]]:
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("rows must be an iterable of mappings")
    counts: dict[tuple[str, str, str], list[int]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index}: must be a mapping, got {type(row).__name__}")
        key = (
            _label(row, "language", index),
            _label(row, "size_class", index),
            _label(row, "category", index),
        )
        passed = row.get("passed")
        if not isinstance(passed, bool):
            raise ValueError(f"row {index}: passed must be a bool, got {passed!r}")
        entry = counts.setdefault(key, [0, 0])
        entry[0] += 1
        entry[1] += passed
    return counts


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _rate(passed: int, total: int) -> str:
    return "n/a" if total == 0 else f"{passed / total * 100:.2f}%"


def _table(cells: list[HeatmapCell]) -> str:
    header = ["language", "size class", "category", "total", "passed", "failed", "pass rate"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for c in cells:
        values = [_escape(c.language), _escape(c.size_class), _escape(c.category),
                  c.total, c.passed, c.failed]
        lines.append("| " + " | ".join(map(str, values)) + f" | {_rate(c.passed, c.total)} |")
    total = sum(c.total for c in cells)
    passed = sum(c.passed for c in cells)
    values = ["**overall**", "", "", total, passed, total - passed]
    lines.append("| " + " | ".join(map(str, values)) + f" | {_rate(passed, total)} |")
    return "\n".join(lines) + "\n"


def buildEvalCategoryHeatmap(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Group Graded ``rows`` by language, size class and category.

    Returns ``{"cells": [...], "table": str}``; cells are sorted by
    ``(language, size_class, category)`` and the Markdown table ends with an
    overall line (``n/a`` pass rate when there are no rows).

    Raises :class:`TypeError` if ``rows`` is not an iterable of mappings and
    :class:`ValueError` for a malformed row.
    """
    counts = _parse(rows)
    cells = [
        HeatmapCell(lang, size, cat, total, passed)
        for (lang, size, cat), (total, passed) in sorted(counts.items())
    ]
    return {"cells": cells, "table": _table(cells)}
