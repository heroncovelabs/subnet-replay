"""Deterministic Markdown scorecard export of wave metrics (pure stdlib).

Each wave is one :class:`ScorecardRow` (or a mapping with the same keys):

``wave_id``
    Non-empty string naming the wave; must be unique within one export.
``accepted``
    Non-bool integer ``>= 0``: submissions accepted during the wave.
``spend``
    Finite, non-bool number ``>= 0``: total spend of the wave.
``p95_wall_time_s``
    Finite, non-bool number ``>= 0``: p95 wall time in seconds.
``pass_rate``
    Finite, non-bool number in ``[0, 1]``: fraction of submissions that passed.

:func:`export_markdown_scorecard` renders a level-one heading with the title
followed by a table whose columns are always, in order, :data:`COLUMNS`.
Waves keep their input order and are followed by a bold ``Total`` row:

* ``Accepted`` and ``Spend`` are sums over all waves;
* ``p95 wall time (s)`` is the worst (maximum) wave p95, since percentiles
  cannot be summed;
* ``Pass rate`` is the unweighted mean of the wave pass rates.

With no waves the total row shows ``0``/``0.00`` sums and ``n/a`` for the
p95 and pass rate. Spend and p95 are rendered with two decimals and pass
rates as percentages with one decimal. Free-text cells (wave ids and the
title) are sanitized so they cannot break the table: runs of whitespace,
including newlines, collapse to a single space, and backslash, ``|``, ``<``
and ``>`` are escaped. Identical input always yields byte-identical output.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["COLUMNS", "ScorecardRow", "export_markdown_scorecard", "sanitize_cell"]

COLUMNS: tuple[str, ...] = (
    "Wave",
    "Accepted",
    "Spend",
    "p95 wall time (s)",
    "Pass rate",
)

_FIELDS = ("wave_id", "accepted", "spend", "p95_wall_time_s", "pass_rate")
_WHITESPACE = re.compile(r"\s+")
_ESCAPES = {"\\": "\\\\", "|": "\\|", "<": "&lt;", ">": "&gt;"}
_NOT_AVAILABLE = "n/a"


def sanitize_cell(text: str) -> str:
    """Return ``text`` as a single-line Markdown table cell."""
    collapsed = _WHITESPACE.sub(" ", text).strip()
    return "".join(_ESCAPES.get(char, char) for char in collapsed)


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    # Adding 0.0 folds -0.0 into 0.0 so it never renders as "-0.00".
    return float(value) + 0.0


@dataclass(frozen=True)
class ScorecardRow:
    """Metrics for one wave; see the module docstring for field semantics.

    Values are validated on construction and numeric fields other than
    ``accepted`` are stored as ``float``. Invalid values raise
    :class:`ValueError`.
    """

    wave_id: str
    accepted: int
    spend: float
    p95_wall_time_s: float
    pass_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.wave_id, str) or not sanitize_cell(self.wave_id):
            raise ValueError(f"wave_id must be a non-empty string, got {self.wave_id!r}")
        if isinstance(self.accepted, bool) or not isinstance(self.accepted, int):
            raise ValueError(f"accepted must be an integer, got {self.accepted!r}")
        if self.accepted < 0:
            raise ValueError(f"accepted must be >= 0, got {self.accepted!r}")
        spend = _number(self.spend, "spend")
        if spend < 0:
            raise ValueError(f"spend must be >= 0, got {self.spend!r}")
        p95 = _number(self.p95_wall_time_s, "p95_wall_time_s")
        if p95 < 0:
            raise ValueError(f"p95_wall_time_s must be >= 0, got {self.p95_wall_time_s!r}")
        pass_rate = _number(self.pass_rate, "pass_rate")
        if not 0 <= pass_rate <= 1:
            raise ValueError(f"pass_rate must be between 0 and 1, got {self.pass_rate!r}")
        object.__setattr__(self, "spend", spend)
        object.__setattr__(self, "p95_wall_time_s", p95)
        object.__setattr__(self, "pass_rate", pass_rate)


def _coerce_row(row: Any, index: int) -> ScorecardRow:
    if isinstance(row, ScorecardRow):
        return row
    if not isinstance(row, Mapping):
        raise TypeError(f"row {index}: expected ScorecardRow or mapping, got {type(row).__name__}")
    missing = [name for name in _FIELDS if name not in row]
    if missing:
        raise ValueError(f"row {index}: missing field(s) {', '.join(missing)}")
    return ScorecardRow(**{name: row[name] for name in _FIELDS})


def _table_line(cells: Iterable[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _format_amount(value: float) -> str:
    return f"{value:.2f}"


def _format_rate(value: float) -> str:
    return f"{value * 100:.1f}%"


def export_markdown_scorecard(
    rows: Iterable[ScorecardRow | Mapping[str, Any]], *, title: str
) -> str:
    """Render ``rows`` as a Markdown scorecard headed by ``title``.

    Raises :class:`ValueError` for an empty title, invalid metrics or
    duplicate wave ids, and :class:`TypeError` for rows of an unsupported type.
    """
    if not isinstance(title, str) or not sanitize_cell(title):
        raise ValueError(f"title must be a non-empty string, got {title!r}")

    waves = [_coerce_row(row, index) for index, row in enumerate(rows)]
    seen: set[str] = set()
    for wave in waves:
        if wave.wave_id in seen:
            raise ValueError(f"duplicate wave_id {wave.wave_id!r}")
        seen.add(wave.wave_id)

    lines = [
        f"# {sanitize_cell(title)}",
        "",
        _table_line(COLUMNS),
        _table_line(["---", "---:", "---:", "---:", "---:"]),
    ]
    for wave in waves:
        lines.append(
            _table_line(
                [
                    sanitize_cell(wave.wave_id),
                    str(wave.accepted),
                    _format_amount(wave.spend),
                    _format_amount(wave.p95_wall_time_s),
                    _format_rate(wave.pass_rate),
                ]
            )
        )

    if waves:
        worst_p95 = _format_amount(max(wave.p95_wall_time_s for wave in waves))
        mean_rate = _format_rate(math.fsum(wave.pass_rate for wave in waves) / len(waves))
    else:
        worst_p95 = mean_rate = _NOT_AVAILABLE
    total_cells = [
        "Total",
        str(sum(wave.accepted for wave in waves)),
        _format_amount(math.fsum(wave.spend for wave in waves)),
        worst_p95,
        mean_rate,
    ]
    lines.append(_table_line(f"**{cell}**" for cell in total_cells))
    return "\n".join(lines) + "\n"
