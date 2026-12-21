"""Settled-cost vs wall-time Pareto frontier over anonymized miner slot cohorts (pure stdlib).

Each *cohort* is one anonymized miner slot whose published, settled metrics
are summarised in a single record. A record is a mapping or an object
exposing the fields below; a field is read from a mapping key or, failing
that, from an attribute of the same name. Any other keys are ignored and
never reach the result, and the inputs are never mutated.

``slot_id``
    Non-empty, non-blank string naming the anonymized miner slot. Surrounding
    whitespace is stripped and the name is case-sensitive. Slot identifiers
    must be unique within a frontier.
``settled_cost``
    Finite, strictly positive ``int``, ``float`` or ``Decimal``: the published
    settled cost of the cohort. ``bool`` is rejected. Floats are converted
    through their shortest ``repr``, so ``0.1`` is exactly
    ``Decimal("0.1")`` and none of the comparisons pick up binary
    floating-point noise.
``wall_time_s``
    Finite, strictly positive ``int``, ``float`` or ``Decimal``: the published
    wall time in seconds of the cohort. ``bool`` is rejected and floats are
    converted like ``settled_cost``.

Only those three fields are read, and the calculator never reaches for any
metric that is not published.

Frontier rules
--------------
Smaller settled cost and smaller wall time are both better. Cohort ``b``
*outclasses* cohort ``a`` when it is at least as cheap and at least as fast
while being strictly cheaper or strictly faster::

    b.settled_cost <= a.settled_cost
    b.wall_time_s <= a.wall_time_s
    (b.settled_cost < a.settled_cost or b.wall_time_s < a.wall_time_s)

A cohort joins the Pareto frontier when no *other* cohort outclasses it. A
cohort that ties another on one axis and is worse on the other stays on the
frontier, and cohorts with identical ``(settled_cost, wall_time_s)`` do not
outclass each other, so every one of them is kept.

Comparisons use exact :class:`~decimal.Decimal` arithmetic, so results never
depend on the caller's global decimal context.

Results
-------
:func:`compute_efficiency_pareto_frontier` returns a list of
:class:`ParetoFrontierPoint` ordered by ascending ``settled_cost``, then
ascending ``wall_time_s``, then ascending ``slot_id``: the order never
depends on the order records were supplied in. Because the list starts at
the cheapest point, the wall times of successive frontier points never
increase along it, and they strictly decrease whenever settled costs differ.
:func:`render_pareto_markdown` renders a frontier as a Markdown table.

Raises :class:`TypeError` when ``cohorts`` is not an iterable of mappings or
objects (a string, ``bytes`` or mapping is rejected) or when a field has the
wrong type, and :class:`ValueError` for missing fields, blank or duplicate
slot identifiers, and non-positive or non-finite costs and wall times.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

__all__ = [
    "ParetoFrontierPoint",
    "compute_efficiency_pareto_frontier",
    "render_pareto_markdown",
]

_MISSING = object()


@dataclass(frozen=True)
class ParetoFrontierPoint:
    """One cohort on the settled-cost vs wall-time frontier."""

    slot_id: str
    settled_cost: Decimal
    wall_time_s: Decimal

    def to_dict(self) -> dict[str, Any]:
        """Return the point as a plain dict with a fixed key order."""
        return {
            "slot_id": self.slot_id,
            "settled_cost": float(self.settled_cost),
            "wall_time_s": float(self.wall_time_s),
        }


def compute_efficiency_pareto_frontier(cohorts: Iterable[Any]) -> list[ParetoFrontierPoint]:
    """Return the settled-cost vs wall-time Pareto frontier of ``cohorts``.

    An empty ``cohorts`` yields an empty list. The result is ordered by
    ascending ``settled_cost``, then ``wall_time_s``, then ``slot_id``.
    """
    records = _parse(cohorts)
    ordered = sorted(
        records, key=lambda record: (record.settled_cost, record.wall_time_s, record.slot_id)
    )

    frontier: list[ParetoFrontierPoint] = []
    for position, candidate in enumerate(ordered):
        if any(
            other.settled_cost <= candidate.settled_cost
            and other.wall_time_s <= candidate.wall_time_s
            and (
                other.settled_cost < candidate.settled_cost
                or other.wall_time_s < candidate.wall_time_s
            )
            for other_position, other in enumerate(ordered)
            if other_position != position
        ):
            continue
        frontier.append(
            ParetoFrontierPoint(
                slot_id=candidate.slot_id,
                settled_cost=candidate.settled_cost,
                wall_time_s=candidate.wall_time_s,
            )
        )
    return frontier


def render_pareto_markdown(frontier: Iterable[ParetoFrontierPoint]) -> str:
    """Render ``frontier`` as a Markdown table ending with a newline."""
    lines = [
        "| Slot | Settled cost | Wall time (s) |",
        "| --- | ---: | ---: |",
    ]
    for point in frontier:
        lines.append(
            f"| {_escape_cell(point.slot_id)} | {_format_decimal(point.settled_cost)} "
            f"| {_format_decimal(point.wall_time_s)} |"
        )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class _Record:
    slot_id: str
    settled_cost: Decimal
    wall_time_s: Decimal


def _parse(cohorts: Any) -> list[_Record]:
    if cohorts is None or isinstance(cohorts, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"cohorts must be an iterable of mappings or objects, got {type(cohorts).__name__}"
        )
    try:
        items = list(cohorts)
    except TypeError:
        raise TypeError(
            f"cohorts must be an iterable of mappings or objects, got {type(cohorts).__name__}"
        ) from None

    records: list[_Record] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        if item is None or isinstance(item, (str, bytes, bytearray, int, float, complex, Decimal)):
            raise TypeError(f"cohort {index} must be a mapping or object, got {type(item).__name__}")
        slot_id = _slot_id(_field(item, "slot_id", index), index)
        if slot_id in seen:
            raise ValueError(f"cohort {index}: duplicate slot_id {slot_id!r}")
        seen.add(slot_id)
        settled_cost = _positive(_field(item, "settled_cost", index), "settled_cost", index)
        wall_time_s = _positive(_field(item, "wall_time_s", index), "wall_time_s", index)
        records.append(_Record(slot_id=slot_id, settled_cost=settled_cost, wall_time_s=wall_time_s))
    return records


def _field(item: Any, name: str, index: int) -> Any:
    value = item.get(name, _MISSING) if isinstance(item, Mapping) else getattr(item, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"cohort {index}: missing required field {name!r}")
    return value


def _slot_id(value: Any, index: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"cohort {index}: slot_id must be a string, got {type(value).__name__}")
    slot_id = value.strip()
    if not slot_id:
        raise ValueError(f"cohort {index}: slot_id must be a non-empty string")
    return slot_id


def _positive(value: Any, name: str, index: int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"cohort {index}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cohort {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"cohort {index}: {name} must be finite, got {value!r}")
    if number <= 0:
        raise ValueError(f"cohort {index}: {name} must be positive, got {value!r}")
    return number


def _format_decimal(value: Decimal) -> str:
    """Render ``value`` without exponent notation or trailing zeros."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
