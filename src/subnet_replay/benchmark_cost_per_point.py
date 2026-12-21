"""Cost per benchmark point for Graded benchmark evaluations (pure stdlib).

Compares the cost per benchmark point of Graded benchmark items using only
the settled costs published in the public repo.  Private repo quotes, reserve
or margin inputs, and any other unpublished amounts are never read or
inferred, so a comparison is always reproducible from published numbers.

A benchmark *item* is one evaluated benchmark task or check.  Each item is a
mapping or an object exposing the fields below (a field is read from a mapping
key or, failing that, from an attribute of the same name; any other keys, for
example private repo notes, are ignored and never reach the result):

``item_id``
    Non-empty string naming the item; surrounding whitespace is stripped and
    the name is case-sensitive.  Identifiers must be unique within one
    comparison.  When an item omits ``item_id``, the 0-based position of the
    item is used instead, which keeps anonymous benchmark rows comparable.
``settled_cost``
    Finite non-negative ``int``, ``float`` or ``Decimal``: the cost actually
    settled for the item.  Only published settled costs are read; quoted,
    reserved or otherwise unpublished amounts are never inferred.  Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``passed``
    Non-bool integer: the deterministic pass count of the item, either ``0``
    (not passed) or ``1`` (passed).  Any other count (``-1``, ``2``, ...) is
    rejected because an item carries at most one benchmark point, which keeps
    pass counts deterministic and free of weighting.

Per-item metrics
----------------
``passed_item`` (``bool``)
    True when the pass count is ``1``.
``cost_per_point``
    The settled cost of the item spread over its benchmark point, i.e.
    ``settled_cost / passed`` when the item passed (its pass count is ``1``)
    and ``None`` when it failed.  A failed item earns no benchmark point;
    its settled cost is still reported and still counts in every total.

Comparison summary
------------------
:func:`compare_cost_per_point` accepts the items of one benchmark comparison
and returns a frozen :class:`CostPerPointReport` row structure with:

``items``
    Every :class:`BenchmarkPoint` in input order.
``passed_count`` / ``failed_count``
    Number of items that passed or failed.
``points``
    Total benchmark points, i.e. the summed pass counts.
``total_settled_cost``
    Exact sum of every item's settled cost, failed items included.
``total_pass_cost``
    Exact sum of the settled cost of the passed items only.
``mean_cost_per_point``
    ``total_pass_cost / points`` in the :data:`DIVISION_PRECISION` context, or
    ``None`` when no item passed; the same value as the aggregate cost per
    point.
``aggregate_cost_per_point``
    Alias property of :attr:`CostPerPointReport.mean_cost_per_point`.
``best_item_id`` / ``worst_item_id``
    Identifiers of the passed items with the lowest and highest item cost per
    point; the first such item in input order wins a tie, and both are
    ``None`` when no item passed.
``cheapest_item``
    The passed item with the lowest cost per point, or ``None`` without one.
``ranked``
    Passed items ordered by ascending item cost per point with ties broken by
    ascending ``item_id``, so the cheapest benchmark point comes first.
``by_id``
    Mapping of ``item_id`` to its :class:`BenchmarkPoint`, in input order.
``cost_per_point_reduction(other)``
    Fractional cost-per-point reduction relative to ``other``,
    ``(other - self) / other``, rounded once to :data:`DIVISION_PRECISION`
    significant digits; positive means ``self`` costs less per benchmark
    point.  ``None`` when either side has no cost per point.  Raises
    :class:`TypeError` for a value that is not a :class:`CostPerPointReport`
    or mapping of its summary fields, and :class:`ValueError` for a
    non-positive ``other`` cost per point.
``to_dict`` / ``to_json``
    A JSON-friendly mapping (costs as plain decimal text, ``None`` kept) and
    canonical JSON text (sorted keys, two-space indent, trailing newline).
:func:`render_cost_per_point_table` renders the items as a deterministic
Markdown table followed by the summary and the external sign-off
"The Ormas team"; identical inputs always produce byte-identical text.

All sums are exact and computed in a context that never rounds.  Identical
items always yield identical results whatever the caller's global decimal
context, precision or rounding mode.
"""
from __future__ import annotations

import decimal
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "SIGN_OFF",
    "CostPerPointReport",
    "BenchmarkPoint",
    "compare_cost_per_point",
    "render_cost_per_point_table",
]

#: Significant digits kept when dividing a settled cost by benchmark points.
DIVISION_PRECISION = 28

#: Sign-off attached to external text produced by this module.
SIGN_OFF = "The Ormas team"

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(
    prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
_ZERO = Decimal(0)
_MISSING = object()
_NA = "n/a"


@dataclass(frozen=True)
class BenchmarkPoint:
    """Settled cost and deterministic pass count of one benchmark item.

    ``settled_cost`` is the published cost actually settled for the item and
    ``passed`` its non-bool pass count (``0`` or ``1``); both are validated
    on construction.  ``item_id`` is a non-empty string (whitespace stripped)
    naming the item.  :attr:`cost_per_point` is ``settled_cost / passed``
    (that is, ``settled_cost``) for a passed item and ``None`` for a failed
    one, so a failed item never contributes a benchmark point.
    """

    item_id: str
    settled_cost: Decimal
    passed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "item_id", _item_id(self.item_id))
        object.__setattr__(self, "settled_cost", _cost(self.settled_cost, "settled_cost"))
        object.__setattr__(self, "passed", _pass_count(self.passed, "passed"))

    @property
    def passed_item(self) -> bool:
        """True when the item passed and earned its benchmark point."""
        return self.passed == 1

    @property
    def cost_per_point(self) -> Decimal | None:
        """Settled cost per benchmark point, or ``None`` when the item failed."""
        return self.settled_cost if self.passed_item else None

    def to_dict(self) -> dict[str, Any]:
        """Return the item as a JSON-friendly mapping of decimal text."""
        return {
            "item_id": self.item_id,
            "settled_cost": _plain(self.settled_cost),
            "passed": self.passed,
            "passed_item": self.passed_item,
            "cost_per_point": _optional_plain(self.cost_per_point),
        }


@dataclass(frozen=True)
class CostPerPointReport:
    """Deterministic comparison of benchmark cost per point for one benchmark."""

    items: tuple[BenchmarkPoint, ...]
    passed_count: int
    failed_count: int
    points: int
    total_settled_cost: Decimal
    total_pass_cost: Decimal
    mean_cost_per_point: Decimal | None
    best_item_id: str | None
    worst_item_id: str | None
    ranked: tuple[BenchmarkPoint, ...]

    def __iter__(self) -> Iterator[BenchmarkPoint]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: Any) -> Any:
        return self.items[index]

    @property
    def aggregate_cost_per_point(self) -> Decimal | None:
        """Aggregate cost per benchmark point, or ``None`` without any point."""
        return self.mean_cost_per_point

    @property
    def cheapest_item(self) -> BenchmarkPoint | None:
        """The passed item with the lowest cost per point, if any."""
        return self.ranked[0] if self.ranked else None

    def by_id(self) -> dict[str, BenchmarkPoint]:
        """Mapping of ``item_id`` to its :class:`BenchmarkPoint`, in input order."""
        return {item.item_id: item for item in self.items}

    def cost_per_point_reduction(self, other: Any) -> Decimal | None:
        """Fractional cost-per-point reduction of ``self`` relative to ``other``.

        ``(other_cost - self_cost) / other_cost`` rounded once to
        :data:`DIVISION_PRECISION` significant digits, so a positive value
        means ``self`` costs less per benchmark point than ``other``.
        ``other`` may be another :class:`CostPerPointReport` or a mapping with
        a ``mean_cost_per_point`` entry holding a finite non-negative number
        or decimal text, or ``None``.  Returns ``None`` when either side has
        no cost per point; raises :class:`ValueError` when ``other`` costs
        nothing per point (a ratio over zero is undefined) and
        :class:`TypeError` for a malformed ``other``.
        """
        other_cost = _other_mean_cost(other)
        if self.mean_cost_per_point is None or other_cost is None:
            return None
        if other_cost == _ZERO:
            raise ValueError("other mean_cost_per_point must be strictly positive, got 0")
        return _DIVIDE.divide(_EXACT.subtract(other_cost, self.mean_cost_per_point), other_cost)

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as a JSON-friendly mapping of decimal text."""
        return {
            "item_count": len(self.items),
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "points": self.points,
            "total_settled_cost": _plain(self.total_settled_cost),
            "total_pass_cost": _plain(self.total_pass_cost),
            "mean_cost_per_point": _optional_plain(self.mean_cost_per_point),
            "best_item_id": self.best_item_id,
            "worst_item_id": self.worst_item_id,
            "items": [item.to_dict() for item in self.items],
        }

    def to_json(self) -> str:
        """Return canonical JSON text (sorted keys, two-space indent, trailing newline)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False) + "\n"


def _item_id(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"item_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"item_id must be a non-empty string, got {value!r}")
    return value.strip()


def _number(value: Any, name: str) -> Decimal:
    """Validate one numeric field and return it as an exact finite ``Decimal``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    try:
        # Decimal parsing is exact and never depends on the caller's context.
        amount = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    # Normalize signed zeros so ``Decimal("-0") == Decimal("0")``.
    return _ZERO if amount == _ZERO else amount


def _cost(value: Any, name: str) -> Decimal:
    amount = _number(value, name)
    if amount < _ZERO:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return amount


def _pass_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value


def _plain(value: Decimal) -> str:
    """Plain fixed-point decimal text (never exponent notation)."""
    return format(value, "f")


def _optional_plain(value: Decimal | None) -> str | None:
    return None if value is None else _plain(value)


def _other_mean_cost(other: Any) -> Decimal | None:
    if isinstance(other, CostPerPointReport):
        return other.mean_cost_per_point
    if isinstance(other, Mapping):
        if "mean_cost_per_point" not in other:
            raise ValueError("other mapping is missing 'mean_cost_per_point'")
        return _optional_cost(other["mean_cost_per_point"], "mean_cost_per_point")
    raise TypeError(f"other must be a CostPerPointReport or mapping, got {type(other).__name__}")


def _optional_cost(value: Any, name: str) -> Decimal | None:
    """Accept ``None``, a number or decimal text (as written by :meth:`to_dict`)."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except decimal.InvalidOperation:
            raise ValueError(f"{name} must be a number, got {value!r}") from None
        if not amount.is_finite():
            raise ValueError(f"{name} must be finite, got {value!r}")
        if amount < _ZERO:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
        return _ZERO if amount == _ZERO else amount
    return _cost(value, name)


def _is_record_like(record: Any) -> bool:
    if isinstance(record, Mapping):
        return True
    # Strings, byte strings, numbers and sequences are not attribute-bearing
    # records either.
    if record is None or isinstance(
        record, (str, bytes, bytearray, int, float, complex, Decimal, bool, list, tuple, set, frozenset)
    ):
        return False
    return True


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    return getattr(record, name, _MISSING)


def _parse_item(record: Any, index: int) -> BenchmarkPoint:
    if isinstance(record, BenchmarkPoint):
        return record
    if not _is_record_like(record):
        raise TypeError(f"item {index} must be a mapping or object, got {type(record).__name__}")
    where = f"item {index}"
    raw_id = _field(record, "item_id")
    item_id: Any = str(index) if raw_id is _MISSING or raw_id is None else raw_id
    settled = _field(record, "settled_cost")
    if settled is _MISSING:
        raise ValueError(f"{where}: missing required field 'settled_cost'")
    passed = _field(record, "passed")
    if passed is _MISSING:
        raise ValueError(f"{where}: missing required field 'passed'")
    try:
        return BenchmarkPoint(item_id=item_id, settled_cost=settled, passed=passed)
    except (TypeError, ValueError) as error:
        raise type(error)(f"{where}: {error}") from None


def _parse_items(items: Any) -> list[BenchmarkPoint]:
    if items is None or isinstance(
        items, (str, bytes, bytearray, Mapping, int, float, complex, Decimal, bool)
    ):
        raise TypeError(f"items must be an iterable of items, got {type(items).__name__}")
    try:
        raw_items = list(items)
    except TypeError:
        raise TypeError(f"items must be an iterable of items, got {type(items).__name__}") from None

    parsed: list[BenchmarkPoint] = []
    seen: set[str] = set()
    for index, record in enumerate(raw_items):
        point = _parse_item(record, index)
        if point.item_id in seen:
            raise ValueError(f"item {index}: duplicate item_id {point.item_id!r}")
        seen.add(point.item_id)
        parsed.append(point)
    return parsed


def compare_cost_per_point(items: Iterable[Any]) -> CostPerPointReport:
    """Compare benchmark cost per point across the items of one benchmark.

    ``items`` is any iterable of :class:`BenchmarkPoint` instances, mappings
    or objects exposing ``settled_cost`` and ``passed`` (and optionally
    ``item_id``).  Returns a :class:`CostPerPointReport`; an empty ``items``
    yields an empty report whose cost per point is ``None`` and whose totals
    are zero.

    Raises :class:`TypeError` when ``items`` is not an iterable of items, when
    an item is not a mapping or object, or when a cost or pass count has the
    wrong type; raises :class:`ValueError` for missing fields, empty or
    duplicate identifiers, negative or non-finite costs, or pass counts other
    than ``0`` or ``1``.  Input records are never mutated.
    """
    parsed = _parse_items(items)

    total_settled = _ZERO
    total_pass = _ZERO
    points = 0
    for point in parsed:
        total_settled = _EXACT.add(total_settled, point.settled_cost)
        if point.passed_item:
            total_pass = _EXACT.add(total_pass, point.settled_cost)
            points += 1

    passed_items = [point for point in parsed if point.passed_item]
    ranked = tuple(
        sorted(passed_items, key=lambda point: (point.settled_cost, point.item_id))
    )
    mean_cost = None if points == 0 else _DIVIDE.divide(total_pass, Decimal(points))

    best_id = worst_id = None
    if passed_items:
        # ``min`` and ``max`` keep the first extreme element, so the earliest
        # item in input order wins a tie for the lowest or highest cost.
        best_id = min(passed_items, key=lambda point: point.settled_cost).item_id
        worst_id = max(passed_items, key=lambda point: point.settled_cost).item_id

    return CostPerPointReport(
        items=tuple(parsed),
        passed_count=points,
        failed_count=len(parsed) - points,
        points=points,
        total_settled_cost=total_settled,
        total_pass_cost=total_pass,
        mean_cost_per_point=mean_cost,
        best_item_id=best_id,
        worst_item_id=worst_id,
        ranked=ranked,
    )


def _cell(text: str) -> str:
    collapsed = " ".join(text.split())
    return collapsed.replace("\\", "\\\\").replace("|", "\\|")


def render_cost_per_point_table(
    report: CostPerPointReport | Iterable[Any], *, title: str = "Cost per benchmark point"
) -> str:
    """Render a cost-per-point comparison as a deterministic Markdown table.

    ``report`` is normally the :class:`CostPerPointReport` returned by
    :func:`compare_cost_per_point`; any other iterable is compared first.
    The text is a level-two ``title`` heading, a table with one row per item
    in input order, three summary lines (passed points, total settled cost
    and cost per benchmark point), and the external sign-off "The Ormas
    team".  Identical inputs always yield byte-identical output ending with a
    newline.  Raises :class:`TypeError` for a non-string title and the same
    errors as :func:`compare_cost_per_point` for malformed items.
    """
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    rows = report if isinstance(report, CostPerPointReport) else compare_cost_per_point(report)
    heading = _cell(title) if title.strip() else "Cost per benchmark point"

    lines = [
        f"## {heading}",
        "",
        "| item | settled cost | passed | cost per point |",
        "| --- | ---: | ---: | ---: |",
    ]
    for point in rows.items:
        per_point = _NA if point.cost_per_point is None else _plain(point.cost_per_point)
        lines.append(
            f"| {_cell(point.item_id)} | {_plain(point.settled_cost)} | "
            f"{point.passed} | {per_point} |"
        )
    mean = _NA if rows.mean_cost_per_point is None else _plain(rows.mean_cost_per_point)
    lines += [
        "",
        f"- **Passed points:** {rows.points} of {len(rows.items)}",
        f"- **Total settled cost:** {_plain(rows.total_settled_cost)}",
        f"- **Cost per benchmark point:** {mean}",
        "",
        f"-- {SIGN_OFF}",
    ]
    return "\n".join(lines) + "\n"
