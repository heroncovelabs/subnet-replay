"""Public clearing-tape price-band IQR and volatility index (pure stdlib).

The tracker reads *coarse published tape aggregates* only: one observation
per clearing epoch, each carrying the epoch's price band ``[low, high]``.
Those aggregates are public repo data; private repo data is never read.
The tracker never reads order books, individual fills, or requester
identities; any other key (for example private requester metadata) is
ignored and never reaches a result or an error message.

Each observation is a mapping or an object exposing the same public
attributes:

``band_id``
    Non-empty string naming the cleared band (for example ``"sn1"``).
    Surrounding whitespace is stripped; identifiers are case-sensitive and
    each ``(band_id, epoch)`` pair may appear only once.
``epoch``
    Non-negative ``int`` epoch index (``bool`` rejected). Observations of a
    band are ordered by ascending ``epoch`` whatever order they arrive in.
``low`` / ``high``
    Finite, non-negative ``int``, ``float`` or ``Decimal`` band edges with
    ``low <= high``. Floats are converted through their shortest ``repr`` so
    ``0.1`` is exactly ``Decimal("0.1")``.

Per-observation measure
-----------------------
The *midpoint* of an epoch is ``(low + high) / 2``, an exact
:class:`~decimal.Decimal` value computed in an exact local context so it
never depends on the caller's global decimal context. Observations may skip
epoch numbers; a band's midpoints are always taken in epoch order, and
skipped epochs are simply absent.

Per-band measures
-----------------
With ``n`` observations for a band, its midpoints sorted into ascending
order give two type-7 (linear interpolation between closest ranks) quartiles:
for quantile ``q`` the position is ``q * (n - 1)`` over the sorted midpoints.
The *interquartile range* of the band is::

    iqr = p75 - p25

so ``iqr`` is never negative and is zero for a band whose midpoint never
moves, whether that band has one observation or many; a zero value is
normalized to ``Decimal(0)`` so it renders as ``0``. A band whose midpoint
sits at the same value across every epoch is *flat*.

The *volatility* of a band is the exact mean absolute midpoint step between
consecutive epochs of the band::

    step   = abs(midpoint[k] - midpoint[k - 1])
    volatility = sum(steps) / (n - 1)

It is ``None`` for a band with fewer than two observations, because a lone
epoch has no step to measure. A band that never moves has a volatility of
exactly ``0``.

Reporting
---------
Every band yields a :class:`BandVolatilityRow` in ascending ``band_id``
order, so identical inputs always produce identical rows regardless of the
order they were supplied in.

``iqr`` and ``volatility`` are the band's own measures in price units.
``relative_volatility`` is ``volatility / mean_midpoint`` evaluated in a
local context of :data:`DIVISION_PRECISION` significant digits with
``ROUND_HALF_UP`` rounding; it is ``None`` when the band has fewer than two
observations or its mean midpoint is zero, and ``0`` when the volatility is
zero above a positive mean midpoint. ``volatility_index`` is the band's
volatility as a share of the largest volatility across all bands (``None``
when the band has no volatility or that maximum is zero), rounded to
:data:`INDEX_PRECISION` decimal places with ``ROUND_HALF_UP``; the most
volatile band therefore scores exactly ``1`` and every other band scores in
``[0, 1]``.

A band is flagged ``high_volatility`` when its ``volatility`` strictly
exceeds ``high_volatility_threshold``::

    volatility > high_volatility_threshold

The threshold is a non-negative number supplied to the tracker (it defaults
to :data:`DEFAULT_HIGH_VOLATILITY_THRESHOLD`); ``0`` flags every band whose
volatility is positive. Bands with ``volatility`` of ``None`` are never
flagged.

:func:`computeBandVolatilityIndex` returns the rows for every band; the
snake_case :func:`compute_band_volatility_index` is an alias for the same
function. :func:`renderVolatilityIndexMarkdown` renders the rows as a
deterministic Markdown table (``None`` cells read ``-``) in the same
ascending ``band_id`` order.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DEFAULT_HIGH_VOLATILITY_THRESHOLD",
    "DIVISION_PRECISION",
    "INDEX_PRECISION",
    "ROUNDING",
    "BandVolatilityRow",
    "computeBandVolatilityIndex",
    "compute_band_volatility_index",
    "renderVolatilityIndexMarkdown",
]

#: Significant digits kept when a ratio or mean is divided.
DIVISION_PRECISION = 28
#: Decimal places kept when rounding ``volatility_index``.
INDEX_PRECISION = 6
#: Rounding mode applied when a value is quantized.
ROUNDING = ROUND_HALF_UP
#: Default absolute volatility above which a band is flagged.
DEFAULT_HIGH_VOLATILITY_THRESHOLD = Decimal(1)

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUNDING)
_INDEX_CONTEXT = decimal.Context(prec=INDEX_PRECISION + 16, rounding=ROUNDING)
_INDEX_QUANTUM = Decimal(1).scaleb(-INDEX_PRECISION)
_ZERO = Decimal(0)
_TWO = Decimal(2)
_P25 = Decimal("0.25")
_P75 = Decimal("0.75")
_MISSING = object()

_HEADER = (
    "| band_id | observations | iqr | volatility | relative_volatility "
    "| volatility_index | high_volatility |"
)


@dataclass(frozen=True)
class BandVolatilityRow:
    """Interquartile range and volatility of one cleared price band."""

    band_id: str
    observation_count: int
    iqr: Decimal
    volatility: Decimal | None
    relative_volatility: Decimal | None
    volatility_index: Decimal | None
    high_volatility: bool


def computeBandVolatilityIndex(
    observations: Iterable[Any],
    *,
    high_volatility_threshold: Decimal | int | float = DEFAULT_HIGH_VOLATILITY_THRESHOLD,
) -> list[BandVolatilityRow]:
    """Return one :class:`BandVolatilityRow` per band, in ascending ``band_id`` order.

    An empty ``observations`` yields an empty list.

    Raises :class:`TypeError` when ``observations`` is not an iterable of
    mappings or objects, when the threshold or a band edge is not a number,
    and :class:`ValueError` for a negative or non-finite threshold, missing
    fields, a non-string or blank ``band_id``, a negative epoch, a duplicate
    ``(band_id, epoch)`` pair, or a negative, non-finite or inverted
    (``low > high``) band edge.
    """
    limit = _threshold(high_volatility_threshold)
    grouped = _parse(observations)

    measured: list[tuple[str, int, Decimal, Decimal | None, Decimal | None]] = []
    for band_id in sorted(grouped):
        epochs = sorted(grouped[band_id].items())
        midpoints = [
            _EXACT.divide(_EXACT.add(low, high), _TWO) for _, (low, high) in epochs
        ]
        ordered = sorted(midpoints)
        iqr = _EXACT.subtract(_quantile(ordered, _P75), _quantile(ordered, _P25))
        # Normalize a zero spread so it prints as 0 rather than 0.0 or 0.00.
        iqr = _ZERO if iqr == 0 else iqr
        measured.append((band_id, len(epochs), iqr, _volatility(midpoints), _mean(midpoints)))

    volatilities = [volatility for _, _, _, volatility, _ in measured if volatility is not None]
    peak = max(volatilities) if volatilities else _ZERO

    rows: list[BandVolatilityRow] = []
    for band_id, count, iqr, volatility, mean_midpoint in measured:
        relative: Decimal | None = None
        index: Decimal | None = None
        high = False
        if volatility is not None:
            if mean_midpoint:
                if volatility == 0:
                    relative = _ZERO
                else:
                    relative = _DIVIDE.divide(volatility, mean_midpoint)
            if peak:
                index = _DIVIDE.divide(volatility, peak).quantize(
                    _INDEX_QUANTUM, rounding=ROUNDING, context=_INDEX_CONTEXT
                )
            high = volatility > limit
        rows.append(
            BandVolatilityRow(
                band_id=band_id,
                observation_count=count,
                iqr=iqr,
                volatility=volatility,
                relative_volatility=relative,
                volatility_index=index,
                high_volatility=high,
            )
        )
    return rows


#: Snake_case alias for :func:`computeBandVolatilityIndex`.
compute_band_volatility_index = computeBandVolatilityIndex


def renderVolatilityIndexMarkdown(rows: Iterable[BandVolatilityRow]) -> str:
    """Render ``rows`` as a deterministic Markdown table, in the order given.

    Missing values (``None``) render as ``-`` and booleans render as
    ``true``/``false``. Decimal values render in their plain (non-scientific)
    fixed-point form so the output is stable across locales and interpreters.
    """
    lines = [_HEADER, "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        if not isinstance(row, BandVolatilityRow):
            raise TypeError(
                f"rows must hold BandVolatilityRow items, got {type(row).__name__}"
            )
        lines.append(
            "| "
            + " | ".join(
                (
                    row.band_id,
                    str(row.observation_count),
                    _render(row.iqr),
                    _render(row.volatility),
                    _render(row.relative_volatility),
                    _render(row.volatility_index),
                    "true" if row.high_volatility else "false",
                )
            )
            + " |"
        )
    return "\n".join(lines)


def _render(value: Decimal | None) -> str:
    if value is None:
        return "-"
    return f"{value:f}"


def _volatility(midpoints: list[Decimal]) -> Decimal | None:
    """Exact mean absolute midpoint step, or ``None`` below two observations."""
    if len(midpoints) < 2:
        return None
    total = _ZERO
    for previous, current in zip(midpoints, midpoints[1:]):
        total = _EXACT.add(total, _EXACT.abs(_EXACT.subtract(current, previous)))
    if total == 0:
        # A band that never moves has volatility exactly 0 (not 0.0).
        return _ZERO
    return _DIVIDE.divide(total, Decimal(len(midpoints) - 1))


def _mean(midpoints: list[Decimal]) -> Decimal:
    """Mean midpoint in the division context, or ``0`` for an empty list."""
    if not midpoints:
        return _ZERO
    total = _ZERO
    for midpoint in midpoints:
        total = _EXACT.add(total, midpoint)
    return _DIVIDE.divide(total, Decimal(len(midpoints)))


def _quantile(ordered: list[Decimal], q: Decimal) -> Decimal:
    """Type-7 quantile: linear interpolation at position ``q * (n - 1)``."""
    position = _EXACT.multiply(q, len(ordered) - 1)
    lower = int(position)
    fraction = _EXACT.subtract(position, lower)
    if fraction == 0:
        return ordered[lower]
    gap = _EXACT.subtract(ordered[lower + 1], ordered[lower])
    return _EXACT.add(ordered[lower], _EXACT.multiply(gap, fraction))


def _parse(observations: Any) -> dict[str, dict[int, tuple[Decimal, Decimal]]]:
    if observations is None or isinstance(observations, (str, bytes, Mapping)):
        raise TypeError(
            f"observations must be an iterable of mappings or objects, "
            f"got {type(observations).__name__}"
        )
    try:
        items = list(observations)
    except TypeError:
        raise TypeError(
            f"observations must be an iterable of mappings or objects, "
            f"got {type(observations).__name__}"
        ) from None

    grouped: dict[str, dict[int, tuple[Decimal, Decimal]]] = {}
    for index, record in enumerate(items):
        if record is None or isinstance(
            record, (str, bytes, bytearray, int, float, complex, Decimal, bool)
        ):
            raise TypeError(
                f"record {index} must be a mapping or object, got {type(record).__name__}"
            )
        band_id = _band_id(record, index)
        epoch = _epoch(record, index)
        low = _edge(record, "low", index)
        high = _edge(record, "high", index)
        if low > high:
            raise ValueError(f"record {index}: low {low} exceeds high {high}")
        epochs = grouped.setdefault(band_id, {})
        if epoch in epochs:
            raise ValueError(
                f"record {index}: duplicate epoch {epoch} for band {band_id!r}"
            )
        epochs[epoch] = (low, high)
    return grouped


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field {name!r}")
    return value


def _band_id(record: Any, index: int) -> str:
    value = _field(record, "band_id", index)
    if not isinstance(value, str):
        raise TypeError(
            f"record {index}: band_id must be a string, got {type(value).__name__}"
        )
    band_id = value.strip()
    if not band_id:
        raise ValueError(f"record {index}: band_id must be a non-empty string")
    return band_id


def _epoch(record: Any, index: int) -> int:
    value = _field(record, "epoch", index)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"record {index}: epoch must be an int, got {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"record {index}: epoch must be non-negative, got {value}")
    return value


def _edge(record: Any, name: str, index: int) -> Decimal:
    value = _field(record, name, index)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(
            f"record {index}: {name} must be a number, got {type(value).__name__}"
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        edge = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"record {index}: {name} must be a number, got {value!r}") from None
    if not edge.is_finite():
        raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
    if edge < 0:
        raise ValueError(f"record {index}: {name} must be non-negative, got {value!r}")
    # Normalize signed zeros so a -0 edge compares and prints as 0.
    return _ZERO if edge == 0 else edge


def _threshold(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(
            f"high_volatility_threshold must be a number, got {type(value).__name__}"
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"high_volatility_threshold must be finite, got {value!r}"
            )
        value = Decimal(repr(value))
    try:
        threshold = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(
            f"high_volatility_threshold must be a number, got {value!r}"
        ) from None
    if not threshold.is_finite():
        raise ValueError(f"high_volatility_threshold must be finite, got {value!r}")
    if threshold < 0:
        raise ValueError(
            f"high_volatility_threshold must be non-negative, got {value!r}"
        )
    return threshold
