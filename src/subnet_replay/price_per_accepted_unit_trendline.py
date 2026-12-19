"""Price per accepted unit trendline across replay periods (pure stdlib).

A *period* is one point of spend and accepted outcomes.  Each point is given
as a :class:`TracePoint`, a mapping, or an object exposing the same public
attributes:

``period``
    Non-empty string naming the period (for example ``"2026-01"``).
``spend_usd``
    Finite, non-negative total spend in USD.  Accepts ``int``, ``float`` or
    ``Decimal``; floats are converted through their shortest ``repr``, so
    ``0.1`` is exactly ``Decimal("0.1")``.
``accepted_units``
    Non-bool, non-negative ``int`` number of accepted units in the period.
``trend_slope``
    Slope of the least-squares fit over the computed price per accepted
    unit, in USD per accepted unit per step.  It is ``None`` when fewer than
    two periods have a price.  :func:`compute_price_per_accepted_trendline`
    fills it in for every point it returns.
``label``
    Optional display name; defaults to ``period``.

Only these public fields are read: any other mapping keys (for example
private reserve or margin inputs) are ignored and never reach the result or
the rendered text.

``price_per_accepted_unit`` is ``spend_usd / accepted_units``, computed in a
local decimal context with :data:`DIVISION_PRECISION` significant digits so
results do not depend on the caller's global decimal context.  A period that
accepted nothing has no price (``None``); its spend and accepted units are
kept, and it is skipped by the trend fit.

The trend slope is a simple least-squares fit of ``price`` against the
priced points' positions ``x = 0, 1, 2, ...`` in input order.  It is computed
exactly with :class:`fractions.Fraction`; the fitted value at position ``x``
is ``a + b * x`` with ``b = Sxy / Sxx``.  A slope needs at least two priced
points.  When every priced point has the same price the slope is exactly
``Decimal(0)``; otherwise it is rounded once to :data:`SLOPE_PRECISION`
significant digits with ``ROUND_HALF_EVEN``.

:func:`compute_price_per_accepted_trendline` returns one immutable
:class:`TrendPoint` per input point, in input order.
:func:`render_trendline` turns such a sequence into a deterministic plain-text
trendline: a title line, a direction/slope line, a column header, and one
aligned row per period with a text price bar.  Prices print with
:data:`PRICE_DECIMAL_PLACES` fractional digits; a non-zero slope prints with
:data:`SLOPE_DECIMAL_PLACES` fractional digits, or two more when that would
round a small slope to zero.  Identical inputs always produce byte-identical
text.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "SLOPE_PRECISION",
    "PRICE_DECIMAL_PLACES",
    "SLOPE_DECIMAL_PLACES",
    "SPARK_LEVELS",
    "DEFAULT_TITLE",
    "TREND_INCREASING",
    "TREND_DECREASING",
    "TREND_FLAT",
    "TREND_UNKNOWN",
    "TracePoint",
    "TrendPoint",
    "PriceTrendline",
    "compute_price_per_accepted_trendline",
    "render_trendline",
]

#: Significant digits used when dividing spend by accepted units.
DIVISION_PRECISION = 28
#: Significant digits kept for a non-zero least-squares slope.
SLOPE_PRECISION = 28
#: Fractional digits used to print a price.
PRICE_DECIMAL_PLACES = 4
#: Fractional digits used to print a slope that rounds to a plain number.
SLOPE_DECIMAL_PLACES = 4
#: Characters used by text price bars, smallest to largest price.
SPARK_LEVELS = ".:-=+*#@"

DEFAULT_TITLE = "Price per accepted unit trendline"

TREND_INCREASING = "increasing"
TREND_DECREASING = "decreasing"
TREND_FLAT = "flat"
TREND_UNKNOWN = "unknown"

_BAR_WIDTH = 12
_NA = "n/a"
_NO_DATA = "no data"
_MISSING = object()

_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=decimal.ROUND_HALF_EVEN)
_SLOPE = decimal.Context(prec=SLOPE_PRECISION, rounding=decimal.ROUND_HALF_EVEN)


@dataclass(frozen=True)
class TracePoint:
    """Spend and accepted units of one replay period.

    ``spend_usd``, ``accepted_units``, ``period``, ``trend_slope`` and
    ``label`` keep the values given (after validation).  The price is read
    through :attr:`price_per_accepted_unit`.
    """

    period: str
    spend_usd: Decimal
    accepted_units: int
    trend_slope: Decimal | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "period", _period(self.period))
        object.__setattr__(self, "spend_usd", _spend(self.spend_usd))
        object.__setattr__(self, "accepted_units", _accepted_units(self.accepted_units))
        object.__setattr__(self, "trend_slope", _slope(self.trend_slope))
        if self.label is not None:
            object.__setattr__(self, "label", _label(self.label))

    @property
    def display_label(self) -> str:
        """Text used for this point in a rendered trendline."""
        return self.period if self.label is None else self.label

    @property
    def price_per_accepted_unit(self) -> Decimal | None:
        """Spend divided by accepted units, or ``None`` when nothing was accepted."""
        return _price(self.spend_usd, self.accepted_units)

    @property
    def zero_accepted(self) -> bool:
        """True when the period has no accepted units."""
        return self.accepted_units == 0


@dataclass(frozen=True)
class TrendPoint:
    """One period of a computed trendline, in input order.

    ``price_per_accepted_unit`` is rounded to :data:`DIVISION_PRECISION`
    significant digits and is ``None`` when the period accepted no units.
    ``trend_slope`` is shared by every point (``None`` when fewer than two
    points have a price) and ``trend_value`` is the fitted line evaluated at
    the point's ``index`` (``None`` when there is no slope).  ``trend_value``
    of a period without a price is a forecast, not a measured price.
    """

    period: str
    spend_usd: Decimal
    accepted_units: int
    price_per_accepted_unit: Decimal | None
    trend_slope: Decimal | None = None
    label: str | None = None
    index: int = 0
    trend_value: Decimal | None = None

    @property
    def display_label(self) -> str:
        return self.period if self.label is None else self.label

    @property
    def priced(self) -> bool:
        """True when the period has a price per accepted unit."""
        return self.price_per_accepted_unit is not None

    @property
    def zero_accepted(self) -> bool:
        """True when the period has no accepted units."""
        return self.accepted_units == 0


@dataclass(frozen=True)
class PriceTrendline:
    """Result of :func:`compute_price_per_accepted_trendline`.

    Behaves like the tuple of :class:`TrendPoint` rows it holds (iteration,
    indexing, length, equality) and additionally exposes the shared fit:
    ``points``, ``trend_slope``, ``trend_direction``, ``priced_count``,
    ``priced_prices`` and :meth:`render`.
    """

    points: tuple[TrendPoint, ...]

    def __iter__(self):
        return iter(self.points)

    def __len__(self) -> int:
        return len(self.points)

    def __getitem__(self, index):
        return self.points[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PriceTrendline):
            return self.points == other.points
        if isinstance(other, tuple):
            return self.points == other
        return NotImplemented

    @property
    def trend_slope(self) -> Decimal | None:
        """Shared least-squares slope, or ``None`` without two priced points."""
        return self.points[0].trend_slope if self.points else None

    @property
    def trend_direction(self) -> str:
        """One of the ``TREND_*`` constants describing :attr:`trend_slope`."""
        return _direction(self.trend_slope)

    @property
    def priced_count(self) -> int:
        """Number of points that have a price per accepted unit."""
        return sum(1 for point in self.points if point.priced)

    @property
    def priced_prices(self) -> tuple[Decimal, ...]:
        """Prices per accepted unit of the priced points, in input order."""
        return tuple(point.price_per_accepted_unit for point in self.points if point.price_per_accepted_unit is not None)

    def render(self, *, title: str = DEFAULT_TITLE) -> str:
        """Render this trendline with :func:`render_trendline`."""
        return render_trendline(self, title=title)


@dataclass(frozen=True)
class _Input:
    """The public fields read from one input point."""

    period: str
    spend_usd: Decimal
    accepted_units: int
    label: str | None


def compute_price_per_accepted_trendline(
    points: Iterable[TracePoint | Mapping[str, Any]],
) -> PriceTrendline:
    """Compute the price-per-accepted-unit trendline of ``points``.

    Returns a :class:`PriceTrendline` holding one :class:`TrendPoint` per
    input point, in input order, each with its price per accepted unit and
    the shared least-squares ``trend_slope``.

    Raises :class:`TypeError` when ``points`` is not an iterable of points
    (``None``, strings, bytes and mappings are rejected) or for wrongly typed
    values, and :class:`ValueError` for missing fields, blank periods, and
    negative, non-finite or otherwise malformed spend and accepted-unit
    values.  Input records are never mutated.
    """
    if points is None or isinstance(points, (str, bytes, Mapping)):
        raise TypeError(f"points must be an iterable of TracePoints or mappings, got {type(points).__name__}")
    try:
        items = list(points)
    except TypeError:
        raise TypeError(f"points must be an iterable of TracePoints or mappings, got {type(points).__name__}") from None

    inputs = [_input(item, index) for index, item in enumerate(items)]
    return PriceTrendline(tuple(_assemble(inputs)))


def render_trendline(
    points: Sequence[TracePoint | TrendPoint] | Iterable[TracePoint | TrendPoint],
    *,
    title: str = DEFAULT_TITLE,
) -> str:
    """Render ``points`` as a deterministic plain-text trendline ending with a newline.

    ``points`` is normally the result of
    :func:`compute_price_per_accepted_trendline`.  Raises :class:`TypeError`
    for a non-string title, non-iterable points or non-point items.

    The text is a title line, a direction/slope line, a column header and one
    row per period::

        Price per accepted unit trendline
        direction: increasing | slope: +0.1250 USD per accepted unit per period
        period   spend USD  accepted  price USD  trend  dir  bar
        -------  ---------  --------  ---------  -----  ---  ------------
        2026-01      10.00        10     1.0000   1.12   ^              .
        2026-02      12.00         8     1.5000   1.25   ^   @@@@@@@@@@@@
        2026-03      15.00        12     1.2500   1.38   ^         ======
        2026-04       4.00         0        n/a    n/a   ^

    Periods without accepted units show ``n/a`` for the price and an empty
    bar; when there is no slope (fewer than two priced points) the ``trend``
    column and the slope line show ``n/a``.  A single priced point fills its
    whole bar, equal prices share a mid-level bar, and an empty sequence
    renders ``no data`` below the title.  Text taken from inputs has control
    characters replaced by spaces and whitespace collapsed.
    """
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    rows = _trend_rows(points)
    return _render(rows, _clean_text(title))


def _input(point: Any, index: int) -> _Input:
    if isinstance(point, TracePoint):
        return _Input(point.period, point.spend_usd, point.accepted_units, point.label)
    if isinstance(point, Mapping):
        where = f"point {index}"
        getter = point.get
    else:
        where = f"point {index} ({type(point).__name__})"
        getter = lambda name, default: getattr(point, name, default)

    values: dict[str, Any] = {}
    for name in ("period", "spend_usd", "accepted_units"):
        value = getter(name, _MISSING)
        if value is _MISSING:
            raise ValueError(f"{where}: missing required field {name!r}")
        values[name] = value
    label = getter("label", None)
    try:
        return _Input(
            period=_period(values["period"]),
            spend_usd=_spend(values["spend_usd"]),
            accepted_units=_accepted_units(values["accepted_units"]),
            label=None if label is None else _label(label),
        )
    except (TypeError, ValueError) as error:
        raise type(error)(f"{where}: {error}") from None


def _label(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"label must be a string or None, got {type(value).__name__}")
    return _clean_text(value)


def _period(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"period must be a non-empty string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("period must be a non-empty string, got a blank string")
    return _clean_text(value)


def _spend(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"spend_usd must be an int, float or Decimal, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"spend_usd must be finite, got {value!r}")
        value = Decimal(repr(value))
    amount = Decimal(value)
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"spend_usd must be finite and non-negative, got {value!r}")
    return amount


def _accepted_units(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"accepted_units must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"accepted_units must be non-negative, got {value!r}")
    return value


def _slope(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"trend_slope must be a number or None, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"trend_slope must be finite, got {value!r}")
        value = Decimal(repr(value))
    slope = Decimal(value)
    if not slope.is_finite():
        raise ValueError(f"trend_slope must be finite, got {value!r}")
    return slope


def _clean_text(text: str) -> str:
    """Replace control characters by spaces and collapse whitespace runs."""
    printable = "".join(" " if character < " " or character == "\x7f" else character for character in text)
    return " ".join(printable.split())


def _price(spend: Decimal, accepted: int) -> Decimal | None:
    if accepted == 0:
        return None
    return _DIVIDE.divide(spend, Decimal(accepted))


def _assemble(inputs: list[_Input]) -> list[TrendPoint]:
    exact: list[Fraction | None] = [
        None if item.accepted_units == 0 else Fraction(item.spend_usd) / item.accepted_units
        for item in inputs
    ]
    priced = [(index, price) for index, price in enumerate(exact) if price is not None]
    slope, intercept = _fit(priced)
    rounded_slope = None if slope is None else _round_exact(slope, _SLOPE)

    result: list[TrendPoint] = []
    for index, item in enumerate(inputs):
        trend_value = None if slope is None else _round_exact(intercept + slope * index, _SLOPE)
        result.append(
            TrendPoint(
                period=item.period,
                spend_usd=item.spend_usd,
                accepted_units=item.accepted_units,
                price_per_accepted_unit=_price(item.spend_usd, item.accepted_units),
                trend_slope=rounded_slope,
                label=item.label,
                index=index,
                trend_value=trend_value,
            )
        )
    return result


def _fit(priced: list[tuple[int, Fraction]]) -> tuple[Fraction | None, Fraction]:
    """Exact least-squares ``price = intercept + slope * index`` over ``priced``."""
    count = len(priced)
    if count < 2:
        return None, Fraction(0)
    sum_x = sum(index for index, _ in priced)
    sum_y = sum((value for _, value in priced), Fraction(0))
    sum_xx = sum(index * index for index, _ in priced)
    sum_xy = sum((index * value for index, value in priced), Fraction(0))
    denominator = count * sum_xx - sum_x * sum_x
    slope = Fraction(count * sum_xy - sum_x * sum_y, denominator)
    intercept = (sum_y - slope * sum_x) / count
    return slope, intercept


def _round_exact(value: Fraction, context: decimal.Context) -> Decimal:
    """Round an exact rational once, in ``context``, to ``context.prec`` digits."""
    if value == 0:
        return Decimal(0)
    return context.divide(Decimal(value.numerator), Decimal(value.denominator))


def _trend_rows(points: Any) -> list[TracePoint | TrendPoint]:
    if points is None or isinstance(points, (str, bytes, Mapping)):
        raise TypeError(f"points must be an iterable of TracePoint or TrendPoint, got {type(points).__name__}")
    try:
        rows = list(points)
    except TypeError:
        raise TypeError(f"points must be an iterable of TracePoint or TrendPoint, got {type(points).__name__}") from None
    for index, row in enumerate(rows):
        if not isinstance(row, (TracePoint, TrendPoint)):
            raise TypeError(f"point {index} must be a TracePoint or TrendPoint, got {type(row).__name__}")
    return rows


def _direction(slope: Decimal | None) -> str:
    if slope is None:
        return TREND_UNKNOWN
    if slope > 0:
        return TREND_INCREASING
    if slope < 0:
        return TREND_DECREASING
    return TREND_FLAT


def _arrow(slope: Decimal | None) -> str:
    if slope is None:
        return "-"
    if slope > 0:
        return "^"
    if slope < 0:
        return "v"
    return "="


def _fixed(value: Decimal, places: int) -> str:
    """Plain fixed-point text with exactly ``places`` fractional digits."""
    if value == 0:
        return "0." + "0" * places
    step = Decimal(1).scaleb(-places)
    digits = max(1, value.adjusted() + 1)
    with decimal.localcontext() as ctx:
        ctx.prec = max(DIVISION_PRECISION, digits + places + 2)
        rounded = value.quantize(step, rounding=decimal.ROUND_HALF_EVEN)
        text = format(rounded, "f")
        if rounded == 0:
            text = text.lstrip("-")
    return text


def _spend_text(spend: Decimal) -> str:
    """Spend in USD: 2 to 6 fractional digits, trailing zeros beyond 2 trimmed."""
    text = _fixed(spend, 6)
    whole, _, frac = text.partition(".")
    return f"{whole}.{frac.rstrip('0').ljust(2, '0')}"


def _format_slope(slope: Decimal) -> str:
    """Signed slope text: 4 fractional digits, or 6 for a tiny non-zero slope."""
    if slope == 0:
        return "+0.0000"
    text = _fixed(slope, SLOPE_DECIMAL_PLACES)
    if text.lstrip("-").replace(".", "").strip("0") == "":
        text = _fixed(slope, SLOPE_DECIMAL_PLACES + 2)
    return text if text.startswith("-") else "+" + text


def _bars(prices: list[Decimal | None]) -> list[str]:
    """One text bar per period, ``""`` for a period without a price.

    Bars use at most ``_BAR_WIDTH`` cells: every priced bar starts with one
    cell, and its width scales the price's position between the cheapest and
    the dearest priced period.  A single price or a flat series fills every
    priced bar.
    """
    priced = [price for price in prices if price is not None]
    if not priced:
        bars: list[str | None] = []
    elif len(priced) == 1:
        bars = [SPARK_LEVELS[-1] * _BAR_WIDTH]
    elif min(priced) == max(priced):
        bars = [SPARK_LEVELS[len(SPARK_LEVELS) // 2] * _BAR_WIDTH] * len(priced)
    else:
        low = min(priced)
        span = max(priced) - low
        cells = []
        for price in priced:
            fraction = _DIVIDE.divide((price - low) * _BAR_WIDTH, span)
            width = int(fraction.to_integral_value(rounding=decimal.ROUND_HALF_UP))
            cells.append(max(1, min(_BAR_WIDTH, width)))
        longest = max(cells)
        bars = [
            SPARK_LEVELS[min(len(SPARK_LEVELS) - 1, (width - 1) * len(SPARK_LEVELS) // longest)] * width
            for width in cells
        ]
    remaining = iter(bars)
    return ["" if price is None else next(remaining) for price in prices]


def _render(rows: list[TrendPoint | TracePoint], title: str) -> str:
    slope = rows[0].trend_slope if rows else None
    lines = [title]
    if slope is None:
        lines.append(f"direction: {TREND_UNKNOWN} | slope: {_NA}")
    else:
        lines.append(f"direction: {_direction(slope)} | slope: {_format_slope(slope)} USD per accepted unit per period")
    if not rows:
        lines.append(_NO_DATA)
        return "\n".join(lines) + "\n"

    prices = [row.price_per_accepted_unit for row in rows]
    content = [_clean_text(row.display_label) for row in rows]
    spend_text = [_spend_text(row.spend_usd) for row in rows]
    accepted_text = [str(row.accepted_units) for row in rows]
    price_text = [_NA if price is None else _fixed(price, PRICE_DECIMAL_PLACES) for price in prices]
    trend_text = [
        _NA if (value := getattr(row, "trend_value", None)) is None else _fixed(value, 2) for row in rows
    ]
    bars = _bars(prices)
    arrows = [_arrow(slope) for _ in rows]

    headers = ("period", "spend USD", "accepted", "price USD", "trend", "dir", "bar")
    columns = (content, spend_text, accepted_text, price_text, trend_text, arrows, bars)
    widths = [max(len(headers[i]), *(len(cell) for cell in columns[i])) for i in range(len(headers))]
    aligns = ("<", ">", ">", ">", ">", "^", ">")

    def fmt(cells: Sequence[str]) -> str:
        return "  ".join(f"{cell:{align}{width}}" for cell, align, width in zip(cells, aligns, widths)).rstrip()

    lines.append(fmt(headers))
    lines.append(fmt(["-" * width for width in widths]))
    for index in range(len(rows)):
        lines.append(fmt([column[index] for column in columns]))
    return "\n".join(lines) + "\n"
