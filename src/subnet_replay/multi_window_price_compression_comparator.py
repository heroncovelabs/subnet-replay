"""Compare price compression ratios across multiple time windows (pure stdlib).

A *window* is one reporting period of auction prices.  For every window the
comparator computes the window's **compression ratio** -- the fraction of a
reference price that was compressed away in the settlement price::

    compression_ratio = (reference_price - settled_price) / reference_price
                      = 1 - settled_price / reference_price

``reference_price`` is the price quoted before the auction (the bid reserve)
and ``settled_price`` is the price that actually cleared.  A ratio of ``0``
means the settlement paid the full reference price, ``1`` means settlement was
completely compressed to zero, and negative values mean the settlement cleared
*above* the reference price (decompression).  The ratio is computed with
exact :class:`~decimal.Decimal` arithmetic in a context of
:data:`DIVISION_PRECISION` significant digits, so identical inputs always
yield identical results whatever the caller's global decimal context.

Input windows
-------------
``windows`` is any iterable whose items are :class:`WindowCompression`
instances, mappings, or objects exposing the same public fields.  A field is
read from a mapping key or, failing that, from an attribute of the same name.
Any other keys (for example private requester metadata) are ignored and never
reach the result.

``window_id``
    Non-empty, non-blank string naming the window.  Windows are reported in
    input order, so callers keep their chronological order explicitly.
``reference_price``
    Finite, strictly positive ``int``, ``float`` or ``Decimal``: the
    pre-auction reference price.  Floats are converted through their shortest
    ``repr`` so ``0.1`` is exactly ``Decimal("0.1")``.  A zero reference price
    is rejected because a compression ratio over it is undefined.
``settled_price``
    Finite non-negative ``int``, ``float`` or ``Decimal``: the price that
    actually settled.  It may exceed ``reference_price`` (a negative ratio)
    but may not be negative.

Compression metrics
-------------------
``price_delta``
    Exact ``reference_price - settled_price``.
``compression_ratio``
    ``price_delta / reference_price``, rounded once to
    :data:`DIVISION_PRECISION` significant digits with :data:`ROUNDING` in a
    local decimal context.
``compression_pct``
    ``compression_ratio * 100`` quantized to :data:`PERCENT_PRECISION`
    decimal places with :data:`ROUNDING`.

Compression deltas
------------------
The **overall compression ratio** of a cohort is the reference-price-weighted
mean of the window ratios, computed exactly over the inputs::

    overall_ratio = sum(reference_price_i - settled_price_i)
                    / sum(reference_price_i)

so it always lies between the smallest and largest window ratio and equals
the ratio of the summed amounts.  ``overall_compression_pct`` is that ratio
quantized like a window percentage, and ``overall_price_delta`` is the exact
total ``sum(reference_price - settled)``.

``delta`` (per window)
    ``compression_ratio - overall_compression_ratio``: how far the window sits
    from the cohort's overall ratio.  Positive means the window compressed
    *more* than the cohort overall.
``delta_pct`` (per window)
    ``compression_pct - overall_compression_pct``: the same distance in
    percentage points.
``delta_vs_previous_ratio`` / ``delta_vs_previous_pct``
    The signed change from the immediately preceding window in input order
    (zero for the first window), i.e. a sequential window-over-window delta.

An empty ``windows`` yields an empty report whose overall ratios are ``None``
and whose totals are zero.

:func:`compareMultiWindowPriceCompression` returns a frozen
:class:`MultiWindowCompressionReport` holding the per-window
:class:`WindowCompression` rows (with their deltas filled in) in input order
and the overall metrics.  The report behaves like the tuple of rows it holds
(iteration, indexing, length, equality) and also exposes ``by_window()``,
``max_compression``, ``min_compression``, ``max_delta_window``,
``min_delta_window``, ``window_delta_pcts`` and ``to_dict()``.
:func:`compare_multi_window_price_compression` is a snake_case alias for the
same function.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "PERCENT_PRECISION",
    "ROUNDING",
    "WindowCompression",
    "MultiWindowCompressionReport",
    "compareMultiWindowPriceCompression",
    "compare_multi_window_price_compression",
]

#: Significant digits kept for a compression ratio.
DIVISION_PRECISION = 28
#: Decimal places kept when rounding a compression percentage.
PERCENT_PRECISION = 6
#: Rounding mode applied to ratios and percentages.
ROUNDING = ROUND_HALF_UP

_MISSING = object()
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_QUANTUM = Decimal(1).scaleb(-PERCENT_PRECISION)

# Additions, subtractions and multiplications never round in this context for
# any magnitude, whatever the caller's global decimal context, precision,
# rounding mode or exponent range.
_EXACT = decimal.Context(
    prec=decimal.MAX_PREC, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
# Ratios are divided at a bounded precision (far wider than PERCENT_PRECISION)
# so repeating decimals never exhaust memory.  Percentages reuse the same
# bounded-precision slots, so a price many orders of magnitude away from its
# reference still quantizes cleanly.
_DIVIDE = decimal.Context(
    prec=DIVISION_PRECISION, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
_PERCENT_CONTEXT = decimal.Context(
    prec=2 * PERCENT_PRECISION + 16,
    rounding=ROUNDING,
    Emax=decimal.MAX_EMAX,
    Emin=decimal.MIN_EMIN,
)

_NOT_A_WINDOW = (
    str,
    bytes,
    bytearray,
    bool,
    int,
    float,
    complex,
    Decimal,
    list,
    tuple,
    set,
    frozenset,
    type(None),
)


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


def _price(value: Any, name: str) -> Decimal:
    amount = _number(value, name)
    if amount < _ZERO:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return amount


def _window_id(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"window_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("window_id must be a non-empty string")
    return value


def _ratio(price_delta: Decimal, reference: Decimal) -> Decimal:
    """``price_delta / reference`` rounded once to :data:`DIVISION_PRECISION` digits."""
    return _DIVIDE.divide(price_delta, reference)


def _pct(ratio: Decimal) -> Decimal:
    """``ratio * 100`` quantized to :data:`PERCENT_PRECISION` decimal places."""
    percent = _PERCENT_CONTEXT.multiply(ratio, _HUNDRED)
    return percent.quantize(_QUANTUM, rounding=ROUNDING, context=_PERCENT_CONTEXT)


def _plain(value: Decimal) -> str:
    """Plain fixed-point decimal text (never exponent notation)."""
    return format(value, "f")


def _optional_number(value: Any, name: str) -> Decimal | None:
    if value is None:
        return None
    return _number(value, name)


@dataclass(frozen=True)
class WindowCompression:
    """Price compression metrics of one time window.

    ``price_delta``, ``compression_ratio`` and ``compression_pct`` are derived
    from ``reference_price`` and ``settled_price`` on construction; any values
    supplied for them are ignored.  ``delta`` and ``delta_pct`` are the
    window's signed distance from the cohort's overall compression ratio and
    percentage; they stay ``None`` on an input instance and are filled in for
    every row returned by :func:`compareMultiWindowPriceCompression`.
    ``delta_vs_previous_ratio`` and ``delta_vs_previous_pct`` are the signed
    changes from the immediately preceding window in input order and are zero
    for the first window.
    """

    window_id: str
    reference_price: Decimal
    settled_price: Decimal
    price_delta: Decimal = _ZERO
    compression_ratio: Decimal = _ZERO
    compression_pct: Decimal = _ZERO
    delta: Decimal | None = None
    delta_pct: Decimal | None = None
    delta_vs_previous_ratio: Decimal = _ZERO
    delta_vs_previous_pct: Decimal = _ZERO

    def __post_init__(self) -> None:
        object.__setattr__(self, "window_id", _window_id(self.window_id))
        reference = _price(self.reference_price, "reference_price")
        if reference == _ZERO:
            raise ValueError("reference_price must be strictly positive, got 0")
        settled = _price(self.settled_price, "settled_price")
        object.__setattr__(self, "reference_price", reference)
        object.__setattr__(self, "settled_price", settled)
        price_delta = _EXACT.subtract(reference, settled)
        ratio = _ratio(price_delta, reference)
        object.__setattr__(self, "price_delta", price_delta)
        object.__setattr__(self, "compression_ratio", ratio)
        object.__setattr__(self, "compression_pct", _pct(ratio))
        object.__setattr__(self, "delta", _optional_number(self.delta, "delta"))
        object.__setattr__(self, "delta_pct", _optional_number(self.delta_pct, "delta_pct"))
        previous_ratio = _number(self.delta_vs_previous_ratio, "delta_vs_previous_ratio")
        previous_pct = _number(self.delta_vs_previous_pct, "delta_vs_previous_pct")
        object.__setattr__(self, "delta_vs_previous_ratio", previous_ratio)
        object.__setattr__(self, "delta_vs_previous_pct", previous_pct)

    @property
    def compressed(self) -> bool:
        """True when the window settled below its reference price."""
        return self.price_delta > _ZERO

    def to_dict(self) -> dict[str, Any]:
        """Return the window metrics as a JSON-friendly mapping of decimal text."""
        return {
            "window_id": self.window_id,
            "reference_price": _plain(self.reference_price),
            "settled_price": _plain(self.settled_price),
            "price_delta": _plain(self.price_delta),
            "compression_ratio": _plain(self.compression_ratio),
            "compression_pct": _plain(self.compression_pct),
            "delta": None if self.delta is None else _plain(self.delta),
            "delta_pct": None if self.delta_pct is None else _plain(self.delta_pct),
            "delta_vs_previous_ratio": _plain(self.delta_vs_previous_ratio),
            "delta_vs_previous_pct": _plain(self.delta_vs_previous_pct),
        }


@dataclass(frozen=True)
class MultiWindowCompressionReport:
    """Deterministic comparison of compression ratios across several windows.

    ``windows`` keeps the per-window :class:`WindowCompression` rows in input
    order, with ``delta`` and ``delta_pct`` measured against the overall
    ratio.  ``max_delta_window`` and ``min_delta_window`` name the windows with
    the highest and lowest compression ratio (the first one wins a tie).  The
    overall ratios are ``None`` and the totals zero when there are no windows.
    """

    windows: tuple[WindowCompression, ...]
    overall_compression_ratio: Decimal | None
    overall_compression_pct: Decimal | None
    overall_price_delta: Decimal
    total_reference_price: Decimal
    total_settled_price: Decimal
    window_count: int
    max_delta_window: str | None
    min_delta_window: str | None

    def __iter__(self) -> Iterator[WindowCompression]:
        return iter(self.windows)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: Any) -> Any:
        return self.windows[index]

    def __eq__(self, other: object) -> bool:
        if type(other) is tuple:
            return self.windows == other
        if type(other) is MultiWindowCompressionReport:
            return self.windows == other.windows
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.windows)

    def by_window(self) -> dict[str, WindowCompression]:
        """Mapping of ``window_id`` to its row, in input order."""
        return {row.window_id: row for row in self.windows}

    @property
    def max_compression(self) -> WindowCompression | None:
        """The window with the highest compression ratio (first one wins ties)."""
        if not self.windows:
            return None
        return max(self.windows, key=lambda row: row.compression_ratio)

    @property
    def min_compression(self) -> WindowCompression | None:
        """The window with the lowest compression ratio (first one wins ties)."""
        if not self.windows:
            return None
        return min(self.windows, key=lambda row: row.compression_ratio)

    @property
    def window_delta_pcts(self) -> tuple[Decimal, ...]:
        """Per-window ``delta_pct`` values in input order (zero before filling)."""
        return tuple(
            _ZERO if row.delta_pct is None else row.delta_pct for row in self.windows
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-friendly mapping of decimal text."""
        return {
            "window_count": self.window_count,
            "overall_compression_ratio": None
            if self.overall_compression_ratio is None
            else _plain(self.overall_compression_ratio),
            "overall_compression_pct": None
            if self.overall_compression_pct is None
            else _plain(self.overall_compression_pct),
            "overall_price_delta": _plain(self.overall_price_delta),
            "total_reference_price": _plain(self.total_reference_price),
            "total_settled_price": _plain(self.total_settled_price),
            "max_delta_window": self.max_delta_window,
            "min_delta_window": self.min_delta_window,
            "windows": [row.to_dict() for row in self.windows],
        }


def _parse_windows(windows: Any) -> list[WindowCompression]:
    if windows is None or isinstance(windows, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"windows must be an iterable of windows, got {type(windows).__name__}"
        )
    try:
        items = list(windows)
    except TypeError:
        raise TypeError(
            f"windows must be an iterable of windows, got {type(windows).__name__}"
        ) from None

    return [_parse_window(item, index) for index, item in enumerate(items)]


def _parse_window(item: Any, index: int) -> WindowCompression:
    if isinstance(item, WindowCompression):
        return WindowCompression(
            window_id=item.window_id,
            reference_price=item.reference_price,
            settled_price=item.settled_price,
        )
    if isinstance(item, Mapping):
        getter = item.get
        where = f"window {index}"
    elif isinstance(item, _NOT_A_WINDOW):
        raise TypeError(
            f"window {index} must be a mapping or object, got {type(item).__name__}"
        )
    else:
        getter = lambda name: getattr(item, name, _MISSING)  # noqa: E731
        where = f"window {index} ({type(item).__name__})"

    values: dict[str, Any] = {}
    for name in ("window_id", "reference_price", "settled_price"):
        value = getter(name, _MISSING) if isinstance(item, Mapping) else getter(name)
        if value is _MISSING:
            raise ValueError(f"{where}: missing required field {name!r}")
        values[name] = value
    try:
        return WindowCompression(
            window_id=values["window_id"],
            reference_price=values["reference_price"],
            settled_price=values["settled_price"],
        )
    except (TypeError, ValueError) as error:
        raise type(error)(f"{where}: {error}") from None


def compareMultiWindowPriceCompression(windows: Iterable[Any]) -> MultiWindowCompressionReport:
    """Compare price compression ratios across ``windows`` in input order.

    Each window is a :class:`WindowCompression`, a mapping, or an object with
    ``window_id``, ``reference_price`` and ``settled_price``.  Returns a
    :class:`MultiWindowCompressionReport` whose rows carry their compression
    ratio and percentage, the ``delta`` / ``delta_pct`` against the overall
    reference-price-weighted ratio, and the sequential
    ``delta_vs_previous_ratio`` / ``delta_vs_previous_pct``.

    An empty ``windows`` yields an empty report with ``None`` overall ratios
    and zero totals.  Raises :class:`TypeError` when ``windows`` is not an
    iterable of windows or a field has the wrong type, and :class:`ValueError`
    for missing fields, a blank ``window_id``, a non-finite, negative or zero
    ``reference_price``, or a negative or non-finite ``settled_price``.
    """
    rows = _parse_windows(windows)

    total_reference = _ZERO
    total_settled = _ZERO
    total_delta = _ZERO
    for row in rows:
        total_reference = _EXACT.add(total_reference, row.reference_price)
        total_settled = _EXACT.add(total_settled, row.settled_price)
        total_delta = _EXACT.add(total_delta, row.price_delta)

    if rows:
        overall_ratio: Decimal | None = _ratio(total_delta, total_reference)
        overall_pct: Decimal | None = _pct(overall_ratio)
    else:
        overall_ratio = None
        overall_pct = None

    results: list[WindowCompression] = []
    previous_ratio: Decimal | None = None
    previous_pct: Decimal | None = None
    for row in rows:
        assert overall_ratio is not None and overall_pct is not None
        if previous_ratio is None or previous_pct is None:
            vs_previous_ratio = _ZERO
            vs_previous_pct = _ZERO
        else:
            vs_previous_ratio = _EXACT.subtract(row.compression_ratio, previous_ratio)
            vs_previous_pct = _EXACT.subtract(row.compression_pct, previous_pct)
        results.append(
            WindowCompression(
                window_id=row.window_id,
                reference_price=row.reference_price,
                settled_price=row.settled_price,
                delta=_EXACT.subtract(row.compression_ratio, overall_ratio),
                delta_pct=_EXACT.subtract(row.compression_pct, overall_pct),
                delta_vs_previous_ratio=vs_previous_ratio,
                delta_vs_previous_pct=vs_previous_pct,
            )
        )
        previous_ratio = row.compression_ratio
        previous_pct = row.compression_pct

    if results:
        highest = max(results, key=lambda row: row.compression_ratio)
        lowest = min(results, key=lambda row: row.compression_ratio)
        max_delta_window: str | None = highest.window_id
        min_delta_window: str | None = lowest.window_id
    else:
        max_delta_window = None
        min_delta_window = None

    return MultiWindowCompressionReport(
        windows=tuple(results),
        overall_compression_ratio=overall_ratio,
        overall_compression_pct=overall_pct,
        overall_price_delta=total_delta,
        total_reference_price=total_reference,
        total_settled_price=total_settled,
        window_count=len(results),
        max_delta_window=max_delta_window,
        min_delta_window=min_delta_window,
    )


def compare_multi_window_price_compression(
    windows: Iterable[Any],
) -> MultiWindowCompressionReport:
    """Snake-case alias for :func:`compareMultiWindowPriceCompression`."""
    return compareMultiWindowPriceCompression(windows)
