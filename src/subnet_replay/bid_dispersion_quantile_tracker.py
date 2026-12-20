"""Bid dispersion quantile tracker for replay windows (pure stdlib).

For every replay window the tracker summarises the submitted bids with
deterministic quantile estimates and compares the window's spread with the
previous window's spread, flagging whether bids are widening or narrowing.

Input
-----
``bidsByWindow`` is either a mapping of window identifier to bids (windows
are processed in the mapping's iteration order) or an iterable of
``(window_id, bids)`` pairs (processed in sequence order).

``window_id``
    Non-empty string. Duplicate identifiers are rejected.
``bids``
    Iterable (not a string or mapping) of finite, non-negative ``int``,
    ``float`` or ``Decimal`` values. Floats are converted through their
    shortest ``repr`` so ``0.1`` is exactly ``Decimal("0.1")``. A window may be
    empty, in which case its quantiles are ``None``.

Quantiles
---------
Quantiles use linear interpolation between closest ranks over the sorted bids
(the "type 7" estimator): for quantile ``q`` over ``n`` bids the position is
``q * (n - 1)`` and the value interpolates the two neighbouring order
statistics. With :class:`~decimal.Decimal` arithmetic in an exact local context
the estimates are exact and independent of input order and of the caller's
global decimal context.

Dispersion and trend
--------------------
``iqr`` is ``p75 - p25``. ``iqr_change`` is the window's ``iqr`` minus the
previous window's ``iqr``; ``trend`` is :data:`WIDENING` when that change
exceeds ``tolerance``, :data:`NARROWING` when it is below ``-tolerance`` and
:data:`STABLE` otherwise. The first window, and any window where either it or
its predecessor has no bids, has ``iqr_change`` and ``trend`` set to ``None``.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

__all__ = [
    "NARROWING",
    "STABLE",
    "WIDENING",
    "DispersionQuantile",
    "trackBidDispersion",
]

WIDENING = "widening"
NARROWING = "narrowing"
STABLE = "stable"

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)
_P10 = Decimal("0.1")
_P25 = Decimal("0.25")
_P50 = Decimal("0.5")
_P75 = Decimal("0.75")
_P90 = Decimal("0.9")


@dataclass(frozen=True)
class DispersionQuantile:
    """Quantile summary of one replay window's bids and its spread trend."""

    window_id: str
    bid_count: int
    p10: Decimal | None
    p25: Decimal | None
    median: Decimal | None
    p75: Decimal | None
    p90: Decimal | None
    iqr: Decimal | None
    iqr_change: Decimal | None
    trend: str | None


def trackBidDispersion(
    bidsByWindow: Mapping[str, Iterable[Any]] | Iterable[tuple[str, Iterable[Any]]],
    *,
    tolerance: Decimal | int | float = 0,
) -> list[DispersionQuantile]:
    """Return one :class:`DispersionQuantile` per window, in window order.

    ``tolerance`` is the non-negative absolute IQR change that still counts as
    :data:`STABLE`. An empty input yields an empty list. Raises
    :class:`TypeError` when the input, a window or a bid has the wrong type,
    and :class:`ValueError` for blank or duplicate window identifiers,
    malformed pairs, or negative or non-finite bids or tolerance.
    """
    limit = _number(tolerance, "tolerance")
    results: list[DispersionQuantile] = []
    previous_iqr: Decimal | None = None
    for window_id, bids in _windows(bidsByWindow):
        if bids:
            ordered = sorted(bids)
            p25 = _quantile(ordered, _P25)
            p75 = _quantile(ordered, _P75)
            iqr: Decimal | None = _EXACT.subtract(p75, p25)
            p10, median, p90 = (_quantile(ordered, q) for q in (_P10, _P50, _P90))
        else:
            p10 = p25 = median = p75 = p90 = iqr = None
        if iqr is None or previous_iqr is None:
            change: Decimal | None = None
            trend: str | None = None
        else:
            change = _EXACT.subtract(iqr, previous_iqr)
            trend = WIDENING if change > limit else NARROWING if change < _EXACT.minus(limit) else STABLE
        results.append(
            DispersionQuantile(
                window_id=window_id,
                bid_count=len(bids),
                p10=p10,
                p25=p25,
                median=median,
                p75=p75,
                p90=p90,
                iqr=iqr,
                iqr_change=change,
                trend=trend,
            )
        )
        previous_iqr = iqr
    return results


def _windows(source: Any) -> list[tuple[str, list[Decimal]]]:
    if isinstance(source, Mapping):
        pairs: Iterable[Any] = source.items()
    elif source is None or isinstance(source, (str, bytes, bytearray)) or not isinstance(source, Iterable):
        raise TypeError(
            f"bidsByWindow must be a mapping or an iterable of (window_id, bids) pairs, "
            f"got {type(source).__name__}"
        )
    else:
        pairs = source

    windows: list[tuple[str, list[Decimal]]] = []
    seen: set[str] = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"window {index} must be a (window_id, bids) pair, got {pair!r}")
        window_id, bids = pair
        if not isinstance(window_id, str):
            raise TypeError(f"window {index}: window_id must be a string, got {type(window_id).__name__}")
        if not window_id.strip():
            raise ValueError(f"window {index}: window_id must be a non-empty string")
        if window_id in seen:
            raise ValueError(f"window {index}: duplicate window_id {window_id!r}")
        seen.add(window_id)
        if isinstance(bids, (str, bytes, bytearray, Mapping)) or not isinstance(bids, Iterable):
            raise TypeError(f"window {window_id!r}: bids must be an iterable of numbers, got {type(bids).__name__}")
        windows.append((window_id, [_number(bid, f"window {window_id!r}: bid") for bid in bids]))
    return windows


def _number(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    # Normalize signed zeros so -0 and 0 report identically.
    return _ZERO if number == 0 else number


def _quantile(ordered: list[Decimal], q: Decimal) -> Decimal:
    position = _EXACT.multiply(q, len(ordered) - 1)
    lower = int(position)
    fraction = _EXACT.subtract(position, lower)
    if fraction == 0:
        return ordered[lower]
    gap = _EXACT.subtract(ordered[lower + 1], ordered[lower])
    return _EXACT.add(ordered[lower], _EXACT.multiply(gap, fraction))
