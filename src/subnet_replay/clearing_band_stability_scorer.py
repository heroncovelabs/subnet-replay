"""Clearing-price band stability scorer across replay epochs (pure stdlib).

Each replay epoch clears a market inside a price band ``[low, high]``. This
module scores, per band, how stable that band stays across consecutive
epochs, using only deterministic spread and flip counts.

Input records
-------------
``bands`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other fields are ignored.

``band_id``
    Non-empty string naming the band (for example a subnet or market).
``epoch``
    Non-negative ``int`` epoch index. Each ``(band_id, epoch)`` pair may
    appear only once; records may arrive in any order.
``low`` / ``high``
    Finite, non-negative ``int``, ``float`` or ``Decimal`` prices with
    ``low <= high``. Floats are converted through their shortest ``repr`` so
    ``0.1`` is exactly ``Decimal("0.1")``.

Metrics
-------
Epochs of a band are ordered by ascending ``epoch``; the midpoint of an epoch
is ``(low + high) / 2`` and its width is ``high - low``.

``midpoint_spread``
    ``max(midpoint) - min(midpoint)`` over the band's epochs.
``width_spread``
    ``max(width) - min(width)`` over the band's epochs.
``flip_count``
    Number of direction reversals of the midpoint between consecutive epochs.
    Unchanged midpoints carry no direction and are skipped, so ``up, flat,
    down`` counts as one flip.
``stability_score``
    ``1 / (1 + spread_ratio + flip_ratio)`` in ``(0, 1]``, where
    ``spread_ratio`` is ``midpoint_spread / mean_midpoint`` (zero when the
    spread is zero) and ``flip_ratio`` is ``flip_count / (epoch_count - 2)``,
    the share of possible reversals that happened (zero below three epochs).
    A band that never moves scores exactly ``1``.

Spreads are exact :class:`decimal.Decimal` values; ratios and the score use a
local context of :data:`DIVISION_PRECISION` significant digits, so results
never depend on the caller's global decimal context.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "ClearingBandStabilityScore",
    "scoreClearingBandStability",
]

#: Significant digits kept when a ratio or score is divided.
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_ONE = Decimal(1)
_TWO = Decimal(2)
_MISSING = object()


@dataclass(frozen=True)
class ClearingBandStabilityScore:
    """Stability of one clearing-price band across its replay epochs."""

    band_id: str
    epoch_count: int
    first_epoch: int
    last_epoch: int
    midpoint_spread: Decimal
    width_spread: Decimal
    flip_count: int
    stability_score: Decimal


def scoreClearingBandStability(
    bands: Iterable[Any],
) -> tuple[ClearingBandStabilityScore, ...]:
    """Score every band in ``bands``, returned in ascending ``band_id`` order.

    An empty ``bands`` yields an empty tuple.

    Raises :class:`TypeError` when ``bands`` is not an iterable of mappings
    or objects, or when a field has the wrong type. Raises
    :class:`ValueError` for missing fields, empty band identifiers, negative
    epochs, duplicate ``(band_id, epoch)`` pairs, or negative, non-finite or
    inverted (``low > high``) prices.
    """
    grouped = _parse(bands)
    return tuple(
        _score(band_id, sorted(grouped[band_id].items()))
        for band_id in sorted(grouped)
    )


def _score(
    band_id: str, epochs: list[tuple[int, tuple[Decimal, Decimal]]]
) -> ClearingBandStabilityScore:
    midpoints = [_EXACT.divide(_EXACT.add(low, high), _TWO) for _, (low, high) in epochs]
    widths = [_EXACT.subtract(high, low) for _, (low, high) in epochs]
    midpoint_spread = _EXACT.subtract(max(midpoints), min(midpoints))
    flip_count = _count_flips(midpoints)

    spread_ratio = _ZERO
    if midpoint_spread:
        # A non-zero spread over non-negative prices implies a positive mean.
        total = _ZERO
        for midpoint in midpoints:
            total = _EXACT.add(total, midpoint)
        mean_midpoint = _DIVIDE.divide(total, Decimal(len(midpoints)))
        spread_ratio = _DIVIDE.divide(midpoint_spread, mean_midpoint)
    flip_ratio = _ZERO
    if len(epochs) >= 3:
        flip_ratio = _DIVIDE.divide(Decimal(flip_count), Decimal(len(epochs) - 2))

    return ClearingBandStabilityScore(
        band_id=band_id,
        epoch_count=len(epochs),
        first_epoch=epochs[0][0],
        last_epoch=epochs[-1][0],
        midpoint_spread=midpoint_spread,
        width_spread=_EXACT.subtract(max(widths), min(widths)),
        flip_count=flip_count,
        stability_score=_DIVIDE.divide(
            _ONE, _DIVIDE.add(_ONE, _DIVIDE.add(spread_ratio, flip_ratio))
        ),
    )


def _count_flips(midpoints: list[Decimal]) -> int:
    """Count sign changes between consecutive non-zero midpoint moves."""
    directions = [
        1 if current > previous else -1
        for previous, current in zip(midpoints, midpoints[1:])
        if current != previous
    ]
    return sum(1 for a, b in zip(directions, directions[1:]) if a != b)


def _parse(bands: Any) -> dict[str, dict[int, tuple[Decimal, Decimal]]]:
    if bands is None or isinstance(bands, (str, bytes, Mapping)):
        raise TypeError(
            f"bands must be an iterable of mappings or objects, got {type(bands).__name__}"
        )
    try:
        items = list(bands)
    except TypeError:
        raise TypeError(
            f"bands must be an iterable of mappings or objects, got {type(bands).__name__}"
        ) from None

    grouped: dict[str, dict[int, tuple[Decimal, Decimal]]] = {}
    for index, record in enumerate(items):
        if record is None or isinstance(
            record, (str, bytes, bytearray, int, float, complex, Decimal)
        ):
            raise TypeError(
                f"record {index} must be a mapping or object, got {type(record).__name__}"
            )
        band_id = _band_id(record, index)
        epoch = _epoch(record, index)
        low = _price(record, "low", index)
        high = _price(record, "high", index)
        if low > high:
            raise ValueError(f"record {index}: low {low} exceeds high {high}")
        epochs = grouped.setdefault(band_id, {})
        if epoch in epochs:
            raise ValueError(f"record {index}: duplicate epoch {epoch} for band {band_id!r}")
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
        raise TypeError(f"record {index}: band_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"record {index}: band_id must be a non-empty string")
    return value


def _epoch(record: Any, index: int) -> int:
    value = _field(record, "epoch", index)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"record {index}: epoch must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"record {index}: epoch must be non-negative, got {value}")
    return value


def _price(record: Any, name: str, index: int) -> Decimal:
    value = _field(record, name, index)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"record {index}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    price = Decimal(value)
    if not price.is_finite():
        raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
    if price < 0:
        raise ValueError(f"record {index}: {name} must be non-negative, got {value!r}")
    # Normalize signed zeros so a -0 price compares and prints as 0.
    return _ZERO if price == 0 else price
