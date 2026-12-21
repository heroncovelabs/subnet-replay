"""Public clearing-tape price-band analyzer (pure stdlib).

Works strictly from published coarse tape rows of the public repo. For each
tape it computes rolling median settled bands, volume density and sparse-cell
warnings. Nothing from the private repo is read.

Input rows
----------
Each row is a mapping or an object with these fields:

``tape_id``
    Non-empty string naming the tape.
``bucket``
    Non-negative ``int`` coarse time bucket.
``settled_price``
    Finite, non-negative ``int``, ``float`` or ``Decimal``. Floats are
    converted through their shortest ``repr``.
``volume``
    Finite, non-negative ``int``, ``float`` or ``Decimal``.

Several rows may share one ``(tape_id, bucket)`` cell.

Metrics (per cell, ascending ``bucket`` within ascending ``tape_id``)
---------------------------------------------------------------------
``cell_median``
    Median settled price of the rows in the cell.
``volume``
    Total volume of the cell.
``band_median`` / ``band_low`` / ``band_high``
    Median, minimum and maximum of ``cell_median`` over the occupied cells
    whose bucket lies in ``[bucket - window + 1, bucket]``.
``volume_density``
    ``volume`` divided by the total volume of that window (zero when the
    window has no volume), rounded to :data:`DIVISION_PRECISION` digits.
``sparse``
    True when the cell holds fewer than ``min_rows`` rows. A ``warning``
    string is then set, otherwise it is ``None``.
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
    "ClearingTapeCell",
    "analyzeClearingTapeBands",
]

#: Significant digits kept when a division is performed.
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_TWO = Decimal(2)
_MISSING = object()


@dataclass(frozen=True)
class ClearingTapeCell:
    """Band, density and sparsity result for one ``(tape_id, bucket)`` cell."""

    tape_id: str
    bucket: int
    row_count: int
    volume: Decimal
    cell_median: Decimal
    band_median: Decimal
    band_low: Decimal
    band_high: Decimal
    window_cells: int
    volume_density: Decimal
    sparse: bool
    warning: str | None


def analyzeClearingTapeBands(
    rows: Iterable[Any], window: int = 3, min_rows: int = 2
) -> tuple[ClearingTapeCell, ...]:
    """Analyze ``rows`` and return one result per cell in sorted order.

    An empty ``rows`` yields an empty tuple.

    Raises :class:`TypeError` for wrongly typed arguments or fields and
    :class:`ValueError` for ``window`` or ``min_rows`` below 1, missing
    fields, empty ``tape_id``, negative buckets, or negative / non-finite
    prices and volumes.
    """
    for name, value in (("window", window), ("min_rows", min_rows)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")

    grouped = _parse(rows)
    results: list[ClearingTapeCell] = []
    for tape_id in sorted(grouped):
        cells = grouped[tape_id]
        summary = {
            bucket: (len(entries), _median([p for p, _ in entries]), _sum([v for _, v in entries]))
            for bucket, entries in cells.items()
        }
        for bucket in sorted(summary):
            count, cell_median, volume = summary[bucket]
            in_window = [
                summary[b] for b in sorted(summary) if bucket - window < b <= bucket
            ]
            medians = [m for _, m, _ in in_window]
            window_volume = _sum([v for _, _, v in in_window])
            density = _ZERO
            if window_volume:
                density = _DIVIDE.divide(volume, window_volume)
            sparse = count < min_rows
            results.append(
                ClearingTapeCell(
                    tape_id=tape_id,
                    bucket=bucket,
                    row_count=count,
                    volume=volume,
                    cell_median=cell_median,
                    band_median=_median(medians),
                    band_low=min(medians),
                    band_high=max(medians),
                    window_cells=len(in_window),
                    volume_density=density,
                    sparse=sparse,
                    warning=(
                        f"sparse cell: tape {tape_id!r} bucket {bucket} has "
                        f"{count} row(s), fewer than {min_rows}"
                        if sparse
                        else None
                    ),
                )
            )
    return tuple(results)


def _sum(values: list[Decimal]) -> Decimal:
    total = _ZERO
    for value in values:
        total = _EXACT.add(total, value)
    return total


def _median(values: list[Decimal]) -> Decimal:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return _EXACT.divide(_EXACT.add(ordered[mid - 1], ordered[mid]), _TWO)


def _parse(rows: Any) -> dict[str, dict[int, list[tuple[Decimal, Decimal]]]]:
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise TypeError(f"rows must be an iterable of mappings or objects, got {type(rows).__name__}")
    try:
        items = list(rows)
    except TypeError:
        raise TypeError(
            f"rows must be an iterable of mappings or objects, got {type(rows).__name__}"
        ) from None

    grouped: dict[str, dict[int, list[tuple[Decimal, Decimal]]]] = {}
    for index, record in enumerate(items):
        if record is None or isinstance(
            record, (str, bytes, bytearray, int, float, complex, Decimal)
        ):
            raise TypeError(
                f"row {index} must be a mapping or object, got {type(record).__name__}"
            )
        tape_id = _field(record, "tape_id", index)
        if not isinstance(tape_id, str):
            raise TypeError(f"row {index}: tape_id must be a string, got {type(tape_id).__name__}")
        if not tape_id.strip():
            raise ValueError(f"row {index}: tape_id must be a non-empty string")
        bucket = _field(record, "bucket", index)
        if isinstance(bucket, bool) or not isinstance(bucket, int):
            raise TypeError(f"row {index}: bucket must be an int, got {type(bucket).__name__}")
        if bucket < 0:
            raise ValueError(f"row {index}: bucket must be non-negative, got {bucket}")
        price = _number(record, "settled_price", index)
        volume = _number(record, "volume", index)
        grouped.setdefault(tape_id, {}).setdefault(bucket, []).append((price, volume))
    return grouped


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"row {index}: missing required field {name!r}")
    return value


def _number(record: Any, name: str, index: int) -> Decimal:
    value = _field(record, name, index)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"row {index}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"row {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"row {index}: {name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"row {index}: {name} must be non-negative, got {value!r}")
    return _ZERO if number == 0 else number
