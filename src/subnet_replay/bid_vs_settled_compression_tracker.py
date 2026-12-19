"""Bid-versus-settled compression tracker for miner job auctions.

Pure Python standard library with exact :class:`decimal.Decimal` arithmetic.
For every job the tracker compares the bid reserve (the maximum amount a
requester was willing to pay) with the amount actually settled, and measures
how far the settled amount compressed away from the reserve.

Input records
-------------
``records`` is any iterable whose items are mappings or objects exposing the
fields below.  A field is read from a mapping key or, failing that, from an
attribute of the same name.  Any other keys (for example private requester
metadata) are ignored and never reach the result.

``job_id``
    Non-empty string uniquely identifying the job.  Duplicate identifiers are
    rejected.
``bid_reserve``
    Finite non-negative ``int``, ``float`` or ``Decimal``.  Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``settled_amount``
    Finite non-negative ``int``, ``float`` or ``Decimal``; must not exceed
    ``bid_reserve``.

Per-job metrics
---------------
``absolute_compression``
    Exact ``bid_reserve - settled_amount``.
``compression_pct``
    ``absolute_compression / bid_reserve * 100`` rounded with
    :data:`ROUNDING` to :data:`PERCENT_PRECISION` decimal places, computed in
    a local decimal context so results do not depend on the caller's global
    decimal context.  ``None`` when ``bid_reserve`` is zero, because a
    percentage of nothing is undefined; a zero-reserve job must also settle at
    zero and therefore has zero absolute compression.
``below_median`` / ``above_median``
    Whether ``compression_pct`` lies below or above the median of the
    cohort's percent compressions; both are ``False`` when ``compression_pct``
    is ``None``.

Median and outliers
-------------------
The reported ``median_compression_pct`` is the median of ``compression_pct``
values across all jobs that have one (``None`` when there are none),
computed exactly over the rounded percentages.  Percent compression is
treated as an *outlier* when it deviates from that median by more than
``outlier_threshold`` times the median absolute deviation (MAD) of
``compression_pct`` values, i.e. when
``abs(compression_pct - median) > outlier_threshold * MAD``.  Jobs without a
percent compression are never outliers and contribute to neither the median
nor the MAD.

When the MAD is zero (a single job, a single distinct value, or a majority
tied at one value) the band collapses onto the median and no record is
flagged.  Otherwise a record lying farther than the threshold from the
median, outside the symmetric ``[median - k * MAD, median + k * MAD]`` band,
is flagged.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DEFAULT_OUTLIER_THRESHOLD",
    "PERCENT_PRECISION",
    "ROUNDING",
    "BidSettlement",
    "track_bid_settlement_compression",
]

#: Decimal places kept when rounding ``compression_pct``.
PERCENT_PRECISION = 6
#: Rounding mode applied when quantizing ``compression_pct``.
ROUNDING = ROUND_HALF_UP
#: Default number of median absolute deviations beyond which a value is an outlier.
DEFAULT_OUTLIER_THRESHOLD = Decimal("3.5")

_MISSING = object()
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_TWO = Decimal(2)

# Decimal addition, subtraction, multiplication and division are exact for any
# decimal operands given sufficient precision; a huge context keeps aggregates
# independent of the caller's global decimal context and rounding mode.
_EXACT = decimal.Context(prec=decimal.MAX_PREC, rounding=ROUNDING)
# Percentages are divided (and immediately quantized) at a bounded precision
# so repeating decimals never exhaust memory; 28 significant digits leaves a
# wide margin over the 6 decimal places kept by PERCENT_PRECISION.
_PERCENT_CONTEXT = decimal.Context(prec=2 * PERCENT_PRECISION + 16, rounding=ROUNDING)
_QUANTUM = Decimal(1).scaleb(-PERCENT_PRECISION)


@dataclass(frozen=True)
class BidSettlement:
    """Compression metrics for one job auction, with cohort-relative flags."""

    job_id: str
    bid_reserve: Decimal
    settled_amount: Decimal
    absolute_compression: Decimal
    compression_pct: Decimal | None
    median_compression_pct: Decimal | None = None
    outlier: bool = False
    below_median: bool = False
    above_median: bool = False


def track_bid_settlement_compression(
    records: Iterable[Any], *, outlier_threshold: Decimal | int | float = DEFAULT_OUTLIER_THRESHOLD
) -> list[BidSettlement]:
    """Return one :class:`BidSettlement` per job record, in input order.

    ``outlier_threshold`` is the non-negative number of median absolute
    deviations beyond which a job's percent compression is flagged as an
    outlier.  It defaults to :data:`DEFAULT_OUTLIER_THRESHOLD`; ``0`` flags
    every job whose percent compression differs from the cohort median once
    the MAD is non-zero.

    An empty ``records`` yields an empty list.  Raises :class:`TypeError` when
    ``records`` is not an iterable of mappings or objects, when the threshold
    or an amount is not a number, and :class:`ValueError` for a non-finite or
    negative threshold, missing fields, invalid or duplicate job identifiers,
    negative or non-finite amounts, or a settled amount above the bid reserve.
    """
    threshold = _threshold(outlier_threshold)
    parsed = _parse(records)

    raw: list[tuple[str, Decimal, Decimal, Decimal, Decimal | None]] = []
    for job_id, reserve, settled in parsed:
        absolute = _EXACT.subtract(reserve, settled)
        raw.append((job_id, reserve, settled, absolute, _percent(absolute, reserve)))

    percentages = sorted(pct for *_, pct in raw if pct is not None)
    if percentages:
        median_pct: Decimal | None = _median(percentages)
        # Deviations are signed when collected, so their magnitudes are
        # taken before computing the median absolute deviation.
        mad: Decimal | None = _median(
            [_EXACT.abs(-_EXACT.subtract(pct, median_pct)) for pct in percentages]
        )
    else:
        median_pct = None
        mad = None

    results: list[BidSettlement] = []
    for job_id, reserve, settled, absolute, pct in raw:
        if pct is None or median_pct is None or mad is None:
            below = above = outlier = False
        else:
            below = pct < median_pct
            above = pct > median_pct
            distance = _EXACT.abs(-_EXACT.subtract(pct, median_pct))
            if mad == 0:
                outlier = False
            else:
                outlier = distance > _EXACT.multiply(threshold, mad)
        results.append(
            BidSettlement(
                job_id=job_id,
                bid_reserve=reserve,
                settled_amount=settled,
                absolute_compression=absolute,
                compression_pct=pct,
                median_compression_pct=median_pct,
                outlier=outlier,
                below_median=below,
                above_median=above,
            )
        )
    return results


def _parse(records: Any) -> list[tuple[str, Decimal, Decimal]]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        )
    try:
        items = list(records)
    except TypeError:
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        ) from None

    parsed: list[tuple[str, Decimal, Decimal]] = []
    seen: set[str] = set()
    for index, record in enumerate(items):
        _check_record(record, index)
        job_id = _identifier(record, index)
        if job_id in seen:
            raise ValueError(f"record {index}: duplicate job_id {job_id!r}")
        seen.add(job_id)
        reserve = _amount(record, "bid_reserve", index)
        settled = _amount(record, "settled_amount", index)
        if settled > reserve:
            raise ValueError(
                f"record {index}: settled_amount {settled} exceeds bid_reserve {reserve}"
            )
        parsed.append((job_id, reserve, settled))
    return parsed


def _check_record(record: Any, index: int) -> None:
    if isinstance(record, Mapping):
        return
    if record is None or isinstance(record, (str, bytes, bytearray)) or isinstance(
        record, (int, float, complex, Decimal, bool)
    ):
        raise TypeError(f"record {index} must be a mapping or object, got {type(record).__name__}")


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    return getattr(record, name, _MISSING)


def _identifier(record: Any, index: int) -> str:
    value = _field(record, "job_id", index)
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field 'job_id'")
    if not isinstance(value, str):
        raise TypeError(f"record {index}: job_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"record {index}: job_id must be a non-empty string")
    return value


def _amount(record: Any, name: str, index: int) -> Decimal:
    value = _field(record, name, index)
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"record {index}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        amount = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"record {index}: {name} must be a number, got {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"record {index}: {name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"record {index}: {name} must be non-negative, got {value!r}")
    # Normalize signed zeros so a settled 0 and a reserve 0 compare equal.
    return _ZERO if amount == 0 else amount


def _threshold(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"outlier_threshold must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"outlier_threshold must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        threshold = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"outlier_threshold must be a number, got {value!r}") from None
    if not threshold.is_finite():
        raise ValueError(f"outlier_threshold must be finite, got {value!r}")
    if threshold < 0:
        raise ValueError(f"outlier_threshold must be non-negative, got {value!r}")
    return threshold


def _percent(absolute: Decimal, reserve: Decimal) -> Decimal | None:
    if reserve == 0:
        return None
    # Division and quantization share a bounded context (28 significant
    # digits for the default precision), so the result never depends on the
    # caller's global decimal context.
    ratio = _PERCENT_CONTEXT.divide(_EXACT.multiply(absolute, _HUNDRED), reserve)
    return ratio.quantize(_QUANTUM, rounding=ROUNDING, context=_PERCENT_CONTEXT)


def _median(ordered: list[Decimal]) -> Decimal:
    values = sorted(ordered)
    count = len(values)
    middle = count // 2
    if count % 2:
        return values[middle]
    return _EXACT.divide(_EXACT.add(values[middle - 1], values[middle]), _TWO)
