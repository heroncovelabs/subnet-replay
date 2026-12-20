"""Cost variance anomaly detection across settled benchmark waves (pure stdlib).

Each wave is a mapping or an object exposing the fields below (a field is
read from a mapping key or, failing that, from an attribute of the same
name; other keys are ignored and never reach the result):

``wave_id``
    Non-empty string naming the wave (a non-bool integer identifier such as
    one loaded from JSON is also accepted).  Identifiers must be unique.
    Waves are processed in ascending ``wave_id`` order, so the report never
    depends on the order in which the rows were supplied.
``settled_cost``
    Finite non-negative ``int``, ``float`` or ``Decimal``: the cost actually
    settled for the wave.  Floats are compared through their shortest
    ``repr`` (so ``0.1`` means exactly :class:`~decimal.Decimal` ``"0.1"``),
    which keeps the arithmetic exact and free of binary floating-point noise.

Rolling baseline
----------------
Waves are walked in ascending ``wave_id`` order.  For each wave the baseline
is the **median** of the ``window`` settled costs that precede it (the
default window is :data:`DEFAULT_WINDOW`), computed exactly over
:class:`~decimal.Decimal` arithmetic.  Waves with fewer than ``min_history``
predecessors are reported with a ``None`` baseline and are never flagged.

``uncertainty``
    A wave is flagged when it is at least ``threshold`` times its baseline
    away from it::

        abs(settled_cost - baseline) >= threshold * baseline

    With a zero baseline the relative test is undefined, so the deviation is
    compared against the absolute unit :data:`ZERO_BASELINE_UNIT` instead
    (``abs(settled_cost) >= threshold * ZERO_BASELINE_UNIT``).  A deviation
    exactly equal to the bound is flagged; the comparison is not strict.
``pct_deviation``
    A wave is flagged when, with a strictly positive baseline, it satisfies::

        abs(settled_cost - baseline) * 100 >= threshold * baseline

    The percentage is not rounded before the comparison, so there is no
    rounding boundary to trip over.  This mode ignores the baseline magnitude,
    which makes it well suited to thresholds expressed as a percentage such as
    a threshold of ``25`` meaning "25% off baseline".  A zero baseline never
    flags in this mode.

Exactly one criterion applies: ``uncertainty`` by default, or ``pct_deviation``
when requested.  Thresholds are finite non-negative numbers (``Decimal``,
``int`` or ``float``).  Because the comparison is inclusive, a zero threshold
flags every wave that has a positive baseline (in ``pct_deviation`` mode) or
any comparable wave (in ``uncertainty`` mode), including one whose cost equals
its baseline.

Signals
-------
``overspend``
    The flagged wave settled above its baseline.
``underspend``
    The flagged wave settled below its baseline.

Ties are deterministic: waves are ordered by ascending ``wave_id``; flagged
waves are returned in that same order.  Identical inputs always yield
identical reports, and the caller's global decimal context never changes a
result.
"""
from __future__ import annotations

import decimal
import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DEFAULT_THRESHOLD",
    "DEFAULT_WINDOW",
    "MIN_HISTORY",
    "MODES",
    "OVERSPEND",
    "PCT_DEVIATION",
    "PCT_PLACES",
    "ROUNDING",
    "SIGNALS",
    "UNCERTAINTY",
    "UNDERSPEND",
    "ZERO_BASELINE_UNIT",
    "CostVarianceAnomaly",
    "detectCostVarianceAnomalies",
]

#: Rounding mode used for the informational ``deviation_pct`` field.
ROUNDING = ROUND_HALF_UP
#: Decimal places kept when rounding ``deviation_pct``.
PCT_PLACES = 6
#: Rolling baseline size: the number of preceding waves whose settled cost is
#: summarized by the median.
DEFAULT_WINDOW = 5
#: The first few waves only establish the baseline and are never flagged.
MIN_HISTORY = 2
#: Default relative deviation bound, as a fraction of the baseline (``1.0``
#: flags a wave that settled at least ``2x`` its baseline or fell to zero).
DEFAULT_THRESHOLD = Decimal("1.0")
#: Absolute unit ``threshold`` is applied to when the baseline is zero (a
#: relative bound cannot be expressed against a zero baseline): a wave is
#: flagged when ``abs(settled_cost) >= threshold * ZERO_BASELINE_UNIT``.
ZERO_BASELINE_UNIT = Decimal("1.0")

#: Comparison modes; see the module docstring.
UNCERTAINTY = "uncertainty"
PCT_DEVIATION = "pct_deviation"
MODES = (UNCERTAINTY, PCT_DEVIATION)

#: Deviation signals; see the module docstring.
OVERSPEND = "overspend"
UNDERSPEND = "underspend"
SIGNALS = (OVERSPEND, UNDERSPEND)

_MISSING = object()
_ZERO = Decimal(0)
_TWO = Decimal(2)
_HUNDRED = Decimal(100)
_QUANTUM = Decimal(1).scaleb(-PCT_PLACES)

# Every decimal operation goes through an explicit context, so results never
# depend on the caller's global decimal context, precision, rounding mode or
# exponent range.  Additions, subtractions, multiplications and comparisons
# are exact for any magnitude in a context of maximum precision and exponent
# range.
_EXACT = decimal.Context(
    prec=decimal.MAX_PREC, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
# Ratios are divided at a bounded precision (far wider than PCT_PLACES) so
# repeating decimals never exhaust memory, then quantized with ROUNDING.  The
# ~100-digit precision keeps the quantized result independent of the caller's
# context, and the maximal exponent range keeps it independent of the
# caller's Emax/Emin.
_DIVIDE = decimal.Context(
    prec=100, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)


@dataclass(frozen=True)
class CostVarianceAnomaly:
    """One wave whose settled cost deviated beyond the configured threshold.

    ``baseline`` is the rolling median settled cost of the waves that precede
    ``wave_id`` in ascending order; ``deviation`` is the signed
    ``settled_cost - baseline`` (positive for :data:`OVERSPEND`, negative for
    :data:`UNDERSPEND`); ``deviation_pct`` is the signed percentage deviation
    ``deviation / baseline * 100`` rounded half-up to :data:`PCT_PLACES`
    decimal places, or ``None`` when ``baseline`` is zero.
    """

    wave_id: str
    settled_cost: Decimal
    baseline: Decimal
    deviation: Decimal
    deviation_pct: Decimal | None
    signal: str
    threshold: Decimal


def detectCostVarianceAnomalies(
    rows: Iterable[Any],
    threshold: Decimal | int | float = DEFAULT_THRESHOLD,
    *,
    window: int = DEFAULT_WINDOW,
    min_history: int = MIN_HISTORY,
    mode: str = UNCERTAINTY,
) -> list[CostVarianceAnomaly]:
    """Return the waves whose settled cost deviates beyond ``threshold``.

    ``rows`` is an iterable of mappings or objects with ``wave_id`` and
    ``settled_cost``.  Each wave is compared with the rolling median of the
    ``window`` settled costs before it in ascending ``wave_id`` order;
    ``min_history`` preceding waves are required before a comparison is made.
    ``threshold`` is a finite non-negative number: ``uncertainty`` mode flags
    ``abs(settled_cost - baseline) >= threshold * baseline`` (compared with
    ``threshold * ZERO_BASELINE_UNIT`` when the baseline is zero),
    ``pct_deviation`` mode flags
    ``abs(settled_cost - baseline) * 100 >= threshold * baseline`` and never
    flags a zero baseline.

    Flagged waves are returned in ascending ``wave_id`` order.  Raises
    :class:`TypeError` when ``rows`` is not an iterable of mappings or
    objects, when ``threshold``, ``window`` or ``min_history`` is not a
    number, or when an element is not a mapping or object (strings and
    numbers are rejected).  Raises :class:`ValueError` for missing fields, a
    blank or duplicate ``wave_id``, a non-finite or negative ``settled_cost``
    or ``threshold``, ``window < 1``, ``min_history < 1``, or an unknown
    ``mode``.
    """
    bound = _threshold(threshold)
    size = _positive_int("window", window)
    history = _positive_int("min_history", min_history)
    if not isinstance(mode, str):
        raise TypeError(f"mode must be a string, got {type(mode).__name__}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    waves = _parse_rows(rows)
    baselines = _baselines(waves, size, history)

    anomalies: list[CostVarianceAnomaly] = []
    for (_, wave_id, settled), baseline in zip(waves, baselines):
        if baseline is None:
            continue
        deviation = _sub(settled, baseline)
        if not _breaches(deviation, baseline, bound, mode):
            continue
        anomalies.append(
            CostVarianceAnomaly(
                wave_id=wave_id,
                settled_cost=settled,
                baseline=baseline,
                deviation=deviation,
                deviation_pct=_pct(deviation, baseline),
                signal=OVERSPEND if deviation.compare(_ZERO) > 0 else UNDERSPEND,
                threshold=bound,
            )
        )
    return anomalies


def _threshold(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"threshold must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"threshold must be finite, got {value!r}")
    try:
        threshold = _decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"threshold must be finite, got {value!r}") from None
    if not threshold.is_finite():
        raise ValueError(f"threshold must be finite, got {value!r}")
    if threshold < _ZERO:
        raise ValueError(f"threshold must be non-negative, got {value!r}")
    # Normalize signed zeros (-0.0 == 0) so comparisons stay ordinary.
    return _ZERO if threshold == _ZERO else threshold


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return value


def _decimal(value: Any) -> Decimal:
    """Convert an ``int``, ``float`` or ``Decimal`` to an exact ``Decimal``."""
    if isinstance(value, float):
        # Through repr so 0.1 is Decimal("0.1") rather than its binary approximation.
        return Decimal(repr(value))
    return Decimal(value)


def _parse_rows(rows: Any) -> list[tuple[str, Any, Decimal]]:
    """Validate ``rows`` and return ``(sort_key, wave_id, settled_cost)`` tuples.

    The result is sorted by ``wave_id``; ties cannot occur because duplicate
    identifiers are rejected.
    """
    if rows is None or isinstance(rows, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"rows must be an iterable of mappings or objects, got {type(rows).__name__}"
        )
    try:
        items = list(rows)
    except TypeError:
        raise TypeError(
            f"rows must be an iterable of mappings or objects, got {type(rows).__name__}"
        ) from None

    parsed: list[tuple[str, Any, Decimal]] = []
    seen: set[str] = set()
    for index, record in enumerate(items):
        _check_record(record, index)
        wave_id = _wave_id(record, index)
        key = str(wave_id)
        if key in seen:
            raise ValueError(f"record {index}: duplicate wave_id {key!r}")
        seen.add(key)
        parsed.append((key, wave_id, _amount(record, index)))
    return sorted(parsed, key=lambda entry: entry[0])


def _check_record(record: Any, index: int) -> None:
    if isinstance(record, Mapping):
        return
    # Strings, byte strings, numbers and sequences such as lists and tuples
    # are not attribute-bearing records either.
    if record is None or isinstance(
        record, (str, bytes, bytearray, int, float, complex, Decimal, bool, list, tuple, set, frozenset)
    ):
        raise TypeError(
            f"record {index} must be a mapping or object, got {type(record).__name__}"
        )


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    return getattr(record, name, _MISSING)


def _wave_id(record: Any, index: int) -> Any:
    value = _field(record, "wave_id")
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field 'wave_id'")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"record {index}: wave_id must be a non-empty string")
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(
        f"record {index}: wave_id must be a non-empty string, got {type(value).__name__}"
    )


def _amount(record: Any, index: int) -> Decimal:
    value = _field(record, "settled_cost")
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field 'settled_cost'")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(
            f"record {index}: settled_cost must be a number, got {type(value).__name__}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"record {index}: settled_cost must be finite, got {value!r}")
    try:
        settled = _decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"record {index}: settled_cost must be finite, got {value!r}") from None
    if not settled.is_finite():
        raise ValueError(f"record {index}: settled_cost must be finite, got {value!r}")
    if settled < _ZERO:
        raise ValueError(f"record {index}: settled_cost must be non-negative, got {value!r}")
    # Normalize signed zeros so -0.0 and 0.0 compare equal.
    return _ZERO if settled == _ZERO else settled


def _baselines(
    waves: list[tuple[str, Any, Decimal]], window: int, min_history: int
) -> list[Decimal | None]:
    """Median of the previous ``window`` costs, ``None`` until ``min_history`` exist."""
    history: deque[Decimal] = deque(maxlen=window)
    baselines: list[Decimal | None] = []
    for _, _, settled in waves:
        if len(history) >= min_history:
            baselines.append(_median(history))
        else:
            baselines.append(None)
        history.append(settled)
    return baselines


def _add(left: Decimal, right: Decimal) -> Decimal:
    return _EXACT.add(left, right)


def _sub(left: Decimal, right: Decimal) -> Decimal:
    return _EXACT.subtract(left, right)


def _mul(left: Decimal, right: Decimal) -> Decimal:
    return _EXACT.multiply(left, right)


def _median(values: Iterable[Decimal]) -> Decimal:
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return _DIVIDE.divide(_add(ordered[middle - 1], ordered[middle]), _TWO)


def _breaches(deviation: Decimal, baseline: Decimal, threshold: Decimal, mode: str) -> bool:
    distance = _EXACT.abs(deviation)
    if mode == PCT_DEVIATION:
        if baseline == _ZERO:
            return False
        return _mul(distance, _HUNDRED).compare(_mul(threshold, baseline)) >= 0
    scale = baseline if baseline > _ZERO else ZERO_BASELINE_UNIT
    return distance.compare(_mul(threshold, scale)) >= 0


def _pct(deviation: Decimal, baseline: Decimal) -> Decimal | None:
    if baseline == _ZERO:
        return None
    ratio = _DIVIDE.divide(_mul(deviation, _HUNDRED), baseline)
    return _DIVIDE.quantize(ratio, _QUANTUM)
