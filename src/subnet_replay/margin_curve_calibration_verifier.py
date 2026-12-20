"""Margin-curve calibration verifier for miner job auctions.

Pure Python standard library with :class:`decimal.Decimal` arithmetic.  A
*margin curve* predicts, for a given bid reserve, the fraction of that reserve
that will be compressed away before settlement.  The verifier compares the
curve's prediction against each observed settlement and assigns the
calibration error to a fixed, deterministic band.

Curve points
------------
``curve`` is a non-empty iterable of points.  Each point is a mapping or
object exposing ``bid_reserve`` and ``margin``, or a ``(bid_reserve, margin)``
pair.  ``bid_reserve`` must be finite and positive and unique across points;
``margin`` is a fraction in ``[0, 1]``.  Points may be given in any order.

Between points the margin is interpolated linearly.  Outside the curve's
reserve range the nearest endpoint margin is used (flat extrapolation) and the
result is marked ``extrapolated``.

Observations
------------
``observations`` is an iterable of mappings or objects with a non-empty,
unique string ``job_id``, a finite positive ``bid_reserve`` and a finite
``settled_amount`` in ``[0, bid_reserve]``.  Other fields are ignored.

Numbers may be ``int``, ``float`` or ``Decimal``; floats are converted through
their shortest ``repr`` so ``0.1`` is exactly ``Decimal("0.1")``.

Per-observation metrics
-----------------------
``predicted_margin_pct`` / ``observed_margin_pct``
    Margins expressed as percentages of the reserve, rounded with
    :data:`ROUNDING` to :data:`PERCENT_PRECISION` decimal places.
``predicted_settled``
    ``bid_reserve * (100 - predicted_margin_pct) / 100``, exact.
``margin_error_pct``
    Signed ``observed_margin_pct - predicted_margin_pct`` in percentage
    points; positive means settlement compressed more than predicted.
``band``
    The first entry of :data:`ERROR_BANDS` whose limit is not exceeded by
    ``abs(margin_error_pct)``, or :data:`OVERFLOW_BAND` beyond the last limit.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "ERROR_BANDS",
    "OVERFLOW_BAND",
    "PERCENT_PRECISION",
    "ROUNDING",
    "CalibrationVerificationResult",
    "verifyMarginCurveCalibration",
]

#: Decimal places kept when rounding margin percentages.
PERCENT_PRECISION = 6
#: Rounding mode applied when quantizing margin percentages.
ROUNDING = ROUND_HALF_UP
#: Calibration bands as ``(name, inclusive upper limit in percentage points)``.
ERROR_BANDS: tuple[tuple[str, Decimal], ...] = (
    ("tight", Decimal(1)),
    ("moderate", Decimal(5)),
    ("loose", Decimal(10)),
)
#: Band assigned when the absolute error exceeds every limit in ``ERROR_BANDS``.
OVERFLOW_BAND = "miscalibrated"

_MISSING = object()
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)

# Addition, subtraction and multiplication of decimals are exact given enough
# precision; a huge context keeps results independent of the caller's global
# decimal context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC, rounding=ROUNDING)
# Divisions may not terminate, so they use a bounded precision and are
# quantized immediately afterwards.
_PERCENT_CONTEXT = decimal.Context(prec=2 * PERCENT_PRECISION + 16, rounding=ROUNDING)
_QUANTUM = Decimal(1).scaleb(-PERCENT_PRECISION)


@dataclass(frozen=True)
class CalibrationVerificationResult:
    """Calibration of the margin curve against one observed settlement."""

    job_id: str
    bid_reserve: Decimal
    settled_amount: Decimal
    predicted_settled: Decimal
    predicted_margin_pct: Decimal
    observed_margin_pct: Decimal
    margin_error_pct: Decimal
    band: str
    extrapolated: bool


def verifyMarginCurveCalibration(
    curve: Iterable[Any], observations: Iterable[Any]
) -> list[CalibrationVerificationResult]:
    """Return one :class:`CalibrationVerificationResult` per observation, in input order.

    An empty ``observations`` yields an empty list.  Raises :class:`TypeError`
    for inputs or fields of the wrong type and :class:`ValueError` for an
    empty curve, missing fields, duplicate curve reserves or job identifiers,
    and out-of-range or non-finite numbers.
    """
    points = _parse_curve(curve)
    results: list[CalibrationVerificationResult] = []
    seen: set[str] = set()
    for index, record in enumerate(_items(observations, "observations")):
        _check_record(record, f"observation {index}")
        job_id = _identifier(record, index)
        if job_id in seen:
            raise ValueError(f"observation {index}: duplicate job_id {job_id!r}")
        seen.add(job_id)
        reserve = _number(_field(record, "bid_reserve"), f"observation {index}: bid_reserve")
        if reserve <= 0:
            raise ValueError(f"observation {index}: bid_reserve must be positive, got {reserve}")
        settled = _number(
            _field(record, "settled_amount"), f"observation {index}: settled_amount"
        )
        if settled < 0 or settled > reserve:
            raise ValueError(
                f"observation {index}: settled_amount {settled} must lie in [0, {reserve}]"
            )

        predicted_pct, extrapolated = _predicted_margin_pct(points, reserve)
        observed_pct = _quantize(
            _PERCENT_CONTEXT.divide(_EXACT.multiply(reserve - settled, _HUNDRED), reserve)
        )
        error = _EXACT.subtract(observed_pct, predicted_pct)
        predicted_settled = _EXACT.divide(
            _EXACT.multiply(reserve, _EXACT.subtract(_HUNDRED, predicted_pct)), _HUNDRED
        )
        results.append(
            CalibrationVerificationResult(
                job_id=job_id,
                bid_reserve=reserve,
                settled_amount=settled,
                predicted_settled=predicted_settled,
                predicted_margin_pct=predicted_pct,
                observed_margin_pct=observed_pct,
                margin_error_pct=error,
                band=_band(abs(error)),
                extrapolated=extrapolated,
            )
        )
    return results


def _items(values: Any, name: str) -> list[Any]:
    if values is None or isinstance(values, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable, got {type(values).__name__}")
    try:
        return list(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable, got {type(values).__name__}") from None


def _parse_curve(curve: Any) -> list[tuple[Decimal, Decimal]]:
    points: list[tuple[Decimal, Decimal]] = []
    for index, point in enumerate(_items(curve, "curve")):
        label = f"curve point {index}"
        if isinstance(point, (tuple, list)):
            if len(point) != 2:
                raise ValueError(f"{label} must be a (bid_reserve, margin) pair")
            raw_reserve, raw_margin = point
        else:
            _check_record(point, label)
            raw_reserve, raw_margin = _field(point, "bid_reserve"), _field(point, "margin")
        reserve = _number(raw_reserve, f"{label}: bid_reserve")
        if reserve <= 0:
            raise ValueError(f"{label}: bid_reserve must be positive, got {reserve}")
        margin = _number(raw_margin, f"{label}: margin")
        if margin < 0 or margin > 1:
            raise ValueError(f"{label}: margin must lie in [0, 1], got {margin}")
        points.append((reserve, margin))
    if not points:
        raise ValueError("curve must contain at least one point")
    points.sort()
    for (left, _), (right, _) in zip(points, points[1:]):
        if left == right:
            raise ValueError(f"curve has duplicate bid_reserve {left}")
    return points


def _predicted_margin_pct(
    points: list[tuple[Decimal, Decimal]], reserve: Decimal
) -> tuple[Decimal, bool]:
    first_reserve, first_margin = points[0]
    last_reserve, last_margin = points[-1]
    if reserve < first_reserve:
        return _quantize(_EXACT.multiply(first_margin, _HUNDRED)), True
    if reserve > last_reserve:
        return _quantize(_EXACT.multiply(last_margin, _HUNDRED)), True
    for (x0, m0), (x1, m1) in zip(points, points[1:]):
        if x0 <= reserve <= x1:
            # m0 + (m1 - m0) * (reserve - x0) / (x1 - x0), scaled to percent.
            numerator = _EXACT.multiply(
                _EXACT.multiply(_EXACT.subtract(m1, m0), _EXACT.subtract(reserve, x0)), _HUNDRED
            )
            offset = _PERCENT_CONTEXT.divide(numerator, _EXACT.subtract(x1, x0))
            return _quantize(_EXACT.add(_EXACT.multiply(m0, _HUNDRED), offset)), False
    # Single-point curve whose reserve equals the observation's reserve.
    return _quantize(_EXACT.multiply(first_margin, _HUNDRED)), False


def _band(magnitude: Decimal) -> str:
    for name, limit in ERROR_BANDS:
        if magnitude <= limit:
            return name
    return OVERFLOW_BAND


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(_QUANTUM, rounding=ROUNDING, context=_PERCENT_CONTEXT)


def _check_record(record: Any, label: str) -> None:
    if isinstance(record, Mapping):
        return
    if record is None or isinstance(record, (str, bytes, bytearray, int, float, complex, Decimal)):
        raise TypeError(f"{label} must be a mapping or object, got {type(record).__name__}")


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    return getattr(record, name, _MISSING)


def _identifier(record: Any, index: int) -> str:
    value = _field(record, "job_id")
    if value is _MISSING:
        raise ValueError(f"observation {index}: missing required field 'job_id'")
    if not isinstance(value, str):
        raise TypeError(f"observation {index}: job_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"observation {index}: job_id must be a non-empty string")
    return value


def _number(value: Any, label: str) -> Decimal:
    if value is _MISSING:
        raise ValueError(f"{label} is missing")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{label} must be finite, got {value!r}")
    # Normalize signed zeros so -0 and 0 behave identically.
    return _ZERO if number == 0 else number
