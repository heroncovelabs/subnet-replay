"""Daily spend cap utilization forecaster (pure stdlib).

Given intraday usage samples for a single day, the forecaster projects the
end-of-day spend against a daily cap and assigns a deterministic warning tier.

Input samples
-------------
``samples`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Other keys are ignored.

``offset_s``
    Seconds elapsed since the start of the day, ``0 <= offset_s <=``
    :data:`SECONDS_PER_DAY`. Offsets must be unique; samples may arrive in any
    order and are sorted by offset before use.
``cumulative_spend``
    Total spend so far that day. Must be non-negative and must never decrease
    as ``offset_s`` increases.

Numbers are finite ``int``, ``float`` or ``Decimal`` values (``bool`` is
rejected). Floats are converted through their shortest ``repr`` so ``0.1`` is
exactly ``Decimal("0.1")``.

Forecast
--------
Spend is assumed to start at zero at midnight, so the burn rate is the
average rate so far: ``current_spend / elapsed_s`` where both come from the
latest sample. The projected end-of-day spend is
``current_spend + burn_rate * (SECONDS_PER_DAY - elapsed_s)``. When no time
has elapsed (no samples, or only a sample at offset zero) the burn rate is
``None`` and the projection equals the current spend.

Tiers
-----
Evaluated in order, the first match wins:

``exceeded``  current spend has already reached the cap.
``critical``  projected utilization is at least 100%.
``warning``   projected utilization is at least :data:`WARNING_THRESHOLD`.
``watch``     projected utilization is at least :data:`WATCH_THRESHOLD`.
``ok``        anything else.

All arithmetic uses a local decimal context, so results never depend on the
caller's global decimal context.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "SECONDS_PER_DAY",
    "TIER_CRITICAL",
    "TIER_EXCEEDED",
    "TIER_OK",
    "TIER_WARNING",
    "TIER_WATCH",
    "WARNING_THRESHOLD",
    "WATCH_THRESHOLD",
    "CapUtilizationForecast",
    "forecastDailyCapUtilization",
]

SECONDS_PER_DAY = 86400

TIER_OK = "ok"
TIER_WATCH = "watch"
TIER_WARNING = "warning"
TIER_CRITICAL = "critical"
TIER_EXCEEDED = "exceeded"

#: Projected utilization ratios at which the ``watch`` and ``warning`` tiers start.
WATCH_THRESHOLD = Decimal("0.75")
WARNING_THRESHOLD = Decimal("0.9")

_CONTEXT = decimal.Context(prec=28, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_DAY = Decimal(SECONDS_PER_DAY)
_MISSING = object()


@dataclass(frozen=True)
class CapUtilizationForecast:
    """End-of-day spend forecast against a daily cap."""

    daily_cap: Decimal
    sample_count: int
    elapsed_s: Decimal
    current_spend: Decimal
    current_utilization: Decimal
    burn_rate_per_s: Decimal | None
    projected_spend: Decimal
    projected_utilization: Decimal
    projected_exhaustion_s: Decimal | None
    tier: str

    @property
    def projected_headroom(self) -> Decimal:
        """Cap left over at end of day; negative when the cap is projected to be overrun."""
        return _CONTEXT.subtract(self.daily_cap, self.projected_spend)


def forecastDailyCapUtilization(samples: Iterable[Any], dailyCap: Any) -> CapUtilizationForecast:
    """Forecast end-of-day utilization of ``dailyCap`` from intraday ``samples``.

    ``projected_exhaustion_s`` is the offset at which the cap is (or was)
    reached: the first sample offset at or above the cap when it has already
    been reached, otherwise the projected crossing time if it falls within
    the day, else ``None``.

    Raises :class:`TypeError` for non-iterable input, non-record samples or
    non-numeric values. Raises :class:`ValueError` for a non-positive or
    non-finite cap, missing fields, out-of-range or duplicate offsets, and
    negative or decreasing cumulative spend.
    """
    cap = _number(dailyCap, "dailyCap")
    if cap <= 0:
        raise ValueError(f"dailyCap must be positive, got {dailyCap!r}")
    points = _parse(samples)

    elapsed, current = points[-1] if points else (_ZERO, _ZERO)
    if elapsed > 0:
        rate = _CONTEXT.divide(current, elapsed)
        # current + rate * (day - elapsed), multiplied before dividing so exact
        # threshold inputs are not nudged by rounding the rate.
        projected = _CONTEXT.divide(_CONTEXT.multiply(current, _DAY), elapsed)
    else:
        rate = None
        projected = current

    current_utilization = _CONTEXT.divide(current, cap)
    projected_utilization = _CONTEXT.divide(projected, cap)

    return CapUtilizationForecast(
        daily_cap=cap,
        sample_count=len(points),
        elapsed_s=elapsed,
        current_spend=current,
        current_utilization=current_utilization,
        burn_rate_per_s=rate,
        projected_spend=projected,
        projected_utilization=projected_utilization,
        projected_exhaustion_s=_exhaustion(points, cap, rate),
        tier=_tier(current, cap, projected_utilization),
    )


def _tier(current: Decimal, cap: Decimal, projected_utilization: Decimal) -> str:
    if current >= cap:
        return TIER_EXCEEDED
    if projected_utilization >= 1:
        return TIER_CRITICAL
    if projected_utilization >= WARNING_THRESHOLD:
        return TIER_WARNING
    if projected_utilization >= WATCH_THRESHOLD:
        return TIER_WATCH
    return TIER_OK


def _exhaustion(
    points: list[tuple[Decimal, Decimal]], cap: Decimal, rate: Decimal | None
) -> Decimal | None:
    for offset, spend in points:
        if spend >= cap:
            return offset
    if not rate:
        return None
    elapsed, current = points[-1]
    # elapsed + (cap - current) / rate, simplified to avoid rounding the rate.
    crossing = _CONTEXT.divide(_CONTEXT.multiply(cap, elapsed), current)
    return crossing if crossing <= _DAY else None


def _parse(samples: Any) -> list[tuple[Decimal, Decimal]]:
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError(
            f"samples must be an iterable of mappings or objects, got {type(samples).__name__}"
        )
    try:
        items = list(samples)
    except TypeError:
        raise TypeError(
            f"samples must be an iterable of mappings or objects, got {type(samples).__name__}"
        ) from None

    points: list[tuple[Decimal, Decimal]] = []
    for index, sample in enumerate(items):
        if sample is None or isinstance(sample, (str, bytes, bytearray, int, float, Decimal)):
            raise TypeError(
                f"sample {index} must be a mapping or object, got {type(sample).__name__}"
            )
        offset = _number(_field(sample, "offset_s", index), f"sample {index}: offset_s")
        if not 0 <= offset <= _DAY:
            raise ValueError(
                f"sample {index}: offset_s must be within [0, {SECONDS_PER_DAY}], got {offset}"
            )
        spend = _number(_field(sample, "cumulative_spend", index), f"sample {index}: cumulative_spend")
        if spend < 0:
            raise ValueError(f"sample {index}: cumulative_spend must be non-negative, got {spend}")
        points.append((offset, spend))

    points.sort(key=lambda point: point[0])
    for (prev_offset, prev_spend), (offset, spend) in zip(points, points[1:]):
        if offset == prev_offset:
            raise ValueError(f"duplicate offset_s {offset}")
        if spend < prev_spend:
            raise ValueError(
                f"cumulative_spend decreases from {prev_spend} to {spend} at offset_s {offset}"
            )
    return points


def _field(sample: Any, name: str, index: int) -> Any:
    if isinstance(sample, Mapping):
        value = sample.get(name, _MISSING)
    else:
        value = getattr(sample, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"sample {index}: missing required field {name!r}")
    return value


def _number(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{label} must be finite, got {value!r}")
    # Normalize signed zero so -0.0 behaves like 0.
    return _ZERO if number == 0 else number
