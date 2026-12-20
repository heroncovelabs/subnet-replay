"""Capacity saturation index over interval load/capacity series (pure stdlib).

Input series
------------
``series`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Other keys are ignored. Intervals keep the order
in which they are given.

``interval``
    Identifier of the interval, an ``int`` or ``str``. Identifiers must be unique.
``load``
    Load observed during the interval. Must be non-negative.
``capacity``
    Capacity available during the interval. Must be non-negative.

Limits
------
``limits`` is a mapping with two utilization ratios, ``0 < warning <= saturated``:

``warning``    utilization at which an interval enters the ``warning`` state.
``saturated``  utilization at which an interval enters the ``saturated`` state.

Numbers are finite ``int``, ``float`` or ``Decimal`` values (``bool`` is
rejected). Floats are converted through their shortest ``repr`` so ``0.1`` is
exactly ``Decimal("0.1")``.

States
------
Utilization is ``load / capacity``. An interval with zero capacity has
utilization ``0`` when its load is zero and ``None`` (unbounded) otherwise.
Evaluated in order, the first match wins:

``saturated``  utilization is unbounded or at least ``limits["saturated"]``.
``warning``    utilization is at least ``limits["warning"]``.
``ok``         anything else.

The saturation index is the share of intervals in the ``saturated`` state,
``0`` for an empty series. All arithmetic uses a local decimal context, so
results never depend on the caller's global decimal context.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "STATE_OK",
    "STATE_SATURATED",
    "STATE_WARNING",
    "CapacitySaturationReport",
    "SaturationInterval",
    "capacitySaturationIndex",
]

STATE_OK = "ok"
STATE_WARNING = "warning"
STATE_SATURATED = "saturated"

_CONTEXT = decimal.Context(prec=28, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_MISSING = object()


@dataclass(frozen=True)
class SaturationInterval:
    """Utilization and saturation state of a single interval."""

    interval: int | str
    load: Decimal
    capacity: Decimal
    utilization: Decimal | None
    state: str

    @property
    def headroom(self) -> Decimal:
        """Capacity left unused; negative when load exceeds capacity."""
        return _CONTEXT.subtract(self.capacity, self.load)

    @property
    def saturated(self) -> bool:
        return self.state == STATE_SATURATED


@dataclass(frozen=True)
class CapacitySaturationReport:
    """Per-interval saturation states and the aggregate saturation index."""

    intervals: tuple[SaturationInterval, ...]
    warning_limit: Decimal
    saturated_limit: Decimal
    ok_count: int
    warning_count: int
    saturated_count: int
    saturation_index: Decimal
    peak_utilization: Decimal | None


def capacitySaturationIndex(
    series: Iterable[Any], limits: Mapping[str, Any]
) -> CapacitySaturationReport:
    """Flag each interval of ``series`` against ``limits`` and aggregate the index.

    ``peak_utilization`` is the highest interval utilization, ``None`` when
    the series is empty or any interval has unbounded utilization.

    Raises :class:`TypeError` for non-iterable input, non-record items,
    non-mapping limits, non-numeric values or bad interval identifiers.
    Raises :class:`ValueError` for missing fields, duplicate identifiers,
    negative load or capacity, and non-positive, non-finite or inverted limits.
    """
    warning, saturated = _limits(limits)
    intervals = tuple(
        _interval(identifier, load, capacity, warning, saturated)
        for identifier, load, capacity in _parse(series)
    )

    counts = {STATE_OK: 0, STATE_WARNING: 0, STATE_SATURATED: 0}
    for item in intervals:
        counts[item.state] += 1
    index = (
        _CONTEXT.divide(Decimal(counts[STATE_SATURATED]), Decimal(len(intervals)))
        if intervals
        else _ZERO
    )
    utilizations = [item.utilization for item in intervals]
    peak = None if not utilizations or None in utilizations else max(utilizations)

    return CapacitySaturationReport(
        intervals=intervals,
        warning_limit=warning,
        saturated_limit=saturated,
        ok_count=counts[STATE_OK],
        warning_count=counts[STATE_WARNING],
        saturated_count=counts[STATE_SATURATED],
        saturation_index=index,
        peak_utilization=peak,
    )


def _interval(
    identifier: int | str,
    load: Decimal,
    capacity: Decimal,
    warning: Decimal,
    saturated: Decimal,
) -> SaturationInterval:
    if capacity > 0:
        utilization: Decimal | None = _CONTEXT.divide(load, capacity)
    else:
        utilization = _ZERO if load == 0 else None

    if utilization is None or utilization >= saturated:
        state = STATE_SATURATED
    elif utilization >= warning:
        state = STATE_WARNING
    else:
        state = STATE_OK
    return SaturationInterval(identifier, load, capacity, utilization, state)


def _limits(limits: Any) -> tuple[Decimal, Decimal]:
    if not isinstance(limits, Mapping):
        raise TypeError(f"limits must be a mapping, got {type(limits).__name__}")
    values = []
    for name in ("warning", "saturated"):
        if name not in limits:
            raise ValueError(f"limits: missing required key {name!r}")
        value = _number(limits[name], f"limits: {name}")
        if value <= 0:
            raise ValueError(f"limits: {name} must be positive, got {value}")
        values.append(value)
    warning, saturated = values
    if warning > saturated:
        raise ValueError(
            f"limits: warning ({warning}) must not exceed saturated ({saturated})"
        )
    return warning, saturated


def _parse(series: Any) -> list[tuple[int | str, Decimal, Decimal]]:
    if series is None or isinstance(series, (str, bytes, Mapping)):
        raise TypeError(
            f"series must be an iterable of mappings or objects, got {type(series).__name__}"
        )
    try:
        items = list(series)
    except TypeError:
        raise TypeError(
            f"series must be an iterable of mappings or objects, got {type(series).__name__}"
        ) from None

    rows: list[tuple[int | str, Decimal, Decimal]] = []
    seen: set[int | str] = set()
    for index, item in enumerate(items):
        if item is None or isinstance(item, (str, bytes, bytearray, int, float, Decimal)):
            raise TypeError(
                f"interval {index} must be a mapping or object, got {type(item).__name__}"
            )
        identifier = _field(item, "interval", index)
        if isinstance(identifier, bool) or not isinstance(identifier, (int, str)):
            raise TypeError(
                f"interval {index}: interval must be an int or str, "
                f"got {type(identifier).__name__}"
            )
        if identifier in seen:
            raise ValueError(f"duplicate interval {identifier!r}")
        seen.add(identifier)
        load = _number(_field(item, "load", index), f"interval {index}: load")
        capacity = _number(_field(item, "capacity", index), f"interval {index}: capacity")
        for name, value in (("load", load), ("capacity", capacity)):
            if value < 0:
                raise ValueError(f"interval {index}: {name} must be non-negative, got {value}")
        rows.append((identifier, load, capacity))
    return rows


def _field(item: Any, name: str, index: int) -> Any:
    if isinstance(item, Mapping):
        value = item.get(name, _MISSING)
    else:
        value = getattr(item, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"interval {index}: missing required field {name!r}")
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
