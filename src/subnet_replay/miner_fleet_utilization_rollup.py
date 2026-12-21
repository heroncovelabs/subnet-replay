"""Miner fleet busy-vs-idle utilization rollup (pure stdlib).

Each sample describes one anonymized miner during one observation window:

``miner``        opaque anonymized identifier (``str`` or ``int``).
``busy_seconds`` seconds spent working, ``>= 0``.
``idle_seconds`` seconds spent idle, ``>= 0``.
``completed``    units completed in the window, ``>= 0``.
``queue_depth``  items waiting at the end of the window, ``>= 0``.
``queue_limit``  queue capacity, ``>= 0`` (``0`` means no queue capacity).

Samples are mappings or objects exposing those fields. Per miner:

* ``utilization`` = busy / (busy + idle), ``0`` when nothing was observed.
* ``effective_hourly_throughput`` = completed / observed hours.
* ``queue_saturation`` = peak queue_depth / peak queue_limit; a zero limit
  with a non-empty queue is ``1.0``, with an empty queue ``0.0``.

Fleet totals pool seconds and completions across miners. Results are rounded
to six places and fully deterministic; miners are reported sorted by id
(integers first, then strings).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FleetUtilizationReport",
    "MinerUtilization",
    "minerFleetUtilizationRollup",
    "miner_fleet_utilization_rollup",
]

_MISSING = object()
_FIELDS = ("busy_seconds", "idle_seconds", "completed", "queue_depth", "queue_limit")
_PLACES = 6


@dataclass(frozen=True)
class MinerUtilization:
    miner: int | str
    busy_seconds: float
    idle_seconds: float
    completed: float
    utilization: float
    effective_hourly_throughput: float
    peak_queue_depth: float
    queue_limit: float
    queue_saturation: float


@dataclass(frozen=True)
class FleetUtilizationReport:
    miners: tuple[MinerUtilization, ...]
    miner_count: int
    busy_seconds: float
    idle_seconds: float
    completed: float
    utilization: float
    effective_hourly_throughput: float
    mean_queue_saturation: float
    peak_queue_saturation: float
    saturated_miners: tuple[int | str, ...]


def _ratio(num: float, den: float) -> float:
    return round(num / den, _PLACES) if den > 0 else 0.0


def _queue_saturation(depth: float, limit: float) -> float:
    if limit > 0:
        return round(depth / limit, _PLACES)
    return 1.0 if depth > 0 else 0.0


def _num(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value}")
    return value + 0.0


def _field(item: Any, name: str, index: int) -> Any:
    if isinstance(item, Mapping):
        value = item.get(name, _MISSING)
    else:
        value = getattr(item, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"sample {index}: missing required field {name!r}")
    return value


def _sort_key(miner: int | str) -> tuple[int, Any]:
    return (1, miner) if isinstance(miner, str) else (0, miner)


def minerFleetUtilizationRollup(
    samples: Iterable[Any], saturation_threshold: float = 1.0
) -> FleetUtilizationReport:
    """Roll samples up per miner and fleet-wide.

    A miner is listed in ``saturated_miners`` when its queue saturation is at
    least ``saturation_threshold`` (which must be positive). Raises
    ``TypeError`` for bad shapes or non-numbers and ``ValueError`` for missing
    fields, negative or non-finite values.
    """
    threshold = _num(saturation_threshold, "saturation_threshold")
    if threshold <= 0:
        raise ValueError("saturation_threshold must be positive")
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError("samples must be an iterable of mappings or objects")
    try:
        items = list(samples)
    except TypeError:
        raise TypeError("samples must be an iterable of mappings or objects") from None

    acc: dict[int | str, list[float]] = {}
    for index, item in enumerate(items):
        if item is None or isinstance(item, (str, bytes, bytearray, int, float)):
            raise TypeError(f"sample {index} must be a mapping or object")
        miner = _field(item, "miner", index)
        if isinstance(miner, bool) or not isinstance(miner, (int, str)):
            raise TypeError(f"sample {index}: miner must be an int or str")
        vals = [_num(_field(item, n, index), f"sample {index}: {n}") for n in _FIELDS]
        cur = acc.setdefault(miner, [0.0, 0.0, 0.0, 0.0, 0.0])
        cur[0] += vals[0]
        cur[1] += vals[1]
        cur[2] += vals[2]
        cur[3] = max(cur[3], vals[3])
        cur[4] = max(cur[4], vals[4])

    miners = []
    for miner in sorted(acc, key=_sort_key):
        busy, idle, done, depth, limit = acc[miner]
        miners.append(
            MinerUtilization(
                miner=miner,
                busy_seconds=busy,
                idle_seconds=idle,
                completed=done,
                utilization=_ratio(busy, busy + idle),
                effective_hourly_throughput=_ratio(done * 3600.0, busy + idle),
                peak_queue_depth=depth,
                queue_limit=limit,
                queue_saturation=_queue_saturation(depth, limit),
            )
        )

    busy = sum(m.busy_seconds for m in miners)
    idle = sum(m.idle_seconds for m in miners)
    done = sum(m.completed for m in miners)
    sats = [m.queue_saturation for m in miners]
    return FleetUtilizationReport(
        miners=tuple(miners),
        miner_count=len(miners),
        busy_seconds=busy,
        idle_seconds=idle,
        completed=done,
        utilization=_ratio(busy, busy + idle),
        effective_hourly_throughput=_ratio(done * 3600.0, busy + idle),
        mean_queue_saturation=round(sum(sats) / len(sats), _PLACES) if sats else 0.0,
        peak_queue_saturation=max(sats) if sats else 0.0,
        saturated_miners=tuple(m.miner for m in miners if m.queue_saturation >= threshold),
    )


miner_fleet_utilization_rollup = minerFleetUtilizationRollup
