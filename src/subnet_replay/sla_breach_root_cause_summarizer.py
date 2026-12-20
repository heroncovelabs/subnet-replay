"""Summarize SLA breaches into deterministic root-cause buckets (pure stdlib).

A breach event is a mapping or an object with matching attributes:

* ``stage``: failure taxonomy stage the breach is attributed to (required,
  non-empty string; compared after stripping and lower-casing);
* ``latency_ms``: observed latency (required, finite number ``>= 0``);
* ``sla_ms``: SLA target for that latency (required, finite number ``> 0``).

An event whose ``latency_ms`` does not exceed ``sla_ms`` did not breach and is
ignored. Every breach is assigned the contributing latency class of its
overshoot ratio ``latency_ms / sla_ms``:

``marginal``
    ratio ``<= 1.25``.
``moderate``
    ``1.25 <`` ratio ``<= 2``.
``severe``
    ratio ``> 2``.

Breaches are grouped into one :class:`RootCauseSummary` per ``(stage,
latency_class)`` bucket. Buckets are ordered by descending breach count, then
descending total overshoot, then stage name, then latency class severity
(``severe`` first). Overshoot sums use :func:`math.fsum`, so the result does
not depend on the order of the input events.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["LATENCY_CLASSES", "RootCauseSummary", "summarizeSlaBreachRootCauses"]

MARGINAL = "marginal"
MODERATE = "moderate"
SEVERE = "severe"

# Most severe first; also the tie-break order between buckets of one stage.
LATENCY_CLASSES = (SEVERE, MODERATE, MARGINAL)

MARGINAL_MAX_RATIO = 1.25
MODERATE_MAX_RATIO = 2.0


@dataclass(frozen=True)
class RootCauseSummary:
    """Breaches sharing one failure stage and contributing latency class.

    ``share`` is the fraction of all breaches that fall in this bucket.
    Overshoot values are ``latency_ms - sla_ms`` aggregated over the bucket.
    """

    stage: str
    latency_class: str
    breach_count: int
    share: float
    total_overshoot_ms: float
    mean_overshoot_ms: float
    max_overshoot_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a plain mapping (friendly to JSON export)."""
        return {
            "stage": self.stage,
            "latency_class": self.latency_class,
            "breach_count": self.breach_count,
            "share": self.share,
            "total_overshoot_ms": self.total_overshoot_ms,
            "mean_overshoot_ms": self.mean_overshoot_ms,
            "max_overshoot_ms": self.max_overshoot_ms,
        }


def summarizeSlaBreachRootCauses(breachEvents: Iterable[Any]) -> list[RootCauseSummary]:
    """Group SLA breaches in ``breachEvents`` into root-cause buckets.

    Returns one :class:`RootCauseSummary` per ``(stage, latency_class)`` with
    at least one breach, ordered as described in the module docstring; an
    empty list when nothing breached. Raises :class:`TypeError` when
    ``breachEvents`` is not an iterable of events and :class:`ValueError` for
    an event with a missing or malformed field.
    """
    if breachEvents is None or isinstance(breachEvents, (str, bytes, Mapping)):
        raise TypeError("breachEvents must be an iterable of breach events")

    overshoots: dict[tuple[str, str], list[float]] = {}
    for index, event in enumerate(breachEvents):
        if event is None:
            raise TypeError(f"event {index} must be a mapping or an object, got None")
        stage = _field(event, "stage", index)
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError(f"event {index} 'stage' must be a non-empty string")
        latency = _finite_number(_field(event, "latency_ms", index), f"event {index} 'latency_ms'")
        sla = _finite_number(_field(event, "sla_ms", index), f"event {index} 'sla_ms'")
        if latency < 0:
            raise ValueError(f"event {index} 'latency_ms' must be >= 0")
        if sla <= 0:
            raise ValueError(f"event {index} 'sla_ms' must be > 0")
        if latency <= sla:
            continue
        key = (stage.strip().lower(), _latency_class(latency / sla))
        overshoots.setdefault(key, []).append(latency - sla)

    total_breaches = sum(len(values) for values in overshoots.values())
    summaries = []
    for (stage, latency_class), values in overshoots.items():
        total = math.fsum(values)
        summaries.append(
            RootCauseSummary(
                stage=stage,
                latency_class=latency_class,
                breach_count=len(values),
                share=len(values) / total_breaches,
                total_overshoot_ms=total,
                mean_overshoot_ms=total / len(values),
                max_overshoot_ms=max(values),
            )
        )
    summaries.sort(
        key=lambda item: (
            -item.breach_count,
            -item.total_overshoot_ms,
            item.stage,
            LATENCY_CLASSES.index(item.latency_class),
        )
    )
    return summaries


def _latency_class(ratio: float) -> str:
    if ratio <= MARGINAL_MAX_RATIO:
        return MARGINAL
    if ratio <= MODERATE_MAX_RATIO:
        return MODERATE
    return SEVERE


def _field(event: Any, key: str, index: int) -> Any:
    if isinstance(event, Mapping):
        if key in event:
            return event[key]
    elif hasattr(event, key):
        return getattr(event, key)
    raise ValueError(f"event {index} is missing '{key}'")


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number
