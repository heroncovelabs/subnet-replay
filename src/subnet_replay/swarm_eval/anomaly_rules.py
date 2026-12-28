"""Rule-based anomaly detection over swarm evaluation events (pure stdlib).

Events may be mappings or objects exposing ``event_id``, ``job_id``,
``miner_id``, ``duration_s``, ``status`` and ``lease_ttl_s``.  Missing keys or
attributes raise :class:`ValueError` (mappings) or :class:`TypeError`
(objects).  ``lease_ttl_s`` may be ``None``, meaning no lease applies.

Rules:

* ``latency_spike`` (severity ``medium``): ``duration_s > latency_spike_s``.
* ``stale_lease_ttl`` (severity ``critical``): ``lease_ttl_s is not None``
  and ``lease_ttl_s < min_lease_ttl_s``.
* ``no_delivery_streak`` (severity ``high``): a miner accumulates at least
  ``no_delivery_streak_threshold`` consecutive ``no_delivery`` events.  The
  streak is tracked per miner in input order and is reset by any event for
  that miner whose status is not ``no_delivery``.  One finding is emitted per
  streak, at the event that first reaches the threshold.

Findings are returned as a tuple sorted by ``(job_id, miner_id, rule, detail)``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["AnomalyFinding", "detect_anomalies"]

_MISSING = object()
_NO_DELIVERY = "no_delivery"


@dataclass(frozen=True)
class AnomalyFinding:
    """A single anomaly raised by :func:`detect_anomalies`."""

    rule: str
    severity: str
    job_id: str
    miner_id: str
    detail: str


@dataclass(frozen=True)
class _Event:
    job_id: str
    miner_id: str
    duration_s: float
    status: str
    lease_ttl_s: float | None


def _validate_positive_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return as_float


def _validate_parameters(
    latency_spike_s: Any, min_lease_ttl_s: Any, no_delivery_streak_threshold: Any
) -> tuple[float, float, int]:
    spike = _validate_positive_number("latency_spike_s", latency_spike_s)
    lease = _validate_positive_number("min_lease_ttl_s", min_lease_ttl_s)
    if isinstance(no_delivery_streak_threshold, bool) or not isinstance(
        no_delivery_streak_threshold, int
    ):
        raise ValueError(
            "no_delivery_streak_threshold must be an int >= 1, "
            f"got {no_delivery_streak_threshold!r}"
        )
    if no_delivery_streak_threshold < 1:
        raise ValueError(
            "no_delivery_streak_threshold must be an int >= 1, "
            f"got {no_delivery_streak_threshold!r}"
        )
    return spike, lease, no_delivery_streak_threshold


def _non_empty_str(index: int, name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"event {index}: {name} must be a non-empty, non-whitespace str, got {value!r}"
        )
    return value


def _number(index: int, name: str, value: Any, *, allow_none: bool) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"event {index}: {name} must be an int or float, got {type(value).__name__}"
        )
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"event {index}: {name} must be finite, got {value!r}")
    return as_float


def _mapping_field(record: Mapping, index: int, name: str) -> Any:
    if name not in record:
        raise ValueError(f"event {index}: missing required field {name!r}")
    return record[name]


def _object_field(record: Any, index: int, name: str) -> Any:
    value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise TypeError(f"event {index}: object has no field {name!r}")
    return value


def _extract_event(record: Any, index: int) -> _Event:
    if isinstance(record, Mapping):
        def get(name: str) -> Any:
            return _mapping_field(record, index, name)
    else:
        def get(name: str) -> Any:
            return _object_field(record, index, name)

    job_id = _non_empty_str(index, "job_id", get("job_id"))
    miner_id = _non_empty_str(index, "miner_id", get("miner_id"))
    status = _non_empty_str(index, "status", get("status"))
    duration = _number(index, "duration_s", get("duration_s"), allow_none=False)
    lease = _number(index, "lease_ttl_s", get("lease_ttl_s"), allow_none=True)
    # event_id must be present for the record contract, but is not used by rules.
    get("event_id")
    return _Event(
        job_id=job_id,
        miner_id=miner_id,
        duration_s=float(duration),  # type: ignore[arg-type]
        status=status,
        lease_ttl_s=lease,
    )


def detect_anomalies(
    events,
    *,
    latency_spike_s: float = 300.0,
    min_lease_ttl_s: float = 120.0,
    no_delivery_streak_threshold: int = 3,
) -> tuple[AnomalyFinding, ...]:
    """Return deterministic anomaly findings for ``events``.

    Parameters are validated before ``events`` is consumed: each threshold
    must be a finite number > 0 (``no_delivery_streak_threshold`` must be an
    int >= 1); violations raise :class:`ValueError`.  ``events`` must be an
    iterable (not a string, bytes or mapping) of event mappings or objects.
    """
    spike, lease_min, threshold = _validate_parameters(
        latency_spike_s, min_lease_ttl_s, no_delivery_streak_threshold
    )

    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError(
            f"events must be an iterable of mappings or objects, got {type(events).__name__}"
        )

    findings: list[AnomalyFinding] = []
    streaks: dict[str, int] = {}
    for index, record in enumerate(events):
        event = _extract_event(record, index)

        if event.duration_s > spike:
            findings.append(
                AnomalyFinding(
                    rule="latency_spike",
                    severity="medium",
                    job_id=event.job_id,
                    miner_id=event.miner_id,
                    detail=f"duration_s {event.duration_s:g} exceeds {spike:g}",
                )
            )

        if event.lease_ttl_s is not None and event.lease_ttl_s < lease_min:
            findings.append(
                AnomalyFinding(
                    rule="stale_lease_ttl",
                    severity="critical",
                    job_id=event.job_id,
                    miner_id=event.miner_id,
                    detail=f"lease_ttl_s {event.lease_ttl_s:g} below {lease_min:g}",
                )
            )

        if event.status == _NO_DELIVERY:
            streak = streaks.get(event.miner_id, 0) + 1
            streaks[event.miner_id] = streak
            if streak == threshold:
                findings.append(
                    AnomalyFinding(
                        rule="no_delivery_streak",
                        severity="high",
                        job_id=event.job_id,
                        miner_id=event.miner_id,
                        detail=f"{streak} consecutive no_delivery events",
                    )
                )
        else:
            streaks[event.miner_id] = 0

    findings.sort(key=lambda f: (f.job_id, f.miner_id, f.rule, f.detail))
    return tuple(findings)
