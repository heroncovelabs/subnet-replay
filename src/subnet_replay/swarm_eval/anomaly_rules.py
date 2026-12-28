"""Rule-based anomaly detection over swarm eval replay events (stdlib only).

An event is a mapping or an object exposing ``event_id``, ``job_id``,
``miner_id``, ``duration_s``, ``status`` and ``lease_ttl_s``. Missing fields
are treated as ``None``.

Rules:

* ``latency_spike`` (``medium``): ``duration_s > latency_spike_s``;
* ``stale_lease_ttl`` (``critical``): ``lease_ttl_s < min_lease_ttl_s``;
* ``no_delivery_streak`` (``high``): a miner has at least
  ``no_delivery_streak_threshold`` consecutive ``no_delivery`` events (in input
  order, counted per miner). Any other status for that miner resets its
  streak. Each qualifying streak yields one finding, attributed to the job of
  the streak's last ``no_delivery`` event.

Findings are returned sorted by ``(rule, severity, job_id, miner_id, detail)``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = ["AnomalyFinding", "detect_anomalies"]

NO_DELIVERY = "no_delivery"


@dataclass(frozen=True, order=True)
class AnomalyFinding:
    """One anomaly raised by a rule for a job/miner pair."""

    rule: str
    severity: str
    job_id: str
    miner_id: str
    detail: str


def _field(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


def _id(value: Any) -> str:
    return "" if value is None else str(value)


def _positive_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


def _streak_finding(miner_id: str, streak: list[tuple[str, str]]) -> AnomalyFinding:
    first_event, _ = streak[0]
    last_event, last_job = streak[-1]
    return AnomalyFinding(
        rule="no_delivery_streak",
        severity="high",
        job_id=last_job,
        miner_id=miner_id,
        detail=(
            f"{len(streak)} consecutive no_delivery events "
            f"(events {first_event}..{last_event})"
        ),
    )


def detect_anomalies(
    events: Iterable[Any],
    *,
    latency_spike_s: float = 300.0,
    min_lease_ttl_s: float = 120.0,
    no_delivery_streak_threshold: int = 3,
) -> tuple[AnomalyFinding, ...]:
    """Apply the latency, lease TTL and no-delivery streak rules to ``events``.

    Raises :class:`TypeError` or :class:`ValueError` for non-positive or
    non-numeric thresholds.
    """
    latency_spike_s = _positive_number("latency_spike_s", latency_spike_s)
    min_lease_ttl_s = _positive_number("min_lease_ttl_s", min_lease_ttl_s)
    no_delivery_streak_threshold = _positive_int(
        "no_delivery_streak_threshold", no_delivery_streak_threshold
    )

    findings: list[AnomalyFinding] = []
    streaks: dict[str, list[tuple[str, str]]] = {}

    def close_streak(miner_id: str) -> None:
        streak = streaks.pop(miner_id, [])
        if len(streak) >= no_delivery_streak_threshold:
            findings.append(_streak_finding(miner_id, streak))

    for event in events:
        event_id = _id(_field(event, "event_id"))
        job_id = _id(_field(event, "job_id"))
        miner_id = _id(_field(event, "miner_id"))

        duration_s = _field(event, "duration_s")
        if duration_s is not None and duration_s > latency_spike_s:
            findings.append(
                AnomalyFinding(
                    rule="latency_spike",
                    severity="medium",
                    job_id=job_id,
                    miner_id=miner_id,
                    detail=(
                        f"event {event_id}: duration_s={duration_s} "
                        f"exceeds {latency_spike_s}"
                    ),
                )
            )

        lease_ttl_s = _field(event, "lease_ttl_s")
        if lease_ttl_s is not None and lease_ttl_s < min_lease_ttl_s:
            findings.append(
                AnomalyFinding(
                    rule="stale_lease_ttl",
                    severity="critical",
                    job_id=job_id,
                    miner_id=miner_id,
                    detail=(
                        f"event {event_id}: lease_ttl_s={lease_ttl_s} "
                        f"below {min_lease_ttl_s}"
                    ),
                )
            )

        if _field(event, "status") == NO_DELIVERY:
            streaks.setdefault(miner_id, []).append((event_id, job_id))
        else:
            close_streak(miner_id)

    for miner_id in list(streaks):
        close_streak(miner_id)

    return tuple(sorted(findings))
