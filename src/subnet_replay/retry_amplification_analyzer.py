"""Retry amplification analysis over redacted replay ledgers (pure stdlib).

Each ledger record is one delivery attempt, a mapping (as loaded from JSONL)
with:

``delivery_id``
    Non-empty string or non-bool integer naming the delivery the attempt
    works towards.  All attempts of one delivery share it.
``accepted``
    Boolean verdict for the attempt.
``wall_seconds``
    Finite non-negative ``int`` or ``float`` wall-clock duration.
``failure_reason``
    Optional string for rejected attempts.  It is stripped of surrounding
    whitespace; a missing, ``None`` or blank reason counts as
    :data:`UNKNOWN_REASON`.  Redacted reasons are grouped verbatim.

A delivery is *accepted* when any of its attempts is accepted.  The retry
amplification ratio is the total number of attempts divided by the number of
accepted deliveries, or ``None`` when nothing was accepted.  Every attempt
except the first accepted attempt of a delivery is wasted, and its wall
seconds count towards ``wasted_wall_seconds``.  A rejected attempt triggers a
retry when a later attempt (in input order) of the same delivery exists; the
reasons of those attempts are ranked by count, ties broken by reason.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["RetryAmplificationReport", "analyze_retry_amplification"]

UNKNOWN_REASON = "unknown"
DEFAULT_TOP_N = 5


@dataclass(frozen=True)
class RetryAmplificationReport:
    total_attempts: int
    delivery_count: int
    accepted_deliveries: int
    retry_count: int
    amplification_ratio: float | None
    wasted_wall_seconds: float
    top_failure_reasons: tuple[tuple[str, int], ...]


def analyze_retry_amplification(
    records: Iterable[Mapping[str, Any]], *, top_n: int = DEFAULT_TOP_N
) -> RetryAmplificationReport:
    """Measure retry amplification for ledger ``records``.

    ``top_n`` limits how many retry-triggering failure reasons are reported.
    Raises :class:`TypeError` or :class:`ValueError` for malformed records or
    a non-positive ``top_n``.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an int, got {type(top_n).__name__}")
    if top_n < 1:
        raise ValueError(f"top_n must be positive, got {top_n}")

    attempts: list[tuple[Any, bool, float, str | None]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        accepted = _accepted(record, index)
        reason = None if accepted else _failure_reason(record, index)
        attempts.append((_delivery_id(record, index), accepted, _wall_seconds(record, index), reason))

    attempts_per_delivery = Counter(delivery_id for delivery_id, _, _, _ in attempts)
    seen: Counter[Any] = Counter()
    accepted_ids: set[Any] = set()
    wasted: list[float] = []
    reasons: Counter[str] = Counter()
    for delivery_id, accepted, seconds, reason in attempts:
        seen[delivery_id] += 1
        if accepted and delivery_id not in accepted_ids:
            accepted_ids.add(delivery_id)
            continue
        wasted.append(seconds)
        if reason is not None and seen[delivery_id] < attempts_per_delivery[delivery_id]:
            reasons[reason] += 1

    ranked = sorted(reasons.items(), key=lambda item: (-item[1], item[0]))
    return RetryAmplificationReport(
        total_attempts=len(attempts),
        delivery_count=len(attempts_per_delivery),
        accepted_deliveries=len(accepted_ids),
        retry_count=len(attempts) - len(attempts_per_delivery),
        amplification_ratio=len(attempts) / len(accepted_ids) if accepted_ids else None,
        wasted_wall_seconds=math.fsum(wasted),
        top_failure_reasons=tuple(ranked[:top_n]),
    )


def _required(record: Mapping[str, Any], name: str, index: int) -> Any:
    if name not in record:
        raise ValueError(f"record {index} is missing {name!r}")
    return record[name]


def _delivery_id(record: Mapping[str, Any], index: int) -> Any:
    value = _required(record, "delivery_id", index)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"record {index}: delivery_id must be a str or int, got {type(value).__name__}")
    if isinstance(value, str) and not value:
        raise ValueError(f"record {index}: delivery_id must not be empty")
    return value


def _accepted(record: Mapping[str, Any], index: int) -> bool:
    value = _required(record, "accepted", index)
    if not isinstance(value, bool):
        raise TypeError(f"record {index}: accepted must be a bool, got {type(value).__name__}")
    return value


def _wall_seconds(record: Mapping[str, Any], index: int) -> float:
    value = _required(record, "wall_seconds", index)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index}: wall_seconds must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index}: wall_seconds must be finite and non-negative, got {value!r}")
    return float(value)


def _failure_reason(record: Mapping[str, Any], index: int) -> str:
    value = record.get("failure_reason")
    if value is None:
        return UNKNOWN_REASON
    if not isinstance(value, str):
        raise TypeError(f"record {index}: failure_reason must be a str, got {type(value).__name__}")
    return value.strip() or UNKNOWN_REASON
