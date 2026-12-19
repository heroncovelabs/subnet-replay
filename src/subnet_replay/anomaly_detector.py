"""Deterministic trace anomaly detector for subnet JSONL logs (pure stdlib).

Records may be mappings (as loaded from JSONL) or objects such as
:class:`~subnet_replay.trace.TraceRecord`.  Each record is assigned to a
subnet (``netuid``, falling back to ``subnet_uid``; ``None`` when neither is
present) and records are scanned per subnet in input order.  Three kinds of
anomaly are reported:

``latency_spike``
    ``latency_ms`` (alias ``duration_ms``) is strictly greater than
    ``latency_factor`` times the nearest-rank p99 of the previous ``window``
    latencies of the same subnet.  At least ``min_history`` prior latencies
    are required, and a zero p99 baseline never flags.
``cost_jump``
    ``cost_usd`` is strictly greater than ``cost_factor`` times the median of
    the previous ``window`` costs of the same subnet, with the same
    ``min_history`` requirement.  A zero median baseline never flags.
``error_burst``
    At least ``burst_min`` consecutive records of the same subnet share the
    same error code.  The error code is ``error_code`` when present and not
    ``None``, otherwise ``status_code`` (alias ``status``) when it is an int
    ``>= 400``.  Each maximal run is reported once.

Records lacking a latency or cost simply skip that check; present values must
be finite, non-negative numbers.  Anomalies are ordered by record index (the
start of the run for bursts), then by kind in the order above, so identical
inputs always yield identical reports.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

from .jsonl_io import load_trace_jsonl

__all__ = ["detect_trace_anomalies", "detect_jsonl_anomalies"]

LATENCY_SPIKE = "latency_spike"
COST_JUMP = "cost_jump"
ERROR_BURST = "error_burst"

KINDS = (LATENCY_SPIKE, COST_JUMP, ERROR_BURST)

_MISSING = object()


def _field(record: Any, *names: str) -> Any:
    for name in names:
        if isinstance(record, Mapping):
            value = record.get(name, _MISSING)
        else:
            value = getattr(record, name, _MISSING)
        if value is not _MISSING and value is not None:
            return value
    return None


def _number(value: Any, index: int, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index}: {name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"record {index}: {name} must be finite and >= 0, got {value!r}")
    return number


def _error_code(record: Any) -> Any:
    code = _field(record, "error_code")
    if code is not None:
        return code
    status = _field(record, "status_code", "status")
    if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
        return status
    return None


def _p99(values: Iterable[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.99 * len(ordered)) - 1]


def _validate_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


def _validate_factor(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")


def _validate_parameters(window, min_history, latency_factor, cost_factor, burst_min) -> None:
    _validate_int("window", window, 1)
    _validate_int("min_history", min_history, 1)
    if min_history > window:
        raise ValueError(f"min_history must be <= window, got {min_history!r} > {window!r}")
    _validate_factor("latency_factor", latency_factor)
    _validate_factor("cost_factor", cost_factor)
    _validate_int("burst_min", burst_min, 2)


class _SubnetState:
    def __init__(self, window: int) -> None:
        self.latencies: deque[float] = deque(maxlen=window)
        self.costs: deque[float] = deque(maxlen=window)
        self.run_code: Any = None
        self.run_start = -1
        self.run_count = 0


def _jump(kind: str, subnet: Any, index: int, value: float, baseline: float) -> dict[str, Any]:
    return {
        "kind": kind,
        "subnet": subnet,
        "index": index,
        "value": value,
        "baseline": baseline,
        "ratio": value / baseline,
    }


def _burst(subnet: Any, state: _SubnetState, burst_min: int) -> dict[str, Any] | None:
    if state.run_code is None or state.run_count < burst_min:
        return None
    return {
        "kind": ERROR_BURST,
        "subnet": subnet,
        "index": state.run_start,
        "error_code": state.run_code,
        "count": state.run_count,
    }


def detect_trace_anomalies(
    records,
    *,
    window=20,
    min_history=5,
    latency_factor=2.0,
    cost_factor=2.0,
    burst_min=3,
) -> dict[str, Any]:
    """Detect latency spikes, cost jumps and error-code bursts in ``records``.

    Parameters are validated before ``records`` is consumed.  Returns
    ``{"anomalies", "anomaly_count", "by_kind", "record_count",
    "subnet_count", "ok"}``.  Spike and jump entries carry ``kind``,
    ``subnet``, ``index``, ``value``, ``baseline`` and ``ratio``; burst
    entries carry ``kind``, ``subnet``, ``index`` (first record of the run),
    ``error_code`` and ``count``.  Raises :class:`TypeError` or
    :class:`ValueError` for malformed input.
    """
    _validate_parameters(window, min_history, latency_factor, cost_factor, burst_min)
    if records is None or isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"records must be an iterable of mappings or objects, got {type(records).__name__}")

    states: dict[Any, _SubnetState] = {}
    anomalies: list[dict[str, Any]] = []
    record_count = 0

    for index, record in enumerate(records):
        record_count += 1
        subnet = _field(record, "netuid", "subnet_uid")
        state = states.get(subnet)
        if state is None:
            state = states[subnet] = _SubnetState(window)

        latency = _number(_field(record, "latency_ms", "duration_ms"), index, "latency_ms")
        if latency is not None:
            if len(state.latencies) >= min_history:
                baseline = _p99(state.latencies)
                if baseline > 0 and latency > latency_factor * baseline:
                    anomalies.append(_jump(LATENCY_SPIKE, subnet, index, latency, baseline))
            state.latencies.append(latency)

        cost = _number(_field(record, "cost_usd"), index, "cost_usd")
        if cost is not None:
            if len(state.costs) >= min_history:
                baseline = float(statistics.median(state.costs))
                if baseline > 0 and cost > cost_factor * baseline:
                    anomalies.append(_jump(COST_JUMP, subnet, index, cost, baseline))
            state.costs.append(cost)

        code = _error_code(record)
        if code is not None and code == state.run_code:
            state.run_count += 1
        else:
            burst = _burst(subnet, state, burst_min)
            if burst is not None:
                anomalies.append(burst)
            state.run_code, state.run_start, state.run_count = code, index, 1

    for subnet, state in states.items():
        burst = _burst(subnet, state, burst_min)
        if burst is not None:
            anomalies.append(burst)

    anomalies.sort(key=lambda item: (item["index"], KINDS.index(item["kind"])))
    by_kind = {kind: sum(1 for item in anomalies if item["kind"] == kind) for kind in KINDS}
    return {
        "anomalies": anomalies,
        "anomaly_count": len(anomalies),
        "by_kind": by_kind,
        "record_count": record_count,
        "subnet_count": len(states),
        "ok": not anomalies,
    }


def detect_jsonl_anomalies(*sources, strict=True, **options) -> dict[str, Any]:
    """Run :func:`detect_trace_anomalies` over one or more JSONL logs.

    Each source is a path or an iterable of text lines, loaded with
    :func:`~subnet_replay.jsonl_io.load_trace_jsonl`.  Records are
    concatenated in source order, so indices are positions in that combined
    sequence.  ``options`` are passed through to the detector.
    """
    records: list[dict] = []
    for source in sources:
        records.extend(load_trace_jsonl(source, strict=strict))
    return detect_trace_anomalies(records, **options)
