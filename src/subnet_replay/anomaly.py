"""Deterministic latency anomaly detection over trace records (pure stdlib).

Records may be mappings or objects (for example
:class:`~subnet_replay.trace.TraceRecord`).  Each record supplies a method
name (``method``, falling back to ``operation``) and a non-negative
``latency_ms`` value.  Records are grouped by method and scored within their
group:

* when the raw median absolute deviation (MAD) is positive, the modified
  robust z-score ``0.6745 * (latency - median) / MAD`` is used;
* otherwise, when the population standard deviation is positive, the
  standard z-score ``(latency - mean) / stdev`` is used;
* when both scales are zero, no record in the group is flagged.

Groups smaller than ``min_samples`` are summarized but never scored.  A
record is an anomaly when ``abs(z_score) > z_threshold`` (strict).  The
returned report is deterministic: methods are ordered by name and anomalies
by descending absolute z-score, then method, then original record index.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from typing import Any

__all__ = ["detect_latency_anomalies"]

_MISSING = object()


def _validate_parameters(z_threshold: Any, min_samples: Any) -> None:
    if isinstance(z_threshold, bool) or not isinstance(z_threshold, (int, float)):
        raise ValueError(f"z_threshold must be a finite number > 0, got {z_threshold!r}")
    if isinstance(z_threshold, float) and not math.isfinite(z_threshold):
        raise ValueError(f"z_threshold must be a finite number > 0, got {z_threshold!r}")
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be a finite number > 0, got {z_threshold!r}")

    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise ValueError(f"min_samples must be an int >= 1, got {min_samples!r}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be an int >= 1, got {min_samples!r}")


def _mapping_field(record: Mapping, index: int, name: str) -> Any:
    if name not in record:
        raise ValueError(f"record {index}: missing required field {name!r}")
    return record[name]


def _object_field(record: Any, index: int, name: str) -> Any:
    value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise TypeError(f"record {index}: object has no field {name!r}")
    return value


def _extract_record(record: Any, index: int) -> tuple[str, float]:
    if isinstance(record, Mapping):
        if "method" in record:
            method = record["method"]
        elif "operation" in record:
            method = record["operation"]
        else:
            raise ValueError(
                f"record {index}: missing required field 'method' (or alias 'operation')"
            )
        latency = _mapping_field(record, index, "latency_ms")
    else:
        method = getattr(record, "method", _MISSING)
        if method is _MISSING:
            method = getattr(record, "operation", _MISSING)
            if method is _MISSING:
                raise TypeError(
                    f"record {index}: object has no field 'method' (or alias 'operation')"
                )
        latency = _object_field(record, index, "latency_ms")

    if not isinstance(method, str) or not method.strip():
        raise ValueError(
            f"record {index}: method must be a non-empty, non-whitespace str, "
            f"got {method!r}"
        )

    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise TypeError(
            f"record {index}: latency_ms must be an int or float, "
            f"got {type(latency).__name__}"
        )
    try:
        latency_value = float(latency)
    except OverflowError:
        raise ValueError(
            f"record {index}: latency_ms must be finite and >= 0, got {latency!r}"
        ) from None
    if not math.isfinite(latency_value) or latency_value < 0:
        raise ValueError(
            f"record {index}: latency_ms must be finite and >= 0, got {latency!r}"
        )
    return method, latency_value


def detect_latency_anomalies(records, *, z_threshold=3.0, min_samples=5) -> dict:
    """Detect per-method latency anomalies in ``records``.

    Parameters are validated before ``records`` is consumed.  ``records``
    must be an iterable of mappings or objects, each providing ``method``
    (or the ``operation`` alias) and ``latency_ms``.  Mapping records with
    missing fields raise :class:`ValueError`; objects with missing fields
    raise :class:`TypeError`.  A present but unusable method (not a non-empty,
    non-whitespace string) raises :class:`ValueError`.

    Returns a dict with ``methods`` (per-method count/median/MAD/mean/stdev/
    anomaly_count keyed by sorted method name), ``anomalies`` (globally
    sorted outlier entries), ``anomaly_count`` and ``ok``.
    """
    _validate_parameters(z_threshold, min_samples)

    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            "records must be an iterable of mappings or objects, "
            f"got {type(records).__name__}"
        )

    groups: dict[str, list[tuple[int, float]]] = {}
    for index, record in enumerate(records):
        method, latency_value = _extract_record(record, index)
        groups.setdefault(method, []).append((index, latency_value))

    methods: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, Any]] = []

    for method in sorted(groups):
        entries = groups[method]
        values = [latency for _, latency in entries]
        count = len(values)
        median = float(statistics.median(values))
        mean = float(statistics.fmean(values))
        stdev = float(statistics.pstdev(values))
        mad = float(statistics.median([abs(value - median) for value in values]))

        methods[method] = {
            "count": count,
            "median": median,
            "mad": mad,
            "mean": mean,
            "stdev": stdev,
            "anomaly_count": 0,
        }

        if count < min_samples:
            continue

        if mad > 0.0:
            for index, latency in entries:
                z_score = 0.6745 * (latency - median) / mad
                if abs(z_score) > z_threshold:
                    anomalies.append(
                        {
                            "method": method,
                            "index": index,
                            "latency_ms": float(latency),
                            "z_score": float(z_score),
                        }
                    )
                    methods[method]["anomaly_count"] += 1
        elif stdev > 0.0:
            for index, latency in entries:
                z_score = (latency - mean) / stdev
                if abs(z_score) > z_threshold:
                    anomalies.append(
                        {
                            "method": method,
                            "index": index,
                            "latency_ms": float(latency),
                            "z_score": float(z_score),
                        }
                    )
                    methods[method]["anomaly_count"] += 1

    anomalies.sort(key=lambda item: (-abs(item["z_score"]), item["method"], item["index"]))

    return {
        "methods": methods,
        "anomalies": anomalies,
        "anomaly_count": len(anomalies),
        "ok": not anomalies,
    }