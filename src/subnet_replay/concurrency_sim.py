"""Deterministic fixed-concurrency queue simulation over timestamped trace records (stdlib only).

Each record is a mapping with:
  - ``ts_ms``: arrival timestamp in milliseconds (required, finite number)
  - ``latency_ms``: service duration in milliseconds (required, finite, >= 0)

Jobs are served FIFO by ``max_workers`` identical workers. Records are ordered by
arrival time (ties keep input order). Each job starts on the earliest-free worker
no earlier than its arrival.

Returned metrics:
  - jobs: number of records simulated
  - mean_wait_ms / max_wait_ms: queueing delay (start - arrival)
  - peak_busy_workers: maximum simultaneously busy workers
  - peak_utilization: peak_busy_workers / max_workers
  - makespan_ms: last completion minus first arrival (0.0 when no jobs)
  - throughput_per_s: jobs per second over makespan (0.0 when makespan is 0)
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Iterable, Mapping

__all__ = ["simulate_concurrency_queue"]


def _number(record: Mapping[str, Any], key: str, index: int) -> float:
    if key not in record:
        raise ValueError(f"record {index} is missing '{key}'")
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"record {index} has non-numeric '{key}'")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"record {index} has non-finite '{key}'")
    return value


def simulate_concurrency_queue(
    records: Iterable[Mapping[str, Any]],
    *,
    max_workers: int,
) -> dict:
    """Simulate FIFO service of timestamped jobs under fixed worker concurrency.

    Returns a dict with keys: jobs, mean_wait_ms, max_wait_ms, peak_busy_workers,
    peak_utilization, makespan_ms, throughput_per_s.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")

    jobs = []
    for i, rec in enumerate(records):
        arrival = _number(rec, "ts_ms", i)
        latency = _number(rec, "latency_ms", i)
        if latency < 0:
            raise ValueError(f"record {i} has negative 'latency_ms'")
        jobs.append((arrival, i, latency))
    jobs.sort(key=lambda item: (item[0], item[1]))

    if not jobs:
        return {
            "jobs": 0,
            "mean_wait_ms": 0.0,
            "max_wait_ms": 0.0,
            "peak_busy_workers": 0,
            "peak_utilization": 0.0,
            "makespan_ms": 0.0,
            "throughput_per_s": 0.0,
        }

    # Min-heap of worker free times; each job takes the earliest-free worker.
    free_at = [0.0] * max_workers
    heapq.heapify(free_at)
    intervals = []  # (start, end) of each job's service
    total_wait = 0.0
    max_wait = 0.0
    last_end = jobs[0][0]

    for arrival, _, latency in jobs:
        worker_free = heapq.heappop(free_at)
        start = max(arrival, worker_free)
        end = start + latency
        heapq.heappush(free_at, end)
        wait = start - arrival
        total_wait += wait
        max_wait = max(max_wait, wait)
        intervals.append((start, end))
        last_end = max(last_end, end)

    # Peak concurrency via sweep: ends sort before starts at equal time.
    events = []
    for start, end in intervals:
        if end > start:
            events.append((start, 1))
            events.append((end, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    busy = 0
    peak_busy = 0
    for _, delta in events:
        busy += delta
        peak_busy = max(peak_busy, busy)

    first_arrival = jobs[0][0]
    makespan = last_end - first_arrival
    throughput = len(jobs) / (makespan / 1000.0) if makespan > 0 else 0.0

    return {
        "jobs": len(jobs),
        "mean_wait_ms": total_wait / len(jobs),
        "max_wait_ms": max_wait,
        "peak_busy_workers": peak_busy,
        "peak_utilization": peak_busy / max_workers,
        "makespan_ms": makespan,
        "throughput_per_s": throughput,
    }
