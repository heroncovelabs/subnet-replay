"""Built-in demo corpus of paired baseline/candidate trace runs (stdlib only).

:func:`build_demo_trace_corpus` returns a small, fully deterministic workflow
spanning several Bittensor subnets, recorded once as a ``baseline`` run and
once as a ``candidate`` run. The candidate is identical except for two
seeded defects:

* one span whose latency more than doubles (a ``latency_regression``), and
* one span whose output changes shape (a ``schema_drift``).

Every span record carries the union of the fields the offline tools read, so
the same lists can be passed unchanged to :func:`~subnet_replay.diff.diff_trace_runs`,
:func:`~subnet_replay.slo.evaluate_slo_budget`,
:func:`~subnet_replay.flamegraph.build_folded_stacks` and
:func:`~subnet_replay.html_timeline.render_trace_timeline_html`:

``trace_id``, ``span_id``, ``output``
    Span identity and response body used by the diff engine.
``subnet_uid``, ``operation``, ``status_code``, ``start_ms``, ``latency_ms``
    Labels and timing used by the SLO evaluator and the HTML timeline.
``netuid``, ``method``, ``step``, ``duration_us``
    Frames and weight used by the flamegraph exporter.
``request_digest``, ``cost_usd``
    The remaining :class:`~subnet_replay.trace.TraceRecord` fields.

Each call builds fresh objects, so callers may mutate the result freely.
"""
from __future__ import annotations

import copy
from typing import Any

from .trace import canonical_step_key

__all__ = ["build_demo_trace_corpus"]

# Default SLO the baseline meets and the regressed candidate breaches.
_SLO = {"target_success_rate": 0.99, "p95_limit_ms": 500.0}
_LATENCY_REGRESSION_PCT = 25.0

# (trace_id, span_id, subnet_uid, operation, step, latency_ms, cost_usd, payload, output)
_BASELINE_SPANS: tuple[tuple[Any, ...], ...] = (
    ("wf-0001", "s1", 1, "prompt", "query_axons", 182.5, 0.0012,
     {"prompt": "Summarize the latest block"}, {"text": "Block summary", "tokens": 42}),
    ("wf-0001", "s2", 18, "score", "rank_miners", 96.0, 0.0004,
     {"miner_uids": [3, 7, 11]}, {"scores": [0.91, 0.72, 0.55], "top_uid": 3}),
    ("wf-0001", "s3", 76, "quote", "fetch_price", 141.25, 0.0008,
     {"pair": "TAO/USD"}, {"price": 412.5, "currency": "USD"}),
    ("wf-0002", "s1", 1, "prompt", "query_axons", 175.0, 0.0011,
     {"prompt": "List active validators"}, {"text": "Validator list", "tokens": 37}),
    ("wf-0002", "s2", 18, "score", "rank_miners", 104.5, 0.0005,
     {"miner_uids": [2, 5]}, {"scores": [0.88, 0.61], "top_uid": 2}),
    ("wf-0002", "s3", 76, "quote", "fetch_price", 138.75, 0.0008,
     {"pair": "TAO/BTC"}, {"price": 0.0041, "currency": "BTC"}),
)

_REGRESSED_SPAN = ("wf-0001", "s3")
_REGRESSED_LATENCY_MS = 612.0
_DRIFTED_SPAN = ("wf-0002", "s2")
# Scores come back as strings and ``top_uid`` is renamed to ``best_uid``.
_DRIFTED_OUTPUT = {"scores": ["0.88", "0.61"], "best_uid": 2}


def build_demo_trace_corpus() -> dict[str, Any]:
    """Return a paired baseline/candidate demo corpus.

    The result has the keys ``name``, ``subnets`` (sorted subnet uids),
    ``slo`` (keyword arguments for :func:`~subnet_replay.slo.evaluate_slo_budget`),
    ``latency_regression_pct`` (threshold for
    :func:`~subnet_replay.diff.diff_trace_runs`), ``baseline`` and
    ``candidate`` (lists of span records), and ``expected_findings`` (the
    ``kind``/``trace_id``/``span_id`` of each seeded defect, sorted as the
    diff engine sorts its findings).
    """
    baseline = _build_run(_BASELINE_SPANS)
    candidate = _build_run(_BASELINE_SPANS)
    for record in candidate:
        key = (record["trace_id"], record["span_id"])
        if key == _REGRESSED_SPAN:
            _set_latency(record, _REGRESSED_LATENCY_MS)
        elif key == _DRIFTED_SPAN:
            record["output"] = copy.deepcopy(_DRIFTED_OUTPUT)
    _chain_start_times(candidate)

    expected = [
        {"kind": "latency_regression", "trace_id": _REGRESSED_SPAN[0], "span_id": _REGRESSED_SPAN[1]},
        {"kind": "schema_drift", "trace_id": _DRIFTED_SPAN[0], "span_id": _DRIFTED_SPAN[1]},
    ]
    expected.sort(key=lambda f: (f["trace_id"], f["span_id"], f["kind"]))
    return {
        "name": "multi-subnet-demo",
        "subnets": sorted({span[2] for span in _BASELINE_SPANS}),
        "slo": dict(_SLO),
        "latency_regression_pct": _LATENCY_REGRESSION_PCT,
        "baseline": baseline,
        "candidate": candidate,
        "expected_findings": expected,
    }


def _build_run(spans: tuple[tuple[Any, ...], ...]) -> list[dict[str, Any]]:
    run = []
    for trace_id, span_id, subnet_uid, operation, step, latency_ms, cost_usd, payload, output in spans:
        record = {
            "trace_id": trace_id,
            "span_id": span_id,
            "subnet_uid": subnet_uid,
            "netuid": subnet_uid,
            "operation": operation,
            "method": operation,
            "step": step,
            "request_digest": canonical_step_key(subnet_uid, operation, payload),
            "status_code": 200,
            "cost_usd": cost_usd,
            "output": copy.deepcopy(output),
        }
        _set_latency(record, latency_ms)
        run.append(record)
    _chain_start_times(run)
    return run


def _set_latency(record: dict[str, Any], latency_ms: float) -> None:
    record["latency_ms"] = latency_ms
    record["duration_us"] = round(latency_ms * 1000)


def _chain_start_times(run: list[dict[str, Any]]) -> None:
    """Lay spans out back to back, as a sequential replay would run them."""
    cursor = 0.0
    for record in run:
        record["start_ms"] = cursor
        cursor += record["latency_ms"]
