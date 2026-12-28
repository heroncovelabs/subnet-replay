"""Swarm Eval Replay Suite (Wave 1-3): public API.

Re-exports the complete public surface of the ``subnet_replay.swarm_eval``
package so callers can ``from subnet_replay.swarm_eval import ...`` directly.

* Trace loading (P7-01): :class:`TraceEvent`, :class:`LoadResult`,
  :func:`load_trace_jsonl`.
* Replay ordering (P7-02): :class:`ReplaySchedule`, :func:`order_replay_events`.
* Anomaly rules (P7-03): :class:`AnomalyFinding`, :func:`detect_anomalies`.
* Cost ledger (P7-04): :class:`CostSummary`, :func:`summarize_costs`.
* Run comparison (P7-05): :class:`RunMetrics`, :class:`ComparisonResult`,
  :func:`compare_runs`.
* Pipeline (P7-06): :class:`PipelineConfig`, :class:`PipelineReport`,
  :func:`run_swarm_eval`.
* Reporting (P7-07): :func:`render_json_report`, :func:`render_markdown_report`.
* CLI (P7-08): :func:`main` (``python -m subnet_replay.swarm_eval.cli``).
"""
from __future__ import annotations

from .anomaly_rules import AnomalyFinding, detect_anomalies
from .clock_engine import ReplaySchedule, order_replay_events
from .cost_ledger import CostSummary, summarize_costs
from .pipeline import PipelineConfig, PipelineReport, run_swarm_eval
from .reporting import render_json_report, render_markdown_report
from .run_comparator import ComparisonResult, RunMetrics, compare_runs
from .trace_loader import LoadResult, TraceEvent, load_trace_jsonl

__all__ = [
    "TraceEvent",
    "LoadResult",
    "load_trace_jsonl",
    "ReplaySchedule",
    "order_replay_events",
    "AnomalyFinding",
    "detect_anomalies",
    "CostSummary",
    "summarize_costs",
    "RunMetrics",
    "ComparisonResult",
    "compare_runs",
    "PipelineConfig",
    "PipelineReport",
    "run_swarm_eval",
    "render_json_report",
    "render_markdown_report",
    "main",
]


def __getattr__(name: str):
    # Imported lazily so ``python -m subnet_replay.swarm_eval.cli`` does not
    # find the CLI module already loaded by this package's import.
    if name == "main":
        from .cli import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
