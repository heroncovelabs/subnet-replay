"""Swarm Eval Replay Suite."""
from __future__ import annotations

from typing import Any

from .anomaly_rules import AnomalyFinding, detect_anomalies
from .clock_engine import ReplaySchedule, order_replay_events
from .cost_ledger import CostSummary, summarize_costs
from .pipeline import PipelineConfig, PipelineReport, run_swarm_eval
from .reporting import render_json_report, render_markdown_report
from .run_comparator import ComparisonResult, RunMetrics, compare_runs
from .trace_loader import LoadResult, TraceEvent, load_trace_jsonl

__all__ = [
    "AnomalyFinding",
    "ComparisonResult",
    "CostSummary",
    "LoadResult",
    "PipelineConfig",
    "PipelineReport",
    "ReplaySchedule",
    "RunMetrics",
    "TraceEvent",
    "compare_runs",
    "detect_anomalies",
    "load_trace_jsonl",
    "main",
    "order_replay_events",
    "render_json_report",
    "render_markdown_report",
    "run_swarm_eval",
    "summarize_costs",
]


def __getattr__(name: str) -> Any:
    # ``main`` is imported lazily so ``python -m subnet_replay.swarm_eval.cli``
    # does not find the cli module already imported by its package.
    if name == "main":
        from .cli import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
