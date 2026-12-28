"""End-to-end swarm eval pipeline (ticket P7-06).

:func:`run_swarm_eval` composes the Wave 1 modules:

1. :func:`~.trace_loader.load_trace_jsonl` parses the JSONL text;
2. :func:`~.clock_engine.order_replay_events` scans the events in arrival
   order to flag late events and build the canonical replay order;
3. the events are re-ordered canonically by ``(timestamp_s, event_id)`` and
   fed to :func:`~.anomaly_rules.detect_anomalies`;
4. the canonically ordered ``accepted``/``failed`` events are fed to
   :func:`~.cost_ledger.summarize_costs` (other statuses, such as
   ``no_delivery``, are not billable jobs).

Gate: the run fails on any ``critical`` anomaly. With ``strict=True`` it also
fails on any quarantined line, any late event, or any anomaly at all.
``failure_reasons`` lists the failed checks in that fixed order.
"""
from __future__ import annotations

from dataclasses import dataclass

from .anomaly_rules import AnomalyFinding, detect_anomalies
from .clock_engine import ReplaySchedule, order_replay_events
from .cost_ledger import ACCEPTED, FAILED, CostSummary, summarize_costs
from .trace_loader import LoadResult, TraceEvent, load_trace_jsonl

__all__ = ["PipelineConfig", "PipelineReport", "run_swarm_eval"]

CRITICAL = "critical"
_BILLABLE_STATUSES = (ACCEPTED, FAILED)


@dataclass(frozen=True)
class PipelineConfig:
    allowed_lateness_s: float = 0.0
    latency_spike_s: float = 300.0
    min_lease_ttl_s: float = 120.0
    no_delivery_streak_threshold: int = 3
    strict: bool = False


@dataclass(frozen=True)
class PipelineReport:
    load_result: LoadResult
    schedule: ReplaySchedule
    anomalies: tuple[AnomalyFinding, ...]
    costs: CostSummary
    gate_passed: bool
    failure_reasons: tuple[str, ...]


def _canonical_order(events: tuple[TraceEvent, ...]) -> tuple[TraceEvent, ...]:
    # Same key as the clock engine, so this matches ``schedule.ordered_ids``.
    return tuple(sorted(events, key=lambda event: (event.timestamp_s, event.event_id)))


def _failure_reasons(
    load_result: LoadResult,
    schedule: ReplaySchedule,
    anomalies: tuple[AnomalyFinding, ...],
    strict: bool,
) -> tuple[str, ...]:
    reasons = []
    critical = sum(1 for finding in anomalies if finding.severity == CRITICAL)
    if critical:
        reasons.append(f"critical_anomalies={critical}")
    if strict:
        if load_result.quarantined:
            reasons.append(f"quarantined_lines={len(load_result.quarantined)}")
        if schedule.late_event_ids:
            reasons.append(f"late_events={len(schedule.late_event_ids)}")
        if anomalies:
            reasons.append(f"anomalies={len(anomalies)}")
    return tuple(reasons)


def run_swarm_eval(jsonl_text: str, config: PipelineConfig | None = None) -> PipelineReport:
    """Load, order, check and cost a JSONL trace, then evaluate the gate."""
    if config is None:
        config = PipelineConfig()

    load_result = load_trace_jsonl(jsonl_text)
    schedule = order_replay_events(
        load_result.events, allowed_lateness_s=config.allowed_lateness_s
    )
    ordered = _canonical_order(load_result.events)
    anomalies = detect_anomalies(
        ordered,
        latency_spike_s=config.latency_spike_s,
        min_lease_ttl_s=config.min_lease_ttl_s,
        no_delivery_streak_threshold=config.no_delivery_streak_threshold,
    )
    costs = summarize_costs(event for event in ordered if event.status in _BILLABLE_STATUSES)
    failure_reasons = _failure_reasons(load_result, schedule, anomalies, config.strict)

    return PipelineReport(
        load_result=load_result,
        schedule=schedule,
        anomalies=anomalies,
        costs=costs,
        gate_passed=not failure_reasons,
        failure_reasons=failure_reasons,
    )
