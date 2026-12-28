"""End-to-end swarm evaluation pipeline composing the Wave 1 modules (P7-06).

:func:`run_swarm_eval` loads JSONL trace text, orders the accepted events
canonically by ``(timestamp_s, event_id)``, runs anomaly rules and cost
summaries over that same canonical order, and evaluates a release gate.

Gate rules:

* Default (``strict=False``): the gate fails if any ``critical`` anomaly exists.
* Strict (``strict=True``): the gate also fails if any line was quarantined,
  any late event exists, or any anomaly exists at all.

``failure_reasons`` is a deterministic tuple of ``"name=count"`` strings in a
fixed order: ``quarantined_lines``, ``late_events``, ``anomalies`` (strict only)
and ``critical_anomalies``.
"""
from __future__ import annotations

from dataclasses import dataclass

from .anomaly_rules import AnomalyFinding, detect_anomalies
from .clock_engine import ReplaySchedule, order_replay_events
from .cost_ledger import CostSummary, summarize_costs
from .trace_loader import LoadResult, TraceEvent, load_trace_jsonl

__all__ = ["PipelineConfig", "PipelineReport", "run_swarm_eval"]

_CRITICAL = "critical"


@dataclass(frozen=True)
class PipelineConfig:
    """Thresholds and gate mode for :func:`run_swarm_eval`."""

    allowed_lateness_s: float = 0.0
    latency_spike_s: float = 300.0
    min_lease_ttl_s: float = 120.0
    no_delivery_streak_threshold: int = 3
    strict: bool = False


@dataclass(frozen=True)
class PipelineReport:
    """Result of one pipeline run."""

    load_result: LoadResult
    schedule: ReplaySchedule
    anomalies: tuple[AnomalyFinding, ...]
    costs: CostSummary
    gate_passed: bool
    failure_reasons: tuple[str, ...]


def _gate(
    config: PipelineConfig,
    load_result: LoadResult,
    schedule: ReplaySchedule,
    anomalies: tuple[AnomalyFinding, ...],
) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    quarantined = len(load_result.quarantined)
    late = len(schedule.late_event_ids)
    critical = sum(1 for f in anomalies if f.severity == _CRITICAL)

    if config.strict:
        if quarantined:
            reasons.append(f"quarantined_lines={quarantined}")
        if late:
            reasons.append(f"late_events={late}")
        if anomalies:
            reasons.append(f"anomalies={len(anomalies)}")
    if critical:
        reasons.append(f"critical_anomalies={critical}")
    return not reasons, tuple(reasons)


def run_swarm_eval(jsonl_text: str, config: PipelineConfig | None = None) -> PipelineReport:
    """Run the full swarm evaluation over ``jsonl_text``.

    Raises ``TypeError`` if ``jsonl_text`` is not a ``str`` or ``config`` is not
    a :class:`PipelineConfig`; invalid thresholds raise the errors of the
    underlying Wave 1 modules.
    """
    if config is None:
        config = PipelineConfig()
    if not isinstance(config, PipelineConfig):
        raise TypeError("config must be a PipelineConfig or None")

    load_result = load_trace_jsonl(jsonl_text)
    # Lateness is defined in arrival order, so the schedule gets the events as
    # loaded; it sorts them canonically itself.
    schedule = order_replay_events(
        load_result.events, allowed_lateness_s=config.allowed_lateness_s
    )
    # Downstream rules receive the canonical order (timestamp_s, event_id).
    canonical: list[TraceEvent] = sorted(
        load_result.events, key=lambda e: (e.timestamp_s, e.event_id)
    )
    anomalies = detect_anomalies(
        canonical,
        latency_spike_s=config.latency_spike_s,
        min_lease_ttl_s=config.min_lease_ttl_s,
        no_delivery_streak_threshold=config.no_delivery_streak_threshold,
    )
    costs = summarize_costs(canonical)
    gate_passed, failure_reasons = _gate(config, load_result, schedule, anomalies)

    return PipelineReport(
        load_result=load_result,
        schedule=schedule,
        anomalies=anomalies,
        costs=costs,
        gate_passed=gate_passed,
        failure_reasons=failure_reasons,
    )
