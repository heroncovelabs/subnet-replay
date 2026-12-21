"""Multi-tenant parallel write latency SLO report (pure stdlib).

Compares write latency samples from a *baseline* and a *candidate* database
engine benchmark. Each sample is a mapping holding:

``tenant``
    Non-empty str naming the tenant that issued the write.
``latency_ms``
    Finite, non-negative write latency in milliseconds.
``parallelism`` (optional, default ``1``)
    Positive int count of concurrent writers active during the sample.

Samples are grouped by ``(tenant, parallelism)``; both engines must cover
exactly the same groups. For each group the p50, p95 and p99 latencies are
computed with the nearest-rank method (the value at 1-based rank
``ceil(p / 100 * n)`` of the sorted latencies), so every percentile is an
observed value. A group *regresses* when any candidate percentile exceeds the
baseline one by more than ``max_regression_pct`` percent, and *breaches* its
SLO when a candidate percentile exceeds the optional ceiling given for it in
``slo_ms``. Groups are ordered by tenant then parallelism, so identical inputs
in any order yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PERCENTILES",
    "SIGNATURE",
    "EnginePercentiles",
    "GroupComparison",
    "LatencySloReport",
    "build_latency_slo_report",
    "render_latency_slo_report_md",
]

PERCENTILES = (50, 95, 99)
STATUS_PASS = "pass"
STATUS_REGRESSED = "regressed"
STATUS_SLO_BREACH = "slo_breach"
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class EnginePercentiles:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float

    def at(self, percentile: int) -> float:
        """Return the latency recorded for ``percentile`` (one of :data:`PERCENTILES`)."""
        if percentile not in PERCENTILES:
            raise ValueError(f"unsupported percentile {percentile!r}")
        return getattr(self, f"p{percentile}_ms")


@dataclass(frozen=True)
class GroupComparison:
    tenant: str
    parallelism: int
    baseline: EnginePercentiles
    candidate: EnginePercentiles
    regressed_percentiles: tuple[int, ...]
    breached_percentiles: tuple[int, ...]

    @property
    def status(self) -> str:
        """``slo_breach`` beats ``regressed``, which beats ``pass``."""
        if self.breached_percentiles:
            return STATUS_SLO_BREACH
        if self.regressed_percentiles:
            return STATUS_REGRESSED
        return STATUS_PASS

    def delta_ms(self, percentile: int) -> float:
        """Candidate minus baseline latency at ``percentile``."""
        return self.candidate.at(percentile) - self.baseline.at(percentile)

    def delta_pct(self, percentile: int) -> float | None:
        """Relative change at ``percentile`` in percent, ``None`` for a zero baseline."""
        base = self.baseline.at(percentile)
        return None if base == 0 else self.delta_ms(percentile) / base * 100


@dataclass(frozen=True)
class LatencySloReport:
    max_regression_pct: float
    slo_ms: tuple[tuple[int, float], ...]
    groups: tuple[GroupComparison, ...]

    @property
    def passed(self) -> bool:
        """``True`` when every group has status ``pass``."""
        return all(group.status == STATUS_PASS for group in self.groups)

    @property
    def tenants(self) -> tuple[str, ...]:
        return tuple(sorted({group.tenant for group in self.groups}))


def _parse_sample(sample: Any, side: str, index: int) -> tuple[str, int, float]:
    if not isinstance(sample, Mapping):
        raise TypeError(f"{side} sample {index}: must be a mapping, got {type(sample).__name__}")
    tenant = sample.get("tenant")
    if not isinstance(tenant, str) or not tenant.strip():
        raise ValueError(f"{side} sample {index}: tenant must be a non-empty string")
    if "latency_ms" not in sample:
        raise ValueError(f"{side} sample {index}: missing required field 'latency_ms'")
    latency = sample["latency_ms"]
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError(f"{side} sample {index}: latency_ms must be a number")
    if not math.isfinite(latency) or latency < 0:
        raise ValueError(f"{side} sample {index}: latency_ms must be finite and non-negative")
    parallelism = sample.get("parallelism", 1)
    if isinstance(parallelism, bool) or not isinstance(parallelism, int) or parallelism < 1:
        raise ValueError(f"{side} sample {index}: parallelism must be a positive int")
    return tenant, parallelism, float(latency)


def _group(samples: Iterable[Mapping[str, Any]], side: str) -> dict[tuple[str, int], list[float]]:
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError(f"{side} samples must be an iterable of mappings")
    groups: dict[tuple[str, int], list[float]] = {}
    for index, sample in enumerate(samples):
        tenant, parallelism, latency = _parse_sample(sample, side, index)
        groups.setdefault((tenant, parallelism), []).append(latency)
    if not groups:
        raise ValueError(f"{side} samples must not be empty")
    return groups


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def _percentiles(latencies: list[float]) -> EnginePercentiles:
    ordered = sorted(latencies)
    p50, p95, p99 = (_nearest_rank(ordered, percentile) for percentile in PERCENTILES)
    return EnginePercentiles(count=len(ordered), p50_ms=p50, p95_ms=p95, p99_ms=p99)


def _validate_slo(slo_ms: Mapping[int, float] | None) -> tuple[tuple[int, float], ...]:
    if slo_ms is None:
        return ()
    if not isinstance(slo_ms, Mapping):
        raise TypeError("slo_ms must be a mapping of percentile to ceiling in ms")
    ceilings: list[tuple[int, float]] = []
    for percentile, ceiling in slo_ms.items():
        if isinstance(percentile, bool) or percentile not in PERCENTILES:
            raise ValueError(f"slo_ms percentile must be one of {PERCENTILES}, got {percentile!r}")
        if isinstance(ceiling, bool) or not isinstance(ceiling, (int, float)):
            raise ValueError(f"slo_ms[{percentile}] must be a number")
        if not math.isfinite(ceiling) or ceiling <= 0:
            raise ValueError(f"slo_ms[{percentile}] must be finite and positive")
        ceilings.append((percentile, float(ceiling)))
    return tuple(sorted(ceilings))


def _format_key(key: tuple[str, int]) -> str:
    return f"{key[0]}@{key[1]}"


def build_latency_slo_report(
    baseline: Iterable[Mapping[str, Any]],
    candidate: Iterable[Mapping[str, Any]],
    *,
    max_regression_pct: float = 10.0,
    slo_ms: Mapping[int, float] | None = None,
) -> LatencySloReport:
    """Compare ``baseline`` and ``candidate`` write samples per tenant and parallelism.

    Raises :class:`TypeError` for inputs of the wrong shape and
    :class:`ValueError` for malformed samples, empty sides, mismatched
    ``(tenant, parallelism)`` coverage or invalid thresholds.
    """
    if isinstance(max_regression_pct, bool) or not isinstance(max_regression_pct, (int, float)):
        raise ValueError("max_regression_pct must be a number")
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0:
        raise ValueError("max_regression_pct must be finite and non-negative")
    ceilings = _validate_slo(slo_ms)
    base_groups = _group(baseline, "baseline")
    cand_groups = _group(candidate, "candidate")

    only_base = sorted(base_groups.keys() - cand_groups.keys())
    only_cand = sorted(cand_groups.keys() - base_groups.keys())
    if only_base or only_cand:
        parts = []
        if only_base:
            parts.append("missing from candidate: " + ", ".join(map(_format_key, only_base)))
        if only_cand:
            parts.append("missing from baseline: " + ", ".join(map(_format_key, only_cand)))
        raise ValueError("tenant/parallelism groups differ; " + "; ".join(parts))

    factor = 1 + max_regression_pct / 100
    comparisons: list[GroupComparison] = []
    for key in sorted(base_groups):
        base = _percentiles(base_groups[key])
        cand = _percentiles(cand_groups[key])
        regressed = tuple(p for p in PERCENTILES if cand.at(p) > base.at(p) * factor)
        breached = tuple(p for p, ceiling in ceilings if cand.at(p) > ceiling)
        comparisons.append(
            GroupComparison(
                tenant=key[0],
                parallelism=key[1],
                baseline=base,
                candidate=cand,
                regressed_percentiles=regressed,
                breached_percentiles=breached,
            )
        )
    return LatencySloReport(
        max_regression_pct=float(max_regression_pct),
        slo_ms=ceilings,
        groups=tuple(comparisons),
    )


def _format_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def render_latency_slo_report_md(report: LatencySloReport) -> str:
    """Render ``report`` as a Markdown section signed by :data:`SIGNATURE`."""
    verdict = "PASS" if report.passed else "FAIL"
    lines = [
        "# Parallel write latency SLO report",
        "",
        f"Graded verdict: **{verdict}** (regression tolerance {report.max_regression_pct:.2f}%)",
    ]
    if report.slo_ms:
        budget = ", ".join(f"p{p} <= {ceiling:.3f} ms" for p, ceiling in report.slo_ms)
        lines.append(f"Candidate SLO ceilings: {budget}")
    header = ["tenant", "parallelism", "samples (base/cand)"]
    for percentile in PERCENTILES:
        header += [f"p{percentile} base (ms)", f"p{percentile} cand (ms)", f"p{percentile} delta"]
    header.append("status")
    lines += ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for group in report.groups:
        cells = [group.tenant, str(group.parallelism), f"{group.baseline.count}/{group.candidate.count}"]
        for percentile in PERCENTILES:
            cells += [
                f"{group.baseline.at(percentile):.3f}",
                f"{group.candidate.at(percentile):.3f}",
                _format_pct(group.delta_pct(percentile)),
            ]
        cells.append(group.status)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Benchmarks replayed from the public repo harness. — {SIGNATURE}"]
    return "\n".join(lines) + "\n"
