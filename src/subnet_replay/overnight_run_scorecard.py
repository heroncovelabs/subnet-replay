"""Overnight autonomous pipeline scorecard (stdlib only).

One overnight run of the Graded pipeline is summarized from three inputs:

* ``jobs``: mappings or objects, one per job, each supplying ``job_id``
  (non-empty str, unique), ``tier`` (non-empty str), ``repo`` (``"public"`` or
  ``"private"``, shown as "public repo" / "private repo"), ``status`` (one of
  :data:`STATUSES`) and optionally ``settled_usd`` (``int``, ``float``, ``str``
  or ``Decimal``, finite and non-negative; floats go through their shortest
  ``repr``; defaults to ``0``);
* ``anomalies``: mappings or objects supplying ``kind`` (non-empty str),
  ``severity`` (one of :data:`SEVERITIES`) and optionally ``detail`` (str);
* the run window ``[window_start_s, window_end_s)`` in seconds plus
  ``outages``, an iterable of ``(start_s, end_s)`` pairs. Outages may overlap
  or extend past the window; only the covered part of the window counts.

:func:`build_scorecard` condenses them into an :class:`OvernightScorecard`
(accepted count, settled spend by tier, anomalies and uptime) and
:func:`render_scorecard_markdown` renders it, signed as "The Ormas team".
Invalid input raises :class:`TypeError` or :class:`ValueError`. Identical
inputs always render byte-identical output.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable

__all__ = [
    "REPOS",
    "SEVERITIES",
    "SIGNATURE",
    "STATUSES",
    "AnomalySummary",
    "OvernightScorecard",
    "TierSpend",
    "build_scorecard",
    "render_scorecard_markdown",
]

STATUSES = ("accepted", "rejected", "failed")
SEVERITIES = ("critical", "warning", "info")
REPOS = ("public", "private")
SIGNATURE = "The Ormas team"

# Addition never rounds in this context, whatever the magnitude of the operands.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)

_MISSING = object()


@dataclass(frozen=True)
class TierSpend:
    tier: str
    jobs: int
    accepted: int
    settled_usd: Decimal


@dataclass(frozen=True)
class AnomalySummary:
    kind: str
    severity: str
    detail: str


@dataclass(frozen=True)
class OvernightScorecard:
    run_id: str
    status_counts: tuple[tuple[str, int], ...]
    accepted_by_repo: tuple[tuple[str, int], ...]
    tiers: tuple[TierSpend, ...]
    anomalies: tuple[AnomalySummary, ...]
    window_s: float
    downtime_s: float

    @property
    def total_jobs(self) -> int:
        return sum(count for _, count in self.status_counts)

    @property
    def accepted(self) -> int:
        return dict(self.status_counts)["accepted"]

    @property
    def acceptance_rate(self) -> float | None:
        """Accepted share of all jobs, or ``None`` when there were no jobs."""
        total = self.total_jobs
        return self.accepted / total if total else None

    @property
    def total_settled_usd(self) -> Decimal:
        total = Decimal(0)
        for tier in self.tiers:
            total = _EXACT.add(total, tier.settled_usd)
        return total

    @property
    def anomaly_counts(self) -> tuple[tuple[str, int], ...]:
        return tuple((sev, sum(1 for a in self.anomalies if a.severity == sev)) for sev in SEVERITIES)

    @property
    def uptime_ratio(self) -> float:
        return 1.0 - self.downtime_s / self.window_s


def build_scorecard(
    jobs: Iterable[Any],
    *,
    run_id: str,
    window_start_s: float,
    window_end_s: float,
    outages: Iterable[Any] = (),
    anomalies: Iterable[Any] = (),
) -> OvernightScorecard:
    """Summarize one overnight run into an :class:`OvernightScorecard`."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"run_id must be a non-empty str, got {run_id!r}")
    start = _seconds(window_start_s, "window_start_s")
    end = _seconds(window_end_s, "window_end_s")
    if end <= start:
        raise ValueError(f"window_end_s must be after window_start_s, got {window_start_s!r}..{window_end_s!r}")

    statuses = dict.fromkeys(STATUSES, 0)
    repos = dict.fromkeys(REPOS, 0)
    tiers: dict[str, list[Any]] = {}
    seen: set[str] = set()
    for index, job in enumerate(_items(jobs, "jobs"), start=1):
        job_id, tier, repo, status, settled = _parse_job(job, index)
        if job_id in seen:
            raise ValueError(f"job {index}: duplicate job_id {job_id!r}")
        seen.add(job_id)
        statuses[status] += 1
        entry = tiers.setdefault(tier, [0, 0, Decimal(0)])
        entry[0] += 1
        entry[2] = _EXACT.add(entry[2], settled)
        if status == "accepted":
            repos[repo] += 1
            entry[1] += 1

    parsed_anomalies = [_parse_anomaly(item, index) for index, item in enumerate(_items(anomalies, "anomalies"), start=1)]
    parsed_anomalies.sort(key=lambda a: (SEVERITIES.index(a.severity), a.kind, a.detail))

    return OvernightScorecard(
        run_id=run_id,
        status_counts=tuple(statuses.items()),
        accepted_by_repo=tuple((f"{repo} repo", count) for repo, count in repos.items()),
        tiers=tuple(TierSpend(name, *tiers[name]) for name in sorted(tiers)),
        anomalies=tuple(parsed_anomalies),
        window_s=end - start,
        downtime_s=_downtime(outages, start, end),
    )


def render_scorecard_markdown(card: OvernightScorecard) -> str:
    """Render ``card`` as a Markdown report signed as :data:`SIGNATURE`."""
    statuses = ", ".join(f"{count} {status}" for status, count in card.status_counts)
    repos = ", ".join(f"{repo} {count}" for repo, count in card.accepted_by_repo)
    rate = card.acceptance_rate
    severities = ", ".join(f"{count} {sev}" for sev, count in card.anomaly_counts if count)
    lines = [
        f"## Overnight Graded pipeline scorecard: `{_md_code(card.run_id)}`",
        "",
        f"- **Accepted:** {card.accepted} of {card.total_jobs} jobs ({statuses})",
        f"- **Acceptance rate:** {'n/a' if rate is None else _fmt_pct(rate)}",
        f"- **Accepted by repo:** {repos}",
        f"- **Settled spend:** {_fmt_usd(card.total_settled_usd)} USD",
        f"- **Uptime:** {_fmt_pct(card.uptime_ratio)} "
        f"(downtime {card.downtime_s:.2f} s of {card.window_s:.2f} s)",
        f"- **Anomalies:** {len(card.anomalies)}" + (f" ({severities})" if severities else ""),
        "",
        "### Settled spend by tier",
        "",
    ]
    if card.tiers:
        lines += ["| Tier | Jobs | Accepted | Settled (USD) |", "|---|---:|---:|---:|"]
        lines += [
            f"| {_md_cell(t.tier)} | {t.jobs} | {t.accepted} | {_fmt_usd(t.settled_usd)} |" for t in card.tiers
        ]
    else:
        lines.append("No jobs were recorded.")
    lines += ["", "### Anomalies", ""]
    if card.anomalies:
        lines += ["| Severity | Kind | Detail |", "|---|---|---|"]
        lines += [
            f"| {a.severity} | {_md_cell(a.kind)} | {_md_cell(a.detail) or '-'} |" for a in card.anomalies
        ]
    else:
        lines.append("No anomalies were recorded.")
    lines += ["", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"


def _parse_job(job: Any, index: int) -> tuple[str, str, str, str, Decimal]:
    label = f"job {index}"
    job_id = _text(_field(job, label, "job_id"), f"{label}: job_id")
    tier = _text(_field(job, label, "tier"), f"{label}: tier")
    repo = _field(job, label, "repo")
    if repo not in REPOS:
        raise ValueError(f"{label}: repo must be one of {REPOS}, got {repo!r}")
    status = _field(job, label, "status")
    if status not in STATUSES:
        raise ValueError(f"{label}: status must be one of {STATUSES}, got {status!r}")
    return job_id, tier, repo, status, _usd(_get(job, "settled_usd", 0), f"{label}: settled_usd")


def _parse_anomaly(item: Any, index: int) -> AnomalySummary:
    label = f"anomaly {index}"
    kind = _text(_field(item, label, "kind"), f"{label}: kind")
    severity = _field(item, label, "severity")
    if severity not in SEVERITIES:
        raise ValueError(f"{label}: severity must be one of {SEVERITIES}, got {severity!r}")
    detail = _get(item, "detail", "")
    if detail is None:
        detail = ""
    if not isinstance(detail, str):
        raise TypeError(f"{label}: detail must be a str, got {detail!r}")
    return AnomalySummary(kind, severity, _clean(detail.strip()))


def _downtime(outages: Iterable[Any], start: float, end: float) -> float:
    """Seconds of ``[start, end)`` covered by the union of ``outages``."""
    spans = []
    for index, outage in enumerate(_items(outages, "outages"), start=1):
        label = f"outage {index}"
        if isinstance(outage, (str, bytes, Mapping)):
            raise TypeError(f"{label} must be a (start_s, end_s) pair, got {outage!r}")
        try:
            lo, hi = outage
        except (TypeError, ValueError):
            raise TypeError(f"{label} must be a (start_s, end_s) pair, got {outage!r}") from None
        lo, hi = _seconds(lo, f"{label} start_s"), _seconds(hi, f"{label} end_s")
        if hi < lo:
            raise ValueError(f"{label} ends before it starts: {outage!r}")
        lo, hi = max(lo, start), min(hi, end)
        if lo < hi:
            spans.append((lo, hi))
    covered: list[float] = []
    cursor = start
    for lo, hi in sorted(spans):
        lo = max(lo, cursor)
        if lo < hi:
            covered.append(hi - lo)
            cursor = hi
    return math.fsum(covered)


def _items(value: Any, name: str) -> Iterable[Any]:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable, got {type(value).__name__}")
    try:
        return iter(value)
    except TypeError:
        raise TypeError(f"{name} must be an iterable, got {type(value).__name__}") from None


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty str, got {value!r}")
    return _clean(value.strip())


def _seconds(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return float(value)


def _usd(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"{label} must be a number, got {value!r}")
    try:
        amount = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"{label} is not a valid number: {value!r}") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return amount


def _field(source: Any, label: str, name: str) -> Any:
    value = _get(source, name)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value


def _get(source: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _clean(text: str) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _md_code(text: str) -> str:
    return _clean(text).replace("`", "'")


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100:.2f}%"


def _fmt_usd(value: Decimal) -> str:
    return format(value, "f")
