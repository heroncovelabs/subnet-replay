"""Daily Software Factory KPI summary (pure stdlib).

Summarizes one day of delivery decisions: accepted deliveries, acceptance rate
and tier mix, rendered as Markdown signed by The Ormas team.

Each record is a mapping with:

* ``delivery_id`` (non-empty str, surrounding whitespace is stripped)
* ``day`` (:class:`datetime.date` or ``"YYYY-MM-DD"`` str)
* ``accepted`` (bool)
* ``tier``: ``"Graded"`` or ``"Ungraded"``
* ``repo``: ``"public repo"`` or ``"private repo"``

Other keys are ignored. Every record is validated, but only records for the
requested day are counted, and a ``delivery_id`` may appear once per day.

The acceptance rate is accepted deliveries over all deliveries recorded for the
day. The tier mix splits the *accepted* deliveries by tier and, separately, by
repo visibility. A ratio with a zero denominator is ``None`` (``n/a`` in text).

The rendered text is safe to share externally: it holds only fixed labels,
counts, percentages and the day. No delivery identifier or other free-form
input is ever copied into it, and error messages never echo input values.
"""
from __future__ import annotations

import datetime
import decimal
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "REPO_VISIBILITIES",
    "SIGNATURE",
    "TIERS",
    "DailyFactoryKpiSummary",
    "MixEntry",
    "build_daily_factory_kpi_summary",
    "render_daily_factory_kpi_summary",
]

TIERS = ("Graded", "Ungraded")
REPO_VISIBILITIES = ("public repo", "private repo")
SIGNATURE = "The Ormas team"

_CONTEXT = decimal.Context(prec=28, rounding=ROUND_HALF_UP)
_DAY_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class MixEntry:
    """Accepted deliveries carrying one label, and their share of all accepted."""

    label: str
    accepted: int
    share: Decimal | None


@dataclass(frozen=True)
class DailyFactoryKpiSummary:
    """KPIs for one day. Mix entries follow :data:`TIERS` / :data:`REPO_VISIBILITIES`."""

    day: datetime.date
    total_deliveries: int
    accepted_deliveries: int
    acceptance_rate: Decimal | None
    tier_mix: tuple[MixEntry, ...]
    repo_mix: tuple[MixEntry, ...]


def build_daily_factory_kpi_summary(
    records: Iterable[Mapping[str, Any]], day: datetime.date | str
) -> DailyFactoryKpiSummary:
    """Summarize the records of ``day``; input order never changes the result.

    Raises :class:`TypeError` when ``records`` is not an iterable of mappings or
    ``day`` is neither a date nor a string, and :class:`ValueError` for a
    malformed day or record, or a ``delivery_id`` repeated within one day.
    """
    report_day = _parse_day(day, "day")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")

    seen: set[tuple[datetime.date, str]] = set()
    total = 0
    tiers: Counter[str] = Counter()
    repos: Counter[str] = Counter()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index}: must be a mapping")
        delivery_id = record.get("delivery_id")
        if not isinstance(delivery_id, str) or not delivery_id.strip():
            raise ValueError(f"record {index}: delivery_id must be a non-empty string")
        try:
            record_day = _parse_day(record.get("day"), f"record {index}: day")
        except TypeError as error:
            raise ValueError(str(error)) from None
        accepted = record.get("accepted")
        if not isinstance(accepted, bool):
            raise ValueError(f"record {index}: accepted must be a bool")
        tier = _require_choice(record, "tier", TIERS, index)
        repo = _require_choice(record, "repo", REPO_VISIBILITIES, index)

        key = (record_day, delivery_id.strip())
        if key in seen:
            raise ValueError(f"record {index}: duplicate delivery_id for its day")
        seen.add(key)

        if record_day == report_day:
            total += 1
            if accepted:
                tiers[tier] += 1
                repos[repo] += 1

    accepted_total = sum(tiers.values())
    return DailyFactoryKpiSummary(
        day=report_day,
        total_deliveries=total,
        accepted_deliveries=accepted_total,
        acceptance_rate=_ratio(accepted_total, total),
        tier_mix=_mix(tiers, TIERS, accepted_total),
        repo_mix=_mix(repos, REPO_VISIBILITIES, accepted_total),
    )


def render_daily_factory_kpi_summary(summary: DailyFactoryKpiSummary) -> str:
    """Render ``summary`` as Markdown ending with the team signature."""
    lines = [
        f"# Software Factory daily KPI summary: {summary.day.isoformat()}",
        "",
        f"- Accepted deliveries: {summary.accepted_deliveries} of {summary.total_deliveries}",
        f"- Acceptance rate: {_percent(summary.acceptance_rate)}",
    ]
    for title, entries in (("Tier mix", summary.tier_mix), ("Repo mix", summary.repo_mix)):
        lines += ["", f"## {title} (accepted deliveries)", ""]
        lines += [f"- {e.label}: {e.accepted} ({_percent(e.share)})" for e in entries]
    lines += ["", f"— {SIGNATURE}"]
    return "\n".join(lines) + "\n"


def _parse_day(value: Any, label: str) -> datetime.date:
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return datetime.date(value.year, value.month, value.day)
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a date or a YYYY-MM-DD string")
    if _DAY_PATTERN.fullmatch(value):
        try:
            return datetime.date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError(f"{label} must be a valid YYYY-MM-DD date")


def _require_choice(
    record: Mapping[str, Any], key: str, choices: tuple[str, ...], index: int
) -> str:
    value = record.get(key)
    if not isinstance(value, str) or value not in choices:
        allowed = " or ".join(f'"{choice}"' for choice in choices)
        raise ValueError(f"record {index}: {key} must be {allowed}")
    return value


def _ratio(part: int, whole: int) -> Decimal | None:
    return _CONTEXT.divide(Decimal(part), Decimal(whole)) if whole else None


def _mix(counts: Counter[str], labels: tuple[str, ...], whole: int) -> tuple[MixEntry, ...]:
    return tuple(MixEntry(label, counts[label], _ratio(counts[label], whole)) for label in labels)


def _percent(ratio: Decimal | None) -> str:
    if ratio is None:
        return "n/a"
    scaled = _CONTEXT.multiply(ratio, Decimal(100))
    return f"{scaled.quantize(Decimal('0.01'), context=_CONTEXT)}%"
