"""Public repo vs private repo spend-mix and delivery-share tracker (pure stdlib).

Given per-day spend and delivery records for the two repo tiers, the tracker
reports, for every day in the covered range, the rolling spend mix, the
rolling delivery share and the utilization of each tier's daily cap.

Input records
-------------
``records`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Other keys are ignored.

``day``
    Non-negative ``int`` day index. Records may arrive in any order and
    several records may share a day; they are summed per tier.
``tier``
    :data:`TIER_PUBLIC_REPO` or :data:`TIER_PRIVATE_REPO`.
``spend``
    Non-negative spend for the record.
``deliveries``
    Non-negative ``int`` count of deliveries for the record.

Numbers are finite ``int``, ``float`` or ``Decimal`` values (``bool`` is
rejected). Floats are converted through their shortest ``repr`` so ``0.1`` is
exactly ``Decimal("0.1")``.

Report
------
The report covers every day from the smallest to the largest ``day`` seen;
days without records count as zero spend and zero deliveries. The rolling
window for a day holds that day and up to ``window_days - 1`` preceding days
of the covered range, so early days use a shorter window (``window_days`` on
each :class:`TierMixDay` gives the actual length).

* Spend and delivery shares are a tier's rolling total over the combined
  rolling total of both tiers, as a percentage. They are ``None`` when the
  combined total is zero.
* Daily cap utilization is the day's spend over the tier's daily cap.
* Rolling cap utilization is the rolling spend over the cap multiplied by the
  number of days in the window.

Percentages are rounded half-up to :data:`PERCENT_PLACES`. All arithmetic
uses a local decimal context, so results never depend on the caller's global
decimal context.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DEFAULT_WINDOW_DAYS",
    "PERCENT_PLACES",
    "SIGNATURE",
    "TIER_LABELS",
    "TIER_PRIVATE_REPO",
    "TIER_PUBLIC_REPO",
    "TIERS",
    "TierDayStats",
    "TierMixDay",
    "TierMixReport",
    "format_tier_mix_report",
    "track_tier_mix",
]

TIER_PUBLIC_REPO = "public_repo"
TIER_PRIVATE_REPO = "private_repo"
TIERS = (TIER_PUBLIC_REPO, TIER_PRIVATE_REPO)
TIER_LABELS = {TIER_PUBLIC_REPO: "public repo", TIER_PRIVATE_REPO: "private repo"}

DEFAULT_WINDOW_DAYS = 7
#: Percentages are quantized to this exponent.
PERCENT_PLACES = Decimal("0.01")

SIGNATURE = "The Ormas team"

_CONTEXT = decimal.Context(prec=28, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_MISSING = object()


@dataclass(frozen=True)
class TierDayStats:
    """Spend, delivery and cap figures for one tier on one day."""

    spend: Decimal
    deliveries: int
    rolling_spend: Decimal
    rolling_deliveries: int
    spend_share_pct: Decimal | None
    delivery_share_pct: Decimal | None
    daily_cap: Decimal
    cap_utilization_pct: Decimal
    rolling_cap_utilization_pct: Decimal

    @property
    def cap_exceeded(self) -> bool:
        """Whether the day's spend went over the daily cap."""
        return self.spend > self.daily_cap


@dataclass(frozen=True)
class TierMixDay:
    """Rolling public repo vs private repo mix for one day."""

    day: int
    window_days: int
    public_repo: TierDayStats
    private_repo: TierDayStats


@dataclass(frozen=True)
class TierMixReport:
    """Day-by-day tier mix over the covered range."""

    window_days: int
    days: tuple[TierMixDay, ...]


def track_tier_mix(
    records: Iterable[Any],
    daily_caps: Mapping[str, Any],
    window_days: int = DEFAULT_WINDOW_DAYS,
) -> TierMixReport:
    """Build the rolling public repo vs private repo mix for ``records``.

    ``daily_caps`` maps each of :data:`TIERS` to a positive daily spend cap.
    ``window_days`` is the positive rolling window length in days.

    Raises :class:`TypeError` for non-iterable input, non-record items,
    non-mapping caps or values of the wrong type. Raises :class:`ValueError`
    for a non-positive window, missing or non-positive caps, missing fields,
    unknown tiers, negative days, and negative spend or deliveries.
    """
    if isinstance(window_days, bool) or not isinstance(window_days, int):
        raise TypeError(f"window_days must be an int, got {type(window_days).__name__}")
    if window_days <= 0:
        raise ValueError(f"window_days must be positive, got {window_days}")
    caps = _parse_caps(daily_caps)
    totals = _parse_records(records)
    if not totals:
        return TierMixReport(window_days=window_days, days=())

    first, last = min(totals), max(totals)
    empty = {tier: (_ZERO, 0) for tier in TIERS}
    series = [totals.get(day, empty) for day in range(first, last + 1)]

    days: list[TierMixDay] = []
    for index, day_totals in enumerate(series):
        window = series[max(0, index - window_days + 1) : index + 1]
        rolling = {
            tier: (
                _decimal_sum(entry[tier][0] for entry in window),
                sum(entry[tier][1] for entry in window),
            )
            for tier in TIERS
        }
        spend_total = _CONTEXT.add(rolling[TIER_PUBLIC_REPO][0], rolling[TIER_PRIVATE_REPO][0])
        delivery_total = rolling[TIER_PUBLIC_REPO][1] + rolling[TIER_PRIVATE_REPO][1]

        stats = {}
        for tier in TIERS:
            spend, deliveries = day_totals[tier]
            rolling_spend, rolling_deliveries = rolling[tier]
            cap = caps[tier]
            stats[tier] = TierDayStats(
                spend=spend,
                deliveries=deliveries,
                rolling_spend=rolling_spend,
                rolling_deliveries=rolling_deliveries,
                spend_share_pct=_percent_or_none(rolling_spend, spend_total),
                delivery_share_pct=_percent_or_none(Decimal(rolling_deliveries), Decimal(delivery_total)),
                daily_cap=cap,
                cap_utilization_pct=_percent(spend, cap),
                rolling_cap_utilization_pct=_percent(
                    rolling_spend, _CONTEXT.multiply(cap, Decimal(len(window)))
                ),
            )
        days.append(
            TierMixDay(
                day=first + index,
                window_days=len(window),
                public_repo=stats[TIER_PUBLIC_REPO],
                private_repo=stats[TIER_PRIVATE_REPO],
            )
        )
    return TierMixReport(window_days=window_days, days=tuple(days))


def format_tier_mix_report(report: TierMixReport) -> str:
    """Render ``report`` as a Markdown table signed by the Ormas team."""
    lines = [
        f"# Public repo vs private repo mix ({report.window_days}-day rolling)",
        "",
    ]
    if report.days:
        lines += [
            "| Day | Public repo spend % | Private repo spend % "
            "| Public repo delivery % | Private repo delivery % "
            "| Public repo cap % | Private repo cap % |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for entry in report.days:
            public, private = entry.public_repo, entry.private_repo
            cells = [
                str(entry.day),
                _cell(public.spend_share_pct),
                _cell(private.spend_share_pct),
                _cell(public.delivery_share_pct),
                _cell(private.delivery_share_pct),
                _cell(public.rolling_cap_utilization_pct),
                _cell(private.rolling_cap_utilization_pct),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("No public repo or private repo activity recorded.")
    lines += ["", f"— {SIGNATURE}", ""]
    return "\n".join(lines)


def _decimal_sum(values: Iterable[Decimal]) -> Decimal:
    total = _ZERO
    for value in values:
        total = _CONTEXT.add(total, value)
    return total


def _cell(value: Decimal | None) -> str:
    return "n/a" if value is None else str(value)


def _percent(part: Decimal, whole: Decimal) -> Decimal:
    ratio = _CONTEXT.divide(_CONTEXT.multiply(part, _HUNDRED), whole)
    return ratio.quantize(PERCENT_PLACES, context=_CONTEXT)


def _percent_or_none(part: Decimal, whole: Decimal) -> Decimal | None:
    return None if whole == 0 else _percent(part, whole)


def _parse_caps(daily_caps: Any) -> dict[str, Decimal]:
    if not isinstance(daily_caps, Mapping):
        raise TypeError(f"daily_caps must be a mapping, got {type(daily_caps).__name__}")
    unknown = sorted(str(key) for key in daily_caps if key not in TIERS)
    if unknown:
        raise ValueError(f"daily_caps has unknown tiers: {', '.join(unknown)}")
    caps: dict[str, Decimal] = {}
    for tier in TIERS:
        if tier not in daily_caps:
            raise ValueError(f"daily_caps is missing the {TIER_LABELS[tier]} cap")
        cap = _number(daily_caps[tier], f"daily_caps[{tier!r}]")
        if cap <= 0:
            raise ValueError(f"daily_caps[{tier!r}] must be positive, got {cap}")
        caps[tier] = cap
    return caps


def _parse_records(records: Any) -> dict[int, dict[str, tuple[Decimal, int]]]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        )
    try:
        items = list(records)
    except TypeError:
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        ) from None

    totals: dict[int, dict[str, tuple[Decimal, int]]] = {}
    for index, record in enumerate(items):
        if record is None or isinstance(record, (str, bytes, bytearray, int, float, Decimal)):
            raise TypeError(
                f"record {index} must be a mapping or object, got {type(record).__name__}"
            )
        day = _count(_field(record, "day", index), f"record {index}: day")
        tier = _field(record, "tier", index)
        if not isinstance(tier, str) or tier not in TIERS:
            raise ValueError(
                f"record {index}: tier must be one of {', '.join(TIERS)}, got {tier!r}"
            )
        spend = _number(_field(record, "spend", index), f"record {index}: spend")
        if spend < 0:
            raise ValueError(f"record {index}: spend must be non-negative, got {spend}")
        deliveries = _count(_field(record, "deliveries", index), f"record {index}: deliveries")

        day_totals = totals.setdefault(day, {t: (_ZERO, 0) for t in TIERS})
        prev_spend, prev_deliveries = day_totals[tier]
        day_totals[tier] = (_CONTEXT.add(prev_spend, spend), prev_deliveries + deliveries)
    return totals


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field {name!r}")
    return value


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value}")
    return value


def _number(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{label} must be finite, got {value!r}")
    # Normalize signed zero so -0.0 behaves like 0.
    return _ZERO if number == 0 else number
