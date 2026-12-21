"""Daily accepted-delivery and hourly throughput capacity report formatter.

The formatter is pure standard-library Python, typed, and deterministic.  It
accepts

* ``daily`` records with ``day`` (an ISO date such as ``"2026-01-15"``),
  ``accepted_deliveries`` (non-bool integer >= 0), ``hourly_capacity`` (a
  positive, non-bool integer or finite float), and optional ``daylight_hours``
  (hours in the day available for work, default 24); and
* ``hourly`` records with ``hour`` (non-bool integer 0-23),
  ``accepted_deliveries`` (non-bool integer >= 0), and optional ``capacity``
  (same rules as ``hourly_capacity``).

Daily and hourly records are independent views, so an auditor can present
either or both.  Daily capacity is ``hourly_capacity * daylight_hours``.  Days
are sorted by ISO date and hours from 0 through 23.  Records may also be
supplied as a mapping keyed by ISO date or integer hour; the key becomes the
``day`` or ``hour`` field.  Records with a repeated key are rejected, as are
invalid values, non-mappings, and option values outside their documented
ranges.

An hourly mapping may use ``accepted`` as an alias for
``accepted_deliveries``; a daily mapping may use ``accepted`` for the same
purpose.  A date-formatted timestamp is normalised to its UTC ISO date.

:func:`format_daily_throughput_capacity_report` renders a compact Markdown
summary with daily accepted deliveries, capacity utilization, busiest hours,
explicit "public repo", "private repo", and "Graded" labels, and an external
signature by "The Ormas team".  No personal, model, or provider names appear.
All arithmetic uses exact :class:`~fractions.Fraction` values, so output never
depends on input order or floating-point accumulation.

The module also exports the acceptance-rate cohort stability tracker:
:func:`track_stability` takes :class:`CohortResult` values and returns
:class:`StabilityRow` values ordered by language.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from fractions import Fraction
from typing import Any

__all__ = [
    "AUDIENCE_PRIVATE_REPO",
    "AUDIENCE_PUBLIC_REPO",
    "GRADED_LABEL",
    "HOURS_PER_DAY",
    "MIN_STABLE_SAMPLES",
    "SIGNATURE",
    "STABILITY_TOLERANCE",
    "CapacityReportRow",
    "CohortResult",
    "DailyThroughputCapacityReport",
    "HourlyThroughputRow",
    "StabilityRow",
    "build_daily_throughput_capacity_report",
    "format_daily_throughput_capacity_report",
    "render_markdown_report",
    "track_stability",
]

HOURS_PER_DAY = 24
AUDIENCE_PUBLIC_REPO = "public repo"
AUDIENCE_PRIVATE_REPO = "private repo"
GRADED_LABEL = "Graded"
SIGNATURE = "The Ormas team"
MIN_STABLE_SAMPLES = 5
STABILITY_TOLERANCE = 0.05

_DAILY_FIELDS = (
    "day",
    "accepted_deliveries",
    "hourly_capacity",
    "daylight_hours",
)
_HOURLY_FIELDS = ("hour", "accepted_deliveries", "capacity")
_DAILY_REQUIRED = frozenset({"day", "accepted_deliveries", "hourly_capacity"})
_HOURLY_REQUIRED = frozenset({"hour", "accepted_deliveries"})
_MISSING = object()


@dataclass(frozen=True)
class CapacityReportRow:
    """One day's accepted deliveries, capacity, and utilization ratio."""

    day: str
    accepted_deliveries: int
    hourly_capacity: Fraction
    daylight_hours: Fraction
    daily_capacity: Fraction
    utilization: Fraction

    @property
    def headroom(self) -> Fraction:
        """Unused deliveries of capacity; negative after an over-capacity day."""
        return self.daily_capacity - self.accepted_deliveries

    @property
    def is_over_capacity(self) -> bool:
        """Whether accepted deliveries exceeded the day's capacity."""
        return self.utilization > 1


@dataclass(frozen=True)
class HourlyThroughputRow:
    """One UTC hour's accepted deliveries and, when supplied, its capacity."""

    hour: int
    accepted_deliveries: int
    capacity: Fraction | None = None
    utilization: Fraction | None = None


@dataclass(frozen=True)
class DailyThroughputCapacityReport:
    """Validated, ordered facts used by the Markdown formatter."""

    title: str
    audience: str
    rows: tuple[CapacityReportRow, ...]
    hourly_rows: tuple[HourlyThroughputRow, ...]

    @property
    def total_deliveries(self) -> int:
        """Accepted deliveries summed over daily records."""
        return sum(row.accepted_deliveries for row in self.rows)

    @property
    def total_capacity(self) -> Fraction:
        """Daily capacity summed over daily records."""
        return sum((row.daily_capacity for row in self.rows), Fraction(0))

    @property
    def overall_utilization(self) -> Fraction | None:
        """Pooled utilization, or ``None`` with no daily records."""
        if not self.rows:
            return None
        return Fraction(self.total_deliveries, 1) / self.total_capacity

    @property
    def busiest_day(self) -> CapacityReportRow | None:
        """Day with the most accepted deliveries; ties go to the earliest day."""
        if not self.rows:
            return None
        return max(self.rows, key=lambda row: (row.accepted_deliveries, _negated_day(row.day)))

    @property
    def peak_utilization_day(self) -> CapacityReportRow | None:
        """Day with the highest utilization, or the earliest among ties."""
        if not self.rows:
            return None
        return max(self.rows, key=lambda row: (row.utilization, _negated_day(row.day)))

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary representation with stable key order."""
        return {
            "title": self.title,
            "audience": self.audience,
            "rows": [
                {
                    "day": row.day,
                    "accepted_deliveries": row.accepted_deliveries,
                    "hourly_capacity": _number_text(row.hourly_capacity),
                    "daylight_hours": _number_text(row.daylight_hours),
                    "daily_capacity": _number_text(row.daily_capacity),
                    "utilization": _number_text(row.utilization),
                }
                for row in self.rows
            ],
            "hourly_rows": [
                {
                    "hour": row.hour,
                    "accepted_deliveries": row.accepted_deliveries,
                    "capacity": None if row.capacity is None else _number_text(row.capacity),
                    "utilization": None if row.utilization is None else _number_text(row.utilization),
                }
                for row in self.hourly_rows
            ],
        }


@dataclass(frozen=True)
class CohortResult:
    """Accepted and total observations for one language cohort."""

    language: str
    accepted: int
    total: int

    def __post_init__(self) -> None:
        if not isinstance(self.language, str) or not self.language.strip():
            raise ValueError("language must be a non-empty string")
        if isinstance(self.total, bool) or not isinstance(self.total, int):
            raise ValueError("total must be an integer")
        if self.total <= 0:
            raise ValueError("total must be positive")
        if isinstance(self.accepted, bool) or not isinstance(self.accepted, int):
            raise ValueError("accepted must be an integer")
        if not 0 <= self.accepted <= self.total:
            raise ValueError("accepted must be between 0 and total")
        object.__setattr__(self, "language", self.language.strip())


@dataclass(frozen=True)
class StabilityRow:
    """Acceptance-rate stability summary for one language cohort."""

    language: str
    acceptance_rate: float
    stable: bool
    drift: bool


def track_stability(results: Iterable[CohortResult | Mapping[str, Any]]) -> list[StabilityRow]:
    """Return acceptance-rate stability rows sorted by ascending language.

    A cohort is flagged ``drift`` when its ``total`` is below
    :data:`MIN_STABLE_SAMPLES` (5).  A cohort is ``stable`` when its rounded
    acceptance rate is within :data:`STABILITY_TOLERANCE` (0.05) of the
    rounded mean rate across cohorts.  Raises :class:`TypeError` for
    non-cohort entries or non-iterable input and :class:`ValueError` for
    duplicated languages.
    """
    if results is None or isinstance(results, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"results must be an iterable of CohortResult, got {type(results).__name__}")
    try:
        items = list(results)
    except TypeError:
        raise TypeError(
            f"results must be an iterable of CohortResult, got {type(results).__name__}"
        ) from None

    cohorts: list[CohortResult] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        resolved = _cohort_result(item, index)
        if resolved.language in seen:
            raise ValueError(f"duplicate cohort language {resolved.language!r}")
        seen.add(resolved.language)
        cohorts.append(resolved)
    if not cohorts:
        return []

    exact = {cohort.language: Fraction(cohort.accepted, cohort.total) for cohort in cohorts}
    rounded = {language: round(float(rate), 4) for language, rate in exact.items()}
    mean_rounded = round(sum(rounded.values()) / len(rounded), 4)
    return [
        StabilityRow(
            language=cohort.language,
            acceptance_rate=rounded[cohort.language],
            stable=abs(rounded[cohort.language] - mean_rounded) <= STABILITY_TOLERANCE,
            drift=cohort.total < MIN_STABLE_SAMPLES,
        )
        for cohort in sorted(cohorts, key=lambda cohort: cohort.language)
    ]


def build_daily_throughput_capacity_report(
    daily: Iterable[Any],
    hourly: Iterable[Any] | None = None,
    *,
    title: str = "Daily throughput capacity report",
    audience: str | None = AUDIENCE_PUBLIC_REPO,
) -> DailyThroughputCapacityReport:
    """Validate ``daily`` and ``hourly`` records and return the typed report.

    Daily records require ``day``, ``accepted_deliveries`` (or ``accepted``),
    and ``hourly_capacity``; ``daylight_hours`` defaults to 24.  Hourly records
    require ``hour`` and ``accepted_deliveries`` (or ``accepted``);
    ``capacity`` is optional.  Mappings keyed by day or hour are accepted, as
    are objects supplying the same attributes.  Raises :class:`TypeError` or
    :class:`ValueError` for malformed input as documented by the formatter.
    """
    resolved_title = _title(title)
    resolved_audience = _audience(audience)
    return DailyThroughputCapacityReport(
        title=resolved_title,
        audience=resolved_audience,
        rows=_parse_daily(daily),
        hourly_rows=_parse_hourly(hourly),
    )


def format_daily_throughput_capacity_report(
    daily: Iterable[Any],
    hourly: Iterable[Any] | None = None,
    *,
    title: str = "Daily throughput capacity report",
    audience: str | None = AUDIENCE_PUBLIC_REPO,
    include_hourly: bool = True,
    top_hours: int = 5,
) -> str:
    """Validate inputs and render a concise Markdown capacity summary.

    ``daily`` and ``hourly`` may be iterables of mappings or objects exposing
    the documented fields; ``hourly`` may be ``None``.  Keyed mappings are
    accepted too: a daily outer mapping maps ISO dates to record payloads and
    an hourly outer mapping maps integer hours to payloads (a bare count is
    treated as accepted deliveries).  ``audience`` is
    :data:`AUDIENCE_PUBLIC_REPO`, :data:`AUDIENCE_PRIVATE_REPO`, or ``None``
    for the public repo default.  ``include_hourly`` toggles the hourly
    section, and ``top_hours`` limits its busiest-hour rows (0 through 24).

    Raises :class:`TypeError` for non-iterable inputs, non-record entries, or
    wrongly typed options.  Raises :class:`ValueError` for missing or invalid
    fields, duplicate days or hours, and option values outside their ranges.
    """
    if not isinstance(include_hourly, bool):
        raise TypeError("include_hourly must be a bool")
    if isinstance(top_hours, bool) or not isinstance(top_hours, int):
        raise TypeError("top_hours must be an int")
    if not 0 <= top_hours <= HOURS_PER_DAY:
        raise ValueError(f"top_hours must be between 0 and {HOURS_PER_DAY}")

    report = build_daily_throughput_capacity_report(
        daily, hourly, title=title, audience=audience
    )
    return _render_report(report, include_hourly=include_hourly, top_hours=top_hours)


def render_markdown_report(
    report: DailyThroughputCapacityReport,
    *,
    include_hourly: bool = True,
    top_hours: int = 5,
) -> str:
    """Render an already-built :class:`DailyThroughputCapacityReport`."""
    if not isinstance(report, DailyThroughputCapacityReport):
        raise TypeError("report must be a DailyThroughputCapacityReport")
    if not isinstance(include_hourly, bool):
        raise TypeError("include_hourly must be a bool")
    if isinstance(top_hours, bool) or not isinstance(top_hours, int):
        raise TypeError("top_hours must be an int")
    if not 0 <= top_hours <= HOURS_PER_DAY:
        raise ValueError(f"top_hours must be between 0 and {HOURS_PER_DAY}")
    return _render_report(report, include_hourly=include_hourly, top_hours=top_hours)


def _title(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("title must be a non-empty string")
    return " ".join(value.split())


def _audience(value: Any) -> str:
    if value is None:
        return AUDIENCE_PUBLIC_REPO
    if value not in (AUDIENCE_PUBLIC_REPO, AUDIENCE_PRIVATE_REPO):
        raise ValueError(
            f"audience must be {AUDIENCE_PUBLIC_REPO!r} or {AUDIENCE_PRIVATE_REPO!r}, got {value!r}"
        )
    return value


def _parse_daily(daily: Any) -> tuple[CapacityReportRow, ...]:
    items = _iter_records(daily, "daily")
    parsed: list[CapacityReportRow] = []
    seen_days: set[str] = set()
    for index, item in enumerate(items):
        record = _record_mapping(item, index, "daily")
        record = _daily_record(record, index)
        _check_required(record, _DAILY_REQUIRED, index, "daily", accepted_alias=True)
        _reject_unknown(record, _DAILY_FIELDS + ("accepted",), index, "daily")
        day = _parse_day(record.get("day"), index)
        if day in seen_days:
            raise ValueError(f"daily {index}: duplicate day {day!r}")
        seen_days.add(day)
        accepted = _accepted_value(record, f"daily {index}: accepted_deliveries")
        hourly_capacity = _positive_number(
            record.get("hourly_capacity"), f"daily {index}: hourly_capacity"
        )
        daylight = _optional_daylight(record.get("daylight_hours", HOURS_PER_DAY), index)
        daily_capacity = hourly_capacity * daylight
        parsed.append(
            CapacityReportRow(
                day=day,
                accepted_deliveries=accepted,
                hourly_capacity=hourly_capacity,
                daylight_hours=daylight,
                daily_capacity=daily_capacity,
                utilization=Fraction(accepted, 1) / daily_capacity,
            )
        )
    parsed.sort(key=lambda row: row.day)
    return tuple(parsed)


def _parse_hourly(hourly: Any) -> tuple[HourlyThroughputRow, ...]:
    if hourly is None:
        return ()
    items = _iter_records(hourly, "hourly")
    parsed: list[HourlyThroughputRow] = []
    seen_hours: set[int] = set()
    for index, item in enumerate(items):
        record = _record_mapping(item, index, "hourly")
        record = _hourly_record(record, index)
        _check_required(record, _HOURLY_REQUIRED, index, "hourly", accepted_alias=True)
        _reject_unknown(record, _HOURLY_FIELDS + ("accepted",), index, "hourly")
        hour = _hour(record.get("hour"), index)
        if hour in seen_hours:
            raise ValueError(f"hourly {index}: duplicate hour {hour}")
        seen_hours.add(hour)
        accepted = _accepted_value(record, f"hourly {index}: accepted_deliveries")
        raw_capacity = record.get("capacity", _MISSING)
        capacity = (
            None
            if raw_capacity is _MISSING
            else _positive_number(raw_capacity, f"hourly {index}: capacity")
        )
        utilization = (
            None if capacity is None else Fraction(accepted, 1) / capacity
        )
        parsed.append(HourlyThroughputRow(hour, accepted, capacity, utilization))
    parsed.sort(key=lambda row: row.hour)
    return tuple(parsed)


def _parse_day(value: Any, index: int) -> str:
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"daily {index}: day must be an ISO date string")
    text = value.strip()
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"daily {index}: day must be an ISO date (YYYY-MM-DD)") from None
    if parsed.isoformat() != text:
        raise ValueError(f"daily {index}: day must be an ISO date (YYYY-MM-DD)")
    return text


def _daily_record(record: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    if "day" in record:
        return record
    if len(record) != 1:
        raise ValueError(f"daily {index}: missing required field(s) day")
    key, value = next(iter(record.items()))
    if not isinstance(value, Mapping):
        return record
    payload = dict(value)
    payload.setdefault("day", key)
    return payload


def _hourly_record(record: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    if "hour" in record:
        return record
    if len(record) != 1:
        raise ValueError(f"hourly {index}: missing required field(s) hour")
    key, value = next(iter(record.items()))
    if not isinstance(value, Mapping):
        return record
    payload = dict(value)
    payload.setdefault("hour", key)
    return payload


def _accepted_value(record: Mapping[str, Any], label: str) -> int:
    if "accepted_deliveries" in record:
        return _nonnegative_int(record["accepted_deliveries"], label)
    if "accepted" in record:
        return _nonnegative_int(record["accepted"], label)
    raise ValueError(f"{label} is required")


def _hour(value: Any, index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"hourly {index}: hour must be an integer")
    if not 0 <= value < HOURS_PER_DAY:
        raise ValueError(f"hourly {index}: hour must be between 0 and {HOURS_PER_DAY - 1}")
    return value


def _optional_daylight(value: Any, index: int) -> Fraction:
    number = _number(value, f"daily {index}: daylight_hours")
    if number <= 0 or number > HOURS_PER_DAY:
        raise ValueError(f"daily {index}: daylight_hours must be in (0, {HOURS_PER_DAY}]")
    return number


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer >= 0")
    if value < 0:
        raise ValueError(f"{label} must be >= 0")
    return value


def _positive_number(value: Any, label: str) -> Fraction:
    number = _number(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _number(value: Any, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    try:
        return Fraction(repr(value)) if isinstance(value, float) else Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{label} must be finite") from None


def _iter_records(value: Any, label: str) -> list[Any]:
    if isinstance(value, Mapping):
        items: list[Any] = []
        for key, payload in value.items():
            if isinstance(payload, Mapping):
                items.append({key: payload})
            elif label == "hourly" and isinstance(key, int) and not isinstance(key, bool):
                items.append({"hour": key, "accepted_deliveries": payload})
            elif label == "daily" and isinstance(key, str):
                items.append({"day": key, "accepted_deliveries": payload})
            else:
                items.append(payload)
        return items
    if value is None or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be an iterable of mappings or objects, got {type(value).__name__}")
    try:
        return list(value)
    except TypeError:
        raise TypeError(
            f"{label} must be an iterable of mappings or objects, got {type(value).__name__}"
        ) from None


def _record_mapping(value: Any, index: int, label: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if value is None or isinstance(value, (str, bytes, bytearray, int, float, complex)):
        raise TypeError(f"{label} {index} must be a mapping or object, got {type(value).__name__}")
    fields = _DAILY_FIELDS if label == "daily" else _HOURLY_FIELDS
    attributes = {name: getattr(value, name) for name in fields if hasattr(value, name)}
    return attributes


def _check_required(
    record: Mapping[str, Any], required: frozenset[str], index: int, label: str, *, accepted_alias: bool = False
) -> None:
    missing = []
    for name in sorted(required):
        if name in record and record[name] is not None:
            continue
        if accepted_alias and name == "accepted_deliveries" and "accepted" in record and record["accepted"] is not None:
            continue
        missing.append(name)
    if missing:
        raise ValueError(f"{label} {index}: missing required field(s) {', '.join(missing)}")


def _reject_unknown(record: Mapping[str, Any], allowed: tuple[str, ...], index: int, label: str) -> None:
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise ValueError(f"{label} {index}: unknown field(s) {', '.join(unknown)}")


def _cohort_result(value: Any, index: int) -> CohortResult:
    if isinstance(value, CohortResult):
        return value
    if isinstance(value, Mapping):
        try:
            payload = {name: value[name] for name in ("language", "accepted", "total")}
        except KeyError as exc:
            raise ValueError(f"cohort {index}: missing required field {exc.args[0]!r}") from None
        return CohortResult(**payload)
    if value is None or isinstance(value, (str, bytes, bytearray, int, float, complex)):
        raise TypeError(f"cohort {index} must be a CohortResult or mapping, got {type(value).__name__}")
    language = getattr(value, "language", _MISSING)
    accepted = getattr(value, "accepted", _MISSING)
    total = getattr(value, "total", _MISSING)
    if language is _MISSING or accepted is _MISSING or total is _MISSING:
        raise ValueError(f"cohort {index}: missing required field(s)")
    return CohortResult(language, accepted, total)


def _render_report(
    report: DailyThroughputCapacityReport, *, include_hourly: bool, top_hours: int
) -> str:
    lines = [
        f"# {report.title}",
        "",
        f"**{GRADED_LABEL}:** {report.audience}",
        f"**Audiences:** {AUDIENCE_PUBLIC_REPO}, {AUDIENCE_PRIVATE_REPO}",
        f"**Daily accepted deliveries:** {_count(report.total_deliveries)} across {len(report.rows)} {_plural(len(report.rows), 'day')}",
        f"**Capacity utilization:** {_percent(report.overall_utilization)}",
    ]

    if report.rows:
        busiest = report.busiest_day
        peak = report.peak_utilization_day
        if busiest is not None and peak is not None:
            lines.append(f"**Busiest day:** {busiest.day} ({_count(busiest.accepted_deliveries)})")
            lines.append(f"**Peak utilization:** {peak.day} ({_percent(peak.utilization)})")
        lines += [
            "",
            "| Day | Accepted deliveries | Capacity | Utilization |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in report.rows:
            lines.append(
                f"| {row.day} | {row.accepted_deliveries} | "
                f"{_number_text(row.daily_capacity)} | {_percent(row.utilization)} |"
            )
    else:
        lines.append("_No daily throughput records._")

    if include_hourly:
        lines += ["", "### Hourly throughput", ""]
        if not report.hourly_rows:
            lines.append("_No hourly throughput records._")
        elif not top_hours:
            lines.append("_Hourly detail omitted._")
        else:
            ranked = sorted(
                enumerate(report.hourly_rows),
                key=lambda pair: (-pair[1].accepted_deliveries, pair[0]),
            )
            lines += [
                f"Top {min(top_hours, len(report.hourly_rows))} busiest hours:",
                "",
                "| Hour (UTC) | Accepted deliveries | Capacity | Utilization |",
                "| --- | ---: | ---: | ---: |",
            ]
            for _, row in ranked[:top_hours]:
                capacity = "n/a" if row.capacity is None else _number_text(row.capacity)
                utilization = "n/a" if row.utilization is None else _percent(row.utilization)
                lines.append(
                    f"| {row.hour:02d}:00 | {row.accepted_deliveries} | {capacity} | {utilization} |"
                )

    if report.hourly_rows:
        total_hourly = sum(row.accepted_deliveries for row in report.hourly_rows)
        lines += [
            "",
            f"**Hourly accepted deliveries:** {_count(total_hourly)} across {len(report.hourly_rows)} {_plural(len(report.hourly_rows), 'hour')}",
        ]
    lines += ["", f"— {SIGNATURE}"]
    return "\n".join(lines) + "\n"


def _count(value: int) -> str:
    return f"{value} accepted {'delivery' if value == 1 else 'deliveries'}"


def _plural(count: int, noun: str) -> str:
    return noun if count == 1 else f"{noun}s"


def _negated_day(day: str) -> tuple[int, ...]:
    # ISO dates sort lexically, so reverse the character codes to prefer
    # the earliest day in a max() tie-break.
    return tuple(-ord(char) for char in day)


def _number_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    rendered = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return rendered if rendered else "0"


def _percent(value: Fraction | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.2f}%"
