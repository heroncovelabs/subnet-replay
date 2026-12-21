"""Sanitized weekly network delivery digest as Markdown (stdlib only).

:func:`build_weekly_network_digest` summarises one week of deliveries and
network uptime checks into a Markdown document signed by
:data:`SIGNATURE`.

The week is seven days starting at ``week_start`` (a :class:`datetime.date`
or an ISO ``YYYY-MM-DD`` str).

Each delivery is a mapping with:

``job_id``
    Non-empty str of letters, digits, ``_``, ``-`` or ``.``; unique.
``title``
    Non-empty str. Shown (sanitized) for public repo deliveries only; private
    repo deliveries are always listed as :data:`PRIVATE_TITLE`.
``repo``
    ``"public repo"`` or ``"private repo"``.
``status``
    ``"accepted"``, ``"rejected"`` or ``"pending"``. Only accepted deliveries
    are listed; all statuses count towards the acceptance rate.
``delivered_on``
    Date (or ISO str) inside the week.
``graded``
    Optional bool, default ``False``; marks a Graded delivery.

Any other keys are ignored and never rendered, so internal bookkeeping fields
cannot leak into the digest.

Each uptime entry is a mapping ``{"day", "checks", "successes"}`` where
``day`` is a date (or ISO str) inside the week and unique, ``checks`` is an
int ``> 0`` and ``successes`` an int in ``[0, checks]``.

Sanitizing a title strips control characters, collapses whitespace, replaces
e-mail addresses and every caller-supplied ``redact_terms`` entry
(case-insensitively) with :data:`REDACTED`, and escapes Markdown syntax.
Identical inputs always produce identical output.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any, Iterable

__all__ = [
    "MAX_LISTED",
    "PRIVATE_TITLE",
    "REDACTED",
    "REPOS",
    "SIGNATURE",
    "STATUSES",
    "build_weekly_network_digest",
    "sanitize_text",
]

SIGNATURE = "The Ormas team"
REDACTED = "[redacted]"
PRIVATE_TITLE = "Private repo delivery"
REPOS = ("public repo", "private repo")
STATUSES = ("accepted", "rejected", "pending")
MAX_LISTED = 20

_JOB_ID = re.compile(r"[A-Za-z0-9_.-]+")
_EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>|#~])")
_MISSING = object()

_Delivery = tuple[date, str, str, bool, str]


def build_weekly_network_digest(
    week_start: date | str,
    deliveries: Iterable[Mapping[str, Any]],
    uptime: Iterable[Mapping[str, Any]],
    *,
    redact_terms: Iterable[str] = (),
    max_listed: int = MAX_LISTED,
) -> str:
    """Render the weekly network digest as Markdown ending with a newline.

    Raises :class:`TypeError` or :class:`ValueError` for a malformed week
    start, deliveries, uptime entries, redact terms or ``max_listed``.
    """
    start = _parse_date(week_start, "week_start")
    end = start + timedelta(days=6)
    if isinstance(max_listed, bool) or not isinstance(max_listed, int) or max_listed < 0:
        raise ValueError(f"max_listed must be an int >= 0, got {max_listed!r}")
    terms = _parse_terms(redact_terms)
    _require_iterable(deliveries, "deliveries")
    _require_iterable(uptime, "uptime")

    total, accepted = _parse_deliveries(deliveries, start, end, terms)
    days = _parse_uptime(uptime, start, end)

    lines = [
        f"# Weekly network digest: {start.isoformat()} to {end.isoformat()}",
        "",
        *_summary_section(total, accepted, days),
        "",
        *_delivery_section(accepted, max_listed),
        "",
        *_uptime_section(days, start),
        "",
        "---",
        "",
        SIGNATURE,
    ]
    return "\n".join(lines) + "\n"


def sanitize_text(text: str, redact_terms: Iterable[str] = ()) -> str:
    """Return ``text`` cleaned, redacted and Markdown-escaped for one line."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return _sanitize(text, _parse_terms(redact_terms))


def _summary_section(total: int, accepted: list[_Delivery], days: dict[date, tuple[int, int]]) -> list[str]:
    rate = f" ({100 * len(accepted) / total:.1f}%)" if total else ""
    checks = sum(c for c, _ in days.values())
    successes = sum(s for _, s in days.values())
    uptime = f"{100 * successes / checks:.2f}%" if checks else "no data"
    return [
        "## Summary",
        "",
        f"- Accepted deliveries: {len(accepted)} of {total}{rate}",
        f"- Public repo: {sum(1 for d in accepted if d[2] == 'public repo')}",
        f"- Private repo: {sum(1 for d in accepted if d[2] == 'private repo')}",
        f"- Graded: {sum(1 for d in accepted if d[3])}",
        f"- Network uptime: {uptime}",
    ]


def _delivery_section(accepted: list[_Delivery], max_listed: int) -> list[str]:
    lines = ["## Accepted deliveries", ""]
    if not accepted:
        return lines + ["_No accepted deliveries this week._"]
    shown = accepted[:max_listed]
    if shown:
        lines.append("| Date | Job | Repo | Graded | Title |")
        lines.append("| --- | --- | --- | --- | --- |")
        for delivered_on, job_id, repo, graded, title in shown:
            lines.append(
                f"| {delivered_on.isoformat()} | {_escape(job_id)} | {repo} | {'yes' if graded else 'no'} | {title} |"
            )
    hidden = len(accepted) - len(shown)
    if hidden:
        if shown:
            lines.append("")
        lines.append(f"_{hidden} more accepted deliver{'ies' if hidden != 1 else 'y'} not shown._")
    return lines


def _uptime_section(days: dict[date, tuple[int, int]], start: date) -> list[str]:
    lines = ["## Uptime", "", "| Day | Uptime | Checks |", "| --- | --- | --- |"]
    for offset in range(7):
        day = start + timedelta(days=offset)
        if day in days:
            checks, successes = days[day]
            lines.append(f"| {day.isoformat()} | {100 * successes / checks:.2f}% | {successes}/{checks} |")
        else:
            lines.append(f"| {day.isoformat()} | no data | 0/0 |")
    return lines


def _parse_deliveries(
    deliveries: Iterable[Mapping[str, Any]], start: date, end: date, terms: tuple[str, ...]
) -> tuple[int, list[_Delivery]]:
    total = 0
    accepted: list[_Delivery] = []
    seen: set[str] = set()
    for index, item in enumerate(deliveries):
        label = f"deliveries[{index}]"
        if not isinstance(item, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(item).__name__}")
        job_id = _text(item.get("job_id", _MISSING), f"{label}.job_id")
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError(f"{label}.job_id has invalid characters: {job_id!r}")
        if job_id in seen:
            raise ValueError(f"{label}.job_id is duplicated: {job_id!r}")
        seen.add(job_id)
        title = _text(item.get("title", _MISSING), f"{label}.title")
        repo = _choice(item.get("repo", _MISSING), REPOS, f"{label}.repo")
        status = _choice(item.get("status", _MISSING), STATUSES, f"{label}.status")
        delivered_on = _parse_date(item.get("delivered_on", _MISSING), f"{label}.delivered_on")
        _require_in_week(delivered_on, start, end, f"{label}.delivered_on")
        graded = item.get("graded", False)
        if not isinstance(graded, bool):
            raise TypeError(f"{label}.graded must be a bool, got {graded!r}")
        total += 1
        if status == "accepted":
            shown_title = _sanitize(title, terms) if repo == "public repo" else PRIVATE_TITLE
            accepted.append((delivered_on, job_id, repo, graded, shown_title))
    accepted.sort(key=lambda d: (d[0], d[1]))
    return total, accepted


def _parse_uptime(uptime: Iterable[Mapping[str, Any]], start: date, end: date) -> dict[date, tuple[int, int]]:
    days: dict[date, tuple[int, int]] = {}
    for index, item in enumerate(uptime):
        label = f"uptime[{index}]"
        if not isinstance(item, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(item).__name__}")
        day = _parse_date(item.get("day", _MISSING), f"{label}.day")
        _require_in_week(day, start, end, f"{label}.day")
        if day in days:
            raise ValueError(f"{label}.day is duplicated: {day.isoformat()}")
        checks = _int(item.get("checks", _MISSING), f"{label}.checks")
        successes = _int(item.get("successes", _MISSING), f"{label}.successes")
        if checks <= 0:
            raise ValueError(f"{label}.checks must be > 0, got {checks}")
        if not 0 <= successes <= checks:
            raise ValueError(f"{label}.successes must be in [0, {checks}], got {successes}")
        days[day] = (checks, successes)
    return days


def _parse_terms(redact_terms: Iterable[str]) -> tuple[str, ...]:
    _require_iterable(redact_terms, "redact_terms")
    terms = []
    for index, term in enumerate(redact_terms):
        if not isinstance(term, str) or not term.strip():
            raise ValueError(f"redact_terms[{index}] must be a non-empty str, got {term!r}")
        terms.append(term.strip())
    return tuple(sorted(set(terms), key=lambda t: (-len(t), t)))


def _sanitize(text: str, terms: tuple[str, ...]) -> str:
    cleaned = " ".join(_CONTROL.sub(" ", text).split())
    pattern = re.compile("|".join([_EMAIL, *(re.escape(t) for t in terms)]), re.IGNORECASE)
    return REDACTED.join(_escape(part) for part in pattern.split(cleaned))


def _escape(text: str) -> str:
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def _require_iterable(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise TypeError(f"{label} must be an iterable, got {type(value).__name__}")


def _require_in_week(day: date, start: date, end: date, label: str) -> None:
    if not start <= day <= end:
        raise ValueError(f"{label} {day.isoformat()} is outside the week {start.isoformat()} to {end.isoformat()}")


def _parse_date(value: Any, label: str) -> date:
    if value is _MISSING:
        raise ValueError(f"missing required field {label}")
    if isinstance(value, str):
        if len(value) == 10:
            try:
                return date.fromisoformat(value)
            except ValueError:
                pass
        raise ValueError(f"{label} must be an ISO YYYY-MM-DD date, got {value!r}")
    if type(value) is date:
        return value
    raise TypeError(f"{label} must be a date or ISO YYYY-MM-DD str, got {value!r}")


def _choice(value: Any, allowed: tuple[str, ...], label: str) -> str:
    if value is _MISSING:
        raise ValueError(f"missing required field {label}")
    if value not in allowed:
        raise ValueError(f"{label} must be one of {', '.join(allowed)}; got {value!r}")
    return value


def _int(value: Any, label: str) -> int:
    if value is _MISSING:
        raise ValueError(f"missing required field {label}")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {value!r}")
    return value


def _text(value: Any, label: str) -> str:
    if value is _MISSING:
        raise ValueError(f"missing required field {label}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty str, got {value!r}")
    return value
