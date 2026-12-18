"""Plain-text terminal rendering of a replay suite result (stdlib only).

``suite_result`` is a mapping or an object with matching attributes:

``passed``
    ``bool`` gate verdict, rendered as a ``[PASS]`` or ``[FAIL]`` badge.
``name``
    Optional suite name shown in the header.
``baseline`` and ``candidate``
    Each a mapping or object with ``p50_ms`` and ``p95_ms`` (finite,
    non-negative numbers, or ``None`` when unknown) and ``cost_usd`` (an
    ``int``, ``float``, ``str`` or ``Decimal``; floats are converted through
    their shortest ``repr`` so ``0.1`` becomes ``Decimal("0.1")``).
``cases``
    Optional iterable of mappings or objects with ``name``, ``baseline_ms`` and
    ``candidate_ms``. Cases whose candidate latency exceeds the baseline are
    regressions; the largest are listed, ordered by descending delta, then
    name.

The output is ASCII apart from user-supplied names, in which non-printable
characters (including terminal escape sequences) are replaced with ``?``.
Identical inputs always render byte-identical output.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

__all__ = ["TOP_REGRESSIONS", "format_replay_terminal"]

TOP_REGRESSIONS = 5

# Subtraction never rounds in this context, whatever the magnitude of the
# operands or the caller's global context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)

_MISSING = object()


def format_replay_terminal(suite_result: Any, *, top_n: int = TOP_REGRESSIONS) -> str:
    """Render ``suite_result`` as a terminal table ending with a newline.

    Shows the gate badge, p50/p95 latency deltas, the exact cost delta and at
    most ``top_n`` latency regressions. Raises :class:`TypeError` or
    :class:`ValueError` for invalid arguments or malformed fields.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise ValueError(f"top_n must be an int >= 0, got {top_n!r}")
    passed = _required(suite_result, "passed", "suite_result")
    if not isinstance(passed, bool):
        raise TypeError(f"suite_result passed must be a bool, got {passed!r}")
    name = _get(suite_result, "name", None)
    if name is not None and not isinstance(name, str):
        raise TypeError(f"suite_result name must be a str, got {name!r}")
    baseline = _required(suite_result, "baseline", "suite_result")
    candidate = _required(suite_result, "candidate", "suite_result")

    lines = [f"Replay suite: {_clean(name)}" if name else "Replay suite", f"Gate: {_badge(passed)}", ""]

    rows = []
    for metric, label in (("p50_ms", "p50 latency"), ("p95_ms", "p95 latency")):
        before = _latency(_required(baseline, metric, "baseline"), f"baseline {metric}")
        after = _latency(_required(candidate, metric, "candidate"), f"candidate {metric}")
        rows.append([label, _fmt_ms(before), _fmt_ms(after), _fmt_latency_delta(before, after)])
    cost_before = _cost(_required(baseline, "cost_usd", "baseline"), "baseline cost_usd")
    cost_after = _cost(_required(candidate, "cost_usd", "candidate"), "candidate cost_usd")
    cost_delta = _EXACT.subtract(cost_after, cost_before)
    rows.append(["cost (USD)", _fmt_decimal(cost_before), _fmt_decimal(cost_after), _signed_decimal(cost_delta)])
    lines += _table(["Metric", "Baseline", "Candidate", "Delta"], rows)

    regressions = _regressions(_get(suite_result, "cases", None) or ())
    lines.append("")
    if not regressions:
        lines.append("Top regressions: none")
    else:
        shown = regressions[:top_n]
        lines.append(f"Top regressions ({len(shown)} of {len(regressions)}):")
        if shown:
            case_rows = [
                [_clean(case), _fmt_ms(before), _fmt_ms(after), _fmt_latency_delta(before, after)]
                for case, before, after in shown
            ]
            lines += _table(["Case", "Baseline", "Candidate", "Delta"], case_rows)
    return "\n".join(lines) + "\n"


def _regressions(cases: Any) -> list[tuple[str, float, float]]:
    if isinstance(cases, (str, bytes, Mapping)):
        raise TypeError(f"suite_result cases must be an iterable of cases, got {type(cases).__name__}")
    found = []
    for index, case in enumerate(cases):
        label = f"case {index}"
        name = _required(case, "name", label)
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} name must be a non-empty str, got {name!r}")
        before = _latency(_required(case, "baseline_ms", label), f"{label} baseline_ms")
        after = _latency(_required(case, "candidate_ms", label), f"{label} candidate_ms")
        if before is not None and after is not None and after > before:
            found.append((name, before, after))
    found.sort(key=lambda item: (-(item[2] - item[1]), item[0]))
    return found


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Left-align the first column, right-align the rest, two-space gutters."""
    widths = [max(len(row[col]) for row in [header, *rows]) for col in range(len(header))]

    def render(cells: list[str]) -> str:
        parts = [cells[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(cells[1:], widths[1:])]
        return "  ".join(parts).rstrip()

    return [render(header), "  ".join("-" * width for width in widths)] + [render(row) for row in rows]


def _badge(passed: bool) -> str:
    return "[PASS]" if passed else "[FAIL]"


def _clean(text: str) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} ms"


def _fmt_latency_delta(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "n/a"
    delta = after - before
    text = f"{delta:+.2f} ms"
    if before > 0:
        text += f" ({delta / before * 100:+.2f}%)"
    return text


def _fmt_decimal(value: Decimal) -> str:
    return format(value, "f")


def _signed_decimal(value: Decimal) -> str:
    if value.is_zero():
        return _fmt_decimal(abs(value))
    return ("+" if value > 0 else "") + _fmt_decimal(value)


def _latency(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number or None, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and >= 0, got {value!r}")
    return number


def _cost(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"{label} must be a number, got {value!r}")
    try:
        amount = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"{label} is not a valid number: {value!r}") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return amount


def _get(source: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _required(source: Any, name: str, label: str) -> Any:
    value = _get(source, name)
    if value is _MISSING:
        raise ValueError(f"{label} is missing required field {name!r}")
    return value
