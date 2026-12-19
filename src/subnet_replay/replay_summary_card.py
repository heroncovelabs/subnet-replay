"""Single-screen "What happened during this request?" summary card (stdlib only).

The steps of one replayed request are given as mappings or objects (for
example :class:`~subnet_replay.trace.TraceRecord`), in execution order. Each
step supplies:

* an operation name: ``operation``, falling back to ``method`` (non-empty str);
* a subnet id: ``subnet_uid``, falling back to ``netuid`` (non-bool int);
* ``latency_ms``: a finite, non-negative number;
* optionally ``cost_usd`` (``int``, ``float``, ``str`` or ``Decimal``; floats
  are converted through their shortest ``repr``), ``status_code`` (non-bool
  int or ``None``) and ``error`` (any value; a ``str`` is shown as the reason).

A step failed when its ``error`` is truthy or its ``status_code`` is ``>= 400``.
:func:`build_summary_card` condenses the steps into a :class:`SummaryCard`;
:func:`render_card_terminal` and :func:`render_card_markdown` render it. The
step table lists at most ``max_steps`` rows so the card fits on one screen.
Rendered text is ASCII apart from user-supplied names, in which non-printable
characters (including terminal escape sequences) are replaced with ``?``.
Identical inputs always render byte-identical output.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable

__all__ = [
    "MAX_STEPS",
    "StepSummary",
    "SummaryCard",
    "build_summary_card",
    "render_card_markdown",
    "render_card_terminal",
]

MAX_STEPS = 10
_MAX_TEXT = 40

# Addition never rounds in this context, whatever the magnitude of the operands.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)

_MISSING = object()


@dataclass(frozen=True)
class StepSummary:
    index: int
    operation: str
    subnet_uid: int
    status_code: int | None
    latency_ms: float
    cost_usd: Decimal
    error: str | None

    @property
    def failed(self) -> bool:
        return self.error is not None


@dataclass(frozen=True)
class SummaryCard:
    request_id: str
    steps: tuple[StepSummary, ...]
    total_latency_ms: float
    total_cost_usd: Decimal

    @property
    def failures(self) -> tuple[StepSummary, ...]:
        return tuple(step for step in self.steps if step.failed)

    @property
    def subnets(self) -> tuple[int, ...]:
        return tuple(sorted({step.subnet_uid for step in self.steps}))

    @property
    def outcome(self) -> str:
        if not self.steps:
            return "EMPTY"
        return "FAILED" if self.failures else "OK"

    @property
    def slowest(self) -> StepSummary | None:
        """The slowest step; ties go to the earliest."""
        return max(self.steps, key=lambda step: (step.latency_ms, -step.index), default=None)


def build_summary_card(steps: Iterable[Any], *, request_id: str) -> SummaryCard:
    """Condense the ordered ``steps`` of one request into a :class:`SummaryCard`.

    Raises :class:`TypeError` or :class:`ValueError` for invalid arguments or
    malformed steps.
    """
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError(f"request_id must be a non-empty str, got {request_id!r}")
    if steps is None or isinstance(steps, (str, bytes, Mapping)):
        raise TypeError(f"steps must be an iterable of mappings or objects, got {type(steps).__name__}")
    parsed = tuple(_parse_step(step, index) for index, step in enumerate(steps, start=1))
    total_cost = Decimal(0)
    for step in parsed:
        total_cost = _EXACT.add(total_cost, step.cost_usd)
    return SummaryCard(
        request_id=request_id,
        steps=parsed,
        total_latency_ms=math.fsum(step.latency_ms for step in parsed),
        total_cost_usd=total_cost,
    )


def render_card_terminal(card: SummaryCard, *, max_steps: int = MAX_STEPS) -> str:
    """Render ``card`` as plain terminal text ending with a newline."""
    _check_max_steps(max_steps)
    lines = [f"Request {_clean(card.request_id)}: [{card.outcome}] {_verdict(card)}"]
    lines += [f"{label}: {value}" for label, value in _facts(card)]
    if card.steps:
        lines.append("")
        lines += _text_table(_STEP_HEADER, _step_rows(card, max_steps))
        lines += _more_note(card, max_steps)
    return "\n".join(lines) + "\n"


def render_card_markdown(card: SummaryCard, *, max_steps: int = MAX_STEPS) -> str:
    """Render ``card`` as a Markdown section ending with a newline."""
    _check_max_steps(max_steps)
    lines = [f"### Request `{_md_code(card.request_id)}`: {card.outcome}", "", _verdict(card), ""]
    lines += [f"- **{label}:** {_md_cell(value)}" for label, value in _facts(card)]
    if card.steps:
        rows = _step_rows(card, max_steps)
        lines.append("")
        lines.append("| " + " | ".join(_STEP_HEADER) + " |")
        lines.append("|" + "|".join(["---:", "---:", "---", "---:", "---:", "---:", "---"]) + "|")
        lines += ["| " + " | ".join(_md_cell(cell) for cell in row) + " |" for row in rows]
        more = _more_note(card, max_steps)
        if more:
            lines += [""] + [f"_{line}_" for line in more]
    return "\n".join(lines) + "\n"


_STEP_HEADER = ["#", "Subnet", "Operation", "Status", "Latency", "Cost (USD)", "Error"]


def _verdict(card: SummaryCard) -> str:
    total = len(card.steps)
    if not total:
        return "No steps were recorded."
    noun = "step" if total == 1 else "steps"
    failed = len(card.failures)
    if not failed:
        return f"All {total} {noun} succeeded."
    return f"{failed} of {total} {noun} failed."


def _facts(card: SummaryCard) -> list[tuple[str, str]]:
    facts = [
        ("Subnets", ", ".join(str(uid) for uid in card.subnets) or "none"),
        ("Total latency", _fmt_ms(card.total_latency_ms)),
        ("Total cost", f"{_fmt_decimal(card.total_cost_usd)} USD"),
    ]
    slowest = card.slowest
    if slowest is not None:
        facts.append(("Slowest step", f"{_describe(slowest)} ({_fmt_ms(slowest.latency_ms)})"))
    failures = card.failures
    if failures:
        first = failures[0]
        facts.append(("First error", f"{_describe(first)}: {_clip(first.error)}"))
    return facts


def _describe(step: StepSummary) -> str:
    return f"#{step.index} {_clip(step.operation)} on subnet {step.subnet_uid}"


def _step_rows(card: SummaryCard, max_steps: int) -> list[list[str]]:
    return [
        [
            str(step.index),
            str(step.subnet_uid),
            _clip(step.operation),
            "n/a" if step.status_code is None else str(step.status_code),
            _fmt_ms(step.latency_ms),
            _fmt_decimal(step.cost_usd),
            _clip(step.error) if step.error is not None else "-",
        ]
        for step in card.steps[:max_steps]
    ]


def _more_note(card: SummaryCard, max_steps: int) -> list[str]:
    hidden = len(card.steps) - max_steps
    return [f"... {hidden} more step{'s' if hidden != 1 else ''} not shown"] if hidden > 0 else []


def _text_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Left-align the Operation and Error columns, right-align the rest."""
    widths = [max(len(row[col]) for row in [header, *rows]) for col in range(len(header))]
    left = {2, 6}

    def render(cells: list[str]) -> str:
        parts = [cell.ljust(w) if col in left else cell.rjust(w) for col, (cell, w) in enumerate(zip(cells, widths))]
        return "  ".join(parts).rstrip()

    return [render(header), "  ".join("-" * width for width in widths)] + [render(row) for row in rows]


def _parse_step(step: Any, index: int) -> StepSummary:
    label = f"step {index}"
    operation = _field(step, label, "operation", "method")
    subnet_uid = _field(step, label, "subnet_uid", "netuid")
    latency = _field(step, label, "latency_ms")
    cost = _get(step, "cost_usd", 0)
    status = _get(step, "status_code", None)
    error = _get(step, "error", None)

    if not isinstance(operation, str) or not operation.strip():
        raise ValueError(f"{label}: operation must be a non-empty str, got {operation!r}")
    if isinstance(subnet_uid, bool) or not isinstance(subnet_uid, int):
        raise TypeError(f"{label}: subnet_uid must be an int, got {subnet_uid!r}")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise TypeError(f"{label}: latency_ms must be a number, got {latency!r}")
    latency_ms = float(latency)
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError(f"{label}: latency_ms must be finite and >= 0, got {latency!r}")
    if status is not None and (isinstance(status, bool) or not isinstance(status, int)):
        raise TypeError(f"{label}: status_code must be an int or None, got {status!r}")

    if isinstance(error, str) and error.strip():
        reason: str | None = error.strip()
    elif error:
        reason = "error"
    elif status is not None and status >= 400:
        reason = f"HTTP {status}"
    else:
        reason = None
    return StepSummary(index, operation, subnet_uid, status, latency_ms, _cost(cost, f"{label}: cost_usd"), reason)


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


def _check_max_steps(max_steps: Any) -> None:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError(f"max_steps must be an int >= 0, got {max_steps!r}")


def _field(step: Any, label: str, name: str, alias: str | None = None) -> Any:
    for key in (name, alias):
        if key is not None:
            value = _get(step, key)
            if value is not _MISSING:
                return value
    wanted = f"{name!r}" if alias is None else f"{name!r} (or alias {alias!r})"
    raise ValueError(f"{label}: missing required field {wanted}")


def _get(source: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _clean(text: str) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _clip(text: str) -> str:
    """Clean ``text`` and shorten it to at most ``_MAX_TEXT`` characters."""
    text = _clean(text)
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 3] + "..."


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _md_code(text: str) -> str:
    return _clean(text).replace("`", "'")


def _fmt_ms(value: float) -> str:
    return f"{value:.2f} ms"


def _fmt_decimal(value: Decimal) -> str:
    return format(value, "f")
