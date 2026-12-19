"""Standalone SVG waterfall of execution trace steps (stdlib only).

A job execution is a sequence of steps such as ``clone``, ``setup``,
``edit``, ``verify`` and ``judge``. Each step is described by a
:class:`TraceSpan` and :func:`render_step_flamegraph_svg` draws one
horizontal bar per span, positioned on a shared time axis that starts at the
earliest span start. Passing steps are drawn green and failing steps red.
Long step names are shortened with an ellipsis in the label column; each bar
carries a ``<title>`` tooltip with the full name, duration and status.

Rows are ordered by start time, keeping input order for equal starts. Every
label is XML-escaped (characters not allowed in XML 1.0 become U+FFFD), the
document references no external resources, and coordinates use fixed
precision, so the same inputs always produce byte-identical output.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["TraceSpan", "render_step_flamegraph_svg"]

PASS_COLOR = "#2e7d32"
FAIL_COLOR = "#c62828"

_PADDING = 10
_HEADER_HEIGHT = 24
_LABEL_WIDTH = 120
_ROW_HEIGHT = 20
_ROW_GAP = 4
_MIN_CHART_WIDTH = 100
_MIN_BAR_WIDTH = 1.0
_MAX_LABEL_CHARS = 16
_ELLIPSIS = "..."
_FONT = 'font-family="monospace" font-size="12"'

# Everything outside the XML 1.0 ``Char`` production.
_INVALID_XML_CHARS = re.compile(
    f"[^\t\n\r\x20-{chr(0xD7FF)}{chr(0xE000)}-{chr(0xFFFD)}{chr(0x10000)}-{chr(0x10FFFF)}]"
)
_XML_ENTITIES = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"})


@dataclass(frozen=True)
class TraceSpan:
    """One timed execution step.

    ``name`` is a non-empty step name (e.g. ``"verify"``), ``start_ms`` a
    finite start time and ``duration_ms`` a finite non-negative duration, both
    in milliseconds. ``passed`` selects the bar colour.
    """

    name: str
    start_ms: float
    duration_ms: float
    passed: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        for field in ("start_ms", "duration_ms"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{field} must be a finite number")
        if self.duration_ms < 0:
            raise ValueError("duration_ms must be non-negative")
        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a bool")

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.duration_ms


def _escape(value: str) -> str:
    return _INVALID_XML_CHARS.sub(chr(0xFFFD), value).translate(_XML_ENTITIES)


def _truncate(name: str) -> str:
    """Shorten ``name`` so it fits in the label column."""
    if len(name) <= _MAX_LABEL_CHARS:
        return name
    return name[: _MAX_LABEL_CHARS - len(_ELLIPSIS)] + _ELLIPSIS


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def _format_ms(value: float) -> str:
    return f"{value:.1f} ms"


def render_step_flamegraph_svg(spans: Iterable[TraceSpan], *, width: int = 900) -> str:
    """Return a self-contained SVG document drawing ``spans`` as a waterfall."""
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an int")
    min_width = 2 * _PADDING + _LABEL_WIDTH + _MIN_CHART_WIDTH
    if width < min_width:
        raise ValueError(f"width must be at least {min_width}")
    items = list(spans)
    for span in items:
        if not isinstance(span, TraceSpan):
            raise TypeError("spans must contain TraceSpan instances")
    rows = sorted(items, key=lambda span: span.start_ms)

    chart_x = _PADDING + _LABEL_WIDTH
    chart_width = width - chart_x - _PADDING
    row_count = max(len(rows), 1)
    height = _PADDING + _HEADER_HEIGHT + row_count * (_ROW_HEIGHT + _ROW_GAP) + _PADDING

    if rows:
        origin = rows[0].start_ms
        total = max(span.end_ms for span in rows) - origin
        failed = sum(1 for span in rows if not span.passed)
        header = f"{len(rows)} steps, {failed} failed, total {_format_ms(total)}"
    else:
        origin = total = 0.0
        header = "no steps"
    scale = chart_width / total if total > 0 else 0.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{_PADDING}" y="{_PADDING + 14}" {_FONT}>{_escape(header)}</text>',
    ]
    for index, span in enumerate(rows):
        y = _PADDING + _HEADER_HEIGHT + index * (_ROW_HEIGHT + _ROW_GAP)
        x = chart_x + (span.start_ms - origin) * scale
        bar_width = max(span.duration_ms * scale, _MIN_BAR_WIDTH)
        status = "pass" if span.passed else "fail"
        color = PASS_COLOR if span.passed else FAIL_COLOR
        name = _escape(_truncate(span.name))
        tooltip = _escape(f"{span.name}: {_format_ms(span.duration_ms)} ({status})")
        lines.append(f'<g class="span {status}">')
        lines.append(f"<title>{tooltip}</title>")
        lines.append(f'<text x="{_PADDING}" y="{y + 14}" {_FONT}>{name}</text>')
        lines.append(
            f'<rect x="{_fmt(x)}" y="{y}" width="{_fmt(bar_width)}" height="{_ROW_HEIGHT}" fill="{color}"/>'
        )
        lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"
