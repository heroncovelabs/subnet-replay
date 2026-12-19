"""Standalone SVG timeline/flamegraph of subnet request spans (stdlib only).

Each span is a mapping (or an object with matching attributes) providing:

``name``
    Non-empty string naming the request or step.
``start_ms``
    Finite start time in milliseconds.
``duration_ms``
    Finite non-negative duration in milliseconds.
``depth``
    Optional non-negative integer nesting level (default ``0``); depth ``0``
    is the top row and deeper spans are stacked below it.
``netuid``
    Optional non-negative integer subnet id, shown as an ``sn<netuid>``
    prefix and used to pick the bar colour.

:func:`render_flamegraph_svg` draws one bar per span, positioned relative to
the earliest start as a fraction of the overall time range. Bars carry a
``<title>`` tooltip with the full label and a visible ``name (duration)``
label when wide enough, truncated with an ellipsis to fit. Durations are
formatted as ``us`` below one millisecond, ``s`` from one second, and ``ms``
otherwise.

Every piece of text passes through :func:`escape_xml`, which escapes markup
characters and replaces characters that are not allowed in XML 1.0 with
U+FFFD, so the output is always well-formed. The document references no
external resources, and spans are drawn in a fixed order (depth, start,
longest first, name, input position), so the same inputs always produce
byte-identical output.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Any, Iterable, Mapping

__all__ = ["escape_xml", "format_duration", "render_flamegraph_svg"]

_PADDING = 10
_HEADER_HEIGHT = 24
_CHAR_WIDTH = 7.0
_MIN_LABEL_CHARS = 4
_MIN_BAR_WIDTH = 1.0
_ELLIPSIS = "..."
_NO_COLOR = "#9e9e9e"
_PALETTE = ("#e8743b", "#f2a541", "#d9534f", "#f0ad4e", "#c9643b", "#e5a00d", "#d98c5f", "#b5523b")

_MISSING = object()
# Everything outside the XML 1.0 ``Char`` production.
_INVALID_XML_CHARS = re.compile(
    f"[^\t\n\r\x20-{chr(0xD7FF)}{chr(0xE000)}-{chr(0xFFFD)}{chr(0x10000)}-{chr(0x10FFFF)}]"
)
_REPLACEMENT_CHAR = chr(0xFFFD)
_XML_ENTITIES = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"})


def escape_xml(value: str) -> str:
    """Return ``value`` safe for XML text and attribute values.

    Markup characters become entities and characters forbidden in XML 1.0
    (most control characters, lone surrogates, U+FFFE and U+FFFF) become
    U+FFFD.
    """
    return _INVALID_XML_CHARS.sub(_REPLACEMENT_CHAR, value).translate(_XML_ENTITIES)


def format_duration(duration_ms: float) -> str:
    """Format a millisecond duration as a short human-readable label."""
    if 0 < duration_ms < 1:
        return f"{_trim(duration_ms * 1000)} us"
    if duration_ms >= 1000:
        return f"{_trim(duration_ms / 1000)} s"
    return f"{_trim(duration_ms)} ms"


def render_flamegraph_svg(
    spans: Iterable[Any],
    *,
    title: str = "Subnet Request Flamegraph",
    width: int = 1200,
    row_height: int = 20,
) -> str:
    """Render ``spans`` as a standalone SVG document.

    Raises :class:`TypeError` for a non-string title or unsupported spans, and
    :class:`ValueError` for missing or invalid span fields or layout options.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    if isinstance(width, bool) or not isinstance(width, int) or width < 2 * _PADDING + 1:
        raise ValueError(f"width must be an integer >= {2 * _PADDING + 1}")
    if isinstance(row_height, bool) or not isinstance(row_height, int) or row_height < 1:
        raise ValueError("row_height must be a positive integer")

    parsed = [_parse_span(span, index) for index, span in enumerate(spans)]
    parsed.sort(key=lambda s: (s["depth"], s["start"], -s["duration"], s["name"], s["index"]))

    chart_width = width - 2 * _PADDING
    rows = max((s["depth"] for s in parsed), default=0) + 1
    height = _HEADER_HEIGHT + rows * row_height + 2 * _PADDING

    if parsed:
        origin = min(s["start"] for s in parsed)
        total = max(s["start"] + s["duration"] for s in parsed) - origin
        heading = f"{title} - {len(parsed)} spans, {format_duration(total)}"
    else:
        origin = total = 0.0
        heading = f"{title} - no spans"
    scale = chart_width / total if total > 0 else 0.0

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="monospace" font-size="12">',
        f"<title>{escape_xml(title)}</title>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{_PADDING}" y="{_PADDING + 12}" font-weight="bold">{escape_xml(heading)}</text>',
    ]
    for span in parsed:
        bar_width = max(span["duration"] * scale, _MIN_BAR_WIDTH)
        x = _PADDING + min((span["start"] - origin) * scale, chart_width - bar_width)
        y = _PADDING + _HEADER_HEIGHT + span["depth"] * row_height
        label = f"{span['label']} ({format_duration(span['duration'])})"
        lines.append('<g class="span">')
        lines.append(
            f'<rect x="{_trim(x)}" y="{y}" width="{_trim(bar_width)}" height="{max(row_height - 1, 1)}" '
            f'fill="{_color(span["netuid"])}" stroke="#ffffff" stroke-width="0.5">'
            f"<title>{escape_xml(label)}</title></rect>"
        )
        visible = _fit_label(label, bar_width)
        if visible:
            text_y = y + row_height / 2 + 4
            lines.append(f'<text x="{_trim(x + 3)}" y="{_trim(text_y)}">{escape_xml(visible)}</text>')
        lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _parse_span(span: Any, index: int) -> dict[str, Any]:
    name = _field(span, "name", index)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"span {index}: name must be a non-empty string")

    start = _number(_field(span, "start_ms", index), "start_ms", index)
    duration = _number(_field(span, "duration_ms", index), "duration_ms", index)
    if duration < 0:
        raise ValueError(f"span {index}: duration_ms must be non-negative")

    depth = _optional_field(span, "depth", 0)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError(f"span {index}: depth must be a non-negative integer")

    netuid = _optional_field(span, "netuid", None)
    if netuid is not None and (isinstance(netuid, bool) or not isinstance(netuid, int) or netuid < 0):
        raise ValueError(f"span {index}: netuid must be a non-negative integer")

    return {
        "index": index,
        "name": name,
        "label": name if netuid is None else f"sn{netuid} {name}",
        "start": float(start),
        "duration": float(duration),
        "depth": depth,
        "netuid": netuid,
    }


def _field(span: Any, name: str, index: int) -> Any:
    if isinstance(span, Mapping):
        if name not in span:
            raise ValueError(f"span {index}: missing field {name!r}")
        return span[name]
    if not hasattr(span, name):
        raise TypeError(f"span {index}: expected a mapping or object with field {name!r}")
    return getattr(span, name)


def _optional_field(span: Any, name: str, default: Any) -> Any:
    if isinstance(span, Mapping):
        value = span.get(name, _MISSING)
    else:
        value = getattr(span, name, _MISSING)
    return default if value is _MISSING or value is None else value


def _number(value: Any, name: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"span {index}: {name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"span {index}: {name} must be finite")
    return value


def _color(netuid: int | None) -> str:
    if netuid is None:
        return _NO_COLOR
    return _PALETTE[zlib.crc32(str(netuid).encode("ascii")) % len(_PALETTE)]


def _fit_label(label: str, bar_width: float) -> str:
    max_chars = int((bar_width - 6) / _CHAR_WIDTH)
    if max_chars < _MIN_LABEL_CHARS:
        return ""
    if len(label) <= max_chars:
        return label
    return label[: max_chars - len(_ELLIPSIS)] + _ELLIPSIS


def _trim(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text
