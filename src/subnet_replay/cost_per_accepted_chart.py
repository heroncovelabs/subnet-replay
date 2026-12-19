"""Cost per Accepted Outcome bar chart across task-size buckets (pure stdlib).

Each bar compares one anonymized task-size bucket (``small``, ``medium`` or
``large``).  A bucket is described by a :class:`SizeBucketMetric`, or by a
mapping with the same public keys:

``bucket``
    One of :data:`SIZE_BUCKETS`.
``total_cost``
    Finite non-negative ``int``, ``float`` or ``Decimal`` spent on the bucket.
    Floats are converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``accepted_count``
    Non-negative ``int`` number of accepted outcomes.
``label``
    Optional display label; defaults to the bucket name.

Only these keys are read: any other mapping keys (for example private reserve
or margin inputs) are ignored and never reach the output.  Cost per accepted
outcome is ``total_cost / accepted_count`` computed in a local decimal context
with :data:`DIVISION_PRECISION` significant digits, or ``None`` when nothing
was accepted.

:func:`render_cost_per_accepted_svg` draws a standalone SVG bar chart and
:func:`render_cost_per_accepted_markdown` a Markdown table with a text bar per
bucket.  Buckets are always drawn in :data:`SIZE_BUCKETS` order, all text is
XML-escaped, neither output references external resources, and the same
inputs always produce byte-identical output.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .flamegraph_svg import escape_xml

__all__ = [
    "SIZE_BUCKETS",
    "SizeBucketMetric",
    "render_cost_per_accepted_markdown",
    "render_cost_per_accepted_svg",
]

SIZE_BUCKETS = ("small", "medium", "large")
DIVISION_PRECISION = 28
DEFAULT_TITLE = "Cost per Accepted Outcome by task size"

_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=decimal.ROUND_HALF_EVEN)
_ZERO = Decimal(0)
_MONEY_STEP = Decimal("0.0001")
_COORD_STEP = Decimal("0.01")
_MISSING = object()

_WIDTH = 640
_HEIGHT = 320
_LEFT = 60
_RIGHT = 20
_TOP = 50
_BOTTOM = 40
_BAR_FILL = 0.6
_BAR_COLOR = "#1f77b4"
_AXIS_COLOR = "#888888"
_TEXT_BAR_WIDTH = 20


@dataclass(frozen=True)
class SizeBucketMetric:
    """Total cost and accepted outcomes of one anonymized task-size bucket."""

    bucket: str
    total_cost: Decimal
    accepted_count: int
    label: str | None = None

    def __post_init__(self) -> None:
        if self.bucket not in SIZE_BUCKETS:
            raise ValueError(f"bucket must be one of {SIZE_BUCKETS}, got {self.bucket!r}")
        object.__setattr__(self, "total_cost", _to_decimal(self.total_cost))
        count = self.accepted_count
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"accepted_count must be a non-negative int, got {count!r}")
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError(f"label must be a string or None, got {type(self.label).__name__}")

    @property
    def display_label(self) -> str:
        return self.bucket if self.label is None else self.label

    @property
    def cost_per_accepted(self) -> Decimal | None:
        if self.accepted_count == 0:
            return None
        return _DIVIDE.divide(self.total_cost, Decimal(self.accepted_count))


def render_cost_per_accepted_svg(
    metrics: Iterable[SizeBucketMetric | Mapping[str, Any]], *, title: str = DEFAULT_TITLE
) -> str:
    """Render ``metrics`` as a standalone SVG bar chart ending with a newline.

    Buckets without accepted outcomes get no bar and an ``n/a`` value label.
    Raises :class:`TypeError` or :class:`ValueError` for malformed metrics,
    duplicate buckets or a non-string title.
    """
    rows = _ordered(metrics, title)
    with decimal.localcontext(_DIVIDE):
        return _svg(rows, title)


def render_cost_per_accepted_markdown(
    metrics: Iterable[SizeBucketMetric | Mapping[str, Any]], *, title: str = DEFAULT_TITLE
) -> str:
    """Render ``metrics`` as a Markdown table with a text bar per bucket.

    Raises the same errors as :func:`render_cost_per_accepted_svg`.
    """
    rows = _ordered(metrics, title)
    with decimal.localcontext(_DIVIDE):
        return _markdown(rows, title)


def _svg(rows: list[SizeBucketMetric], title: str) -> str:
    values = [row.cost_per_accepted for row in rows]
    peak = max((value for value in values if value is not None), default=_ZERO)
    plot_width = _WIDTH - _LEFT - _RIGHT
    plot_height = _HEIGHT - _TOP - _BOTTOM
    baseline = _TOP + plot_height

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{_HEIGHT}" '
        f'viewBox="0 0 {_WIDTH} {_HEIGHT}" font-family="monospace" font-size="12">',
        f"<title>{escape_xml(title)}</title>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="10" y="20" font-weight="bold">{escape_xml(title)}</text>',
        f'<text x="10" y="38">max {_money(peak)} USD per accepted outcome</text>',
        f'<line x1="{_LEFT}" y1="{baseline}" x2="{_WIDTH - _RIGHT}" y2="{baseline}" stroke="{_AXIS_COLOR}"/>',
    ]
    if not rows:
        lines.append(f'<text x="{_WIDTH // 2}" y="{_TOP + plot_height // 2}" text-anchor="middle">no data</text>')

    slot = Decimal(plot_width) / len(rows) if rows else _ZERO
    for index, (row, value) in enumerate(zip(rows, values)):
        center = _LEFT + slot * index + slot / 2
        value_text = "n/a" if value is None else f"{_money(value)} USD"
        label = escape_xml(row.display_label)
        height = _ZERO if value is None or peak == _ZERO else value * plot_height / peak
        top = baseline - height
        if value is not None:
            bar_width = slot * Decimal(str(_BAR_FILL))
            lines.append(
                f'<rect class="bar" data-bucket="{row.bucket}" x="{_coord(center - bar_width / 2)}" '
                f'y="{_coord(top)}" width="{_coord(bar_width)}" height="{_coord(height)}" fill="{_BAR_COLOR}">'
                f"<title>{label}: {value_text} ({row.accepted_count} accepted)</title></rect>"
            )
        lines.append(
            f'<text class="value" x="{_coord(center)}" y="{_coord(top - 6)}" text-anchor="middle">{value_text}</text>'
        )
        lines.append(
            f'<text class="bucket-label" x="{_coord(center)}" y="{baseline + 20}" text-anchor="middle">{label}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _markdown(rows: list[SizeBucketMetric], title: str) -> str:
    values = [row.cost_per_accepted for row in rows]
    peak = max((value for value in values if value is not None), default=_ZERO)
    lines = [
        f"## {_escape_markdown(title)}",
        "",
        "| Bucket | Total cost (USD) | Accepted | Cost per accepted (USD) | Chart |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row, value in zip(rows, values):
        bar = _text_bar(value, peak)
        lines.append(
            f"| {_escape_markdown(row.display_label)} | {_money(row.total_cost)} | {row.accepted_count} "
            f"| {'n/a' if value is None else _money(value)} | {f'`{bar}`' if bar else ''} |"
        )
    if not rows:
        lines.append("| _no data_ | | | | |")
    return "\n".join(lines) + "\n"


def _ordered(metrics: Any, title: Any) -> list[SizeBucketMetric]:
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    if metrics is None or isinstance(metrics, (str, bytes, Mapping)):
        raise TypeError("metrics must be an iterable of SizeBucketMetric or mappings")
    by_bucket: dict[str, SizeBucketMetric] = {}
    for index, item in enumerate(metrics):
        metric = _coerce(item, index)
        if metric.bucket in by_bucket:
            raise ValueError(f"metric {index}: duplicate bucket {metric.bucket!r}")
        by_bucket[metric.bucket] = metric
    return [by_bucket[bucket] for bucket in SIZE_BUCKETS if bucket in by_bucket]


def _coerce(item: Any, index: int) -> SizeBucketMetric:
    if isinstance(item, SizeBucketMetric):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"metric {index} must be a SizeBucketMetric or mapping, got {type(item).__name__}")
    fields = {}
    for name in ("bucket", "total_cost", "accepted_count"):
        value = item.get(name, _MISSING)
        if value is _MISSING:
            raise ValueError(f"metric {index}: missing required field {name!r}")
        fields[name] = value
    return SizeBucketMetric(label=item.get("label"), **fields)


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"total_cost must be an int, float or Decimal, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"total_cost must be finite, got {value!r}")
        value = Decimal(repr(value))
    value = Decimal(value)
    if not value.is_finite() or value < 0:
        raise ValueError(f"total_cost must be finite and non-negative, got {value!r}")
    return value


def _money(value: Decimal) -> str:
    return f"{value.quantize(_MONEY_STEP, context=_DIVIDE):f}"


def _coord(value: Decimal) -> str:
    text = f"{value.quantize(_COORD_STEP, context=_DIVIDE):f}"
    return text.rstrip("0").rstrip(".")


def _text_bar(value: Decimal | None, peak: Decimal) -> str:
    if value is None or peak == _ZERO:
        return ""
    filled = (value * _TEXT_BAR_WIDTH / peak).to_integral_value()
    return "#" * int(filled)


def _escape_markdown(text: str) -> str:
    escaped = escape_xml(text).replace("\\", "\\\\").replace("|", "\\|")
    return " ".join(escaped.splitlines())
