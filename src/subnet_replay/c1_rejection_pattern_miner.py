"""Group Graded C1 judge findings into rejection-reason categories.

Stdlib only. A Graded reviewer rejects a delivery against criterion C1 with
free-text findings. This module sorts those findings into a small set of
categories so recurring gaps can be written into future contracts:

``typing``
    Wrong or unchecked types (``bool`` passed as ``int``, non-string input).
``zero_value``
    Zero, empty, ``None`` or missing values.
``bounds``
    Negative, out-of-range, overflowing or off-by-one values.
``edge_case``
    Other unhandled corner cases (duplicates, NaN, unicode, unsorted input).
``other``
    Findings that match none of the above.

Each finding is a mapping (or an object with matching attributes) with:

``text``
    Non-empty string holding the judge finding.
``source``
    Optional ``"public repo"`` or ``"private repo"``; defaults to
    ``"public repo"``.

Keywords are matched as whole words against the lower-cased, whitespace
collapsed text, in :data:`CATEGORIES` order; the first matching category
wins. Identical inputs always yield identical output and inputs are never
mutated.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BOUNDS",
    "CATEGORIES",
    "CLARITY_HINTS",
    "DEFAULT_TITLE",
    "EDGE_CASE",
    "KEYWORDS",
    "OTHER",
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "SIGNATURE",
    "SOURCES",
    "TYPING",
    "ZERO_VALUE",
    "PatternGroup",
    "RejectionPatternReport",
    "categorize_finding",
    "mine_rejection_patterns",
    "render_markdown",
]

TYPING = "typing"
ZERO_VALUE = "zero_value"
BOUNDS = "bounds"
EDGE_CASE = "edge_case"
OTHER = "other"

#: Categories in match priority order; :data:`OTHER` is the fallback.
CATEGORIES: tuple[str, ...] = (TYPING, ZERO_VALUE, BOUNDS, EDGE_CASE, OTHER)

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
SOURCES: tuple[str, ...] = (PUBLIC_REPO, PRIVATE_REPO)

#: Whole-word, case-insensitive keywords per category.
KEYWORDS: Mapping[str, tuple[str, ...]] = {
    TYPING: (
        "type",
        "types",
        "typed",
        "typing",
        "typeerror",
        "isinstance",
        "bool",
        "boolean",
        "not a string",
        "not an int",
        "not a number",
        "non-numeric",
        "non-string",
        "annotation",
        "annotations",
    ),
    ZERO_VALUE: (
        "zero",
        "0",
        "0.0",
        "zerodivisionerror",
        "division by zero",
        "empty",
        "none",
        "null",
        "missing",
        "blank",
    ),
    BOUNDS: (
        "bound",
        "bounds",
        "out of range",
        "range",
        "negative",
        "overflow",
        "underflow",
        "exceeds",
        "maximum",
        "minimum",
        "limit",
        "off-by-one",
        "off by one",
        "indexerror",
    ),
    EDGE_CASE: (
        "edge case",
        "edge cases",
        "corner case",
        "corner cases",
        "duplicate",
        "duplicates",
        "nan",
        "infinity",
        "inf",
        "unicode",
        "whitespace",
        "unsorted",
        "single element",
        "tie",
        "ties",
    ),
}

#: Contract wording that would have prevented each category of finding.
CLARITY_HINTS: Mapping[str, str] = {
    TYPING: "State accepted input types and that bool is not a number.",
    ZERO_VALUE: "State the expected result for zero, empty and missing inputs.",
    BOUNDS: "State valid ranges and whether limits are inclusive.",
    EDGE_CASE: "List the corner cases the tests must cover.",
    OTHER: "Review these findings by hand for new categories.",
}

DEFAULT_TITLE = "Graded C1 rejection patterns"
SIGNATURE = "The Ormas team"

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        category,
        re.compile(
            r"(?<![\w.])(?:" + "|".join(re.escape(word) for word in words) + r")(?!\w|\.\d)"
        ),
    )
    for category, words in KEYWORDS.items()
)


@dataclass(frozen=True)
class PatternGroup:
    """Findings sharing one category.

    ``count`` is the number of findings, ``share`` their rounded percentage of
    all findings, ``sources`` the distinct repo sources in :data:`SOURCES`
    order and ``examples`` up to ``max_examples`` distinct normalized texts
    in first-seen order.
    """

    category: str
    count: int
    share: float
    sources: tuple[str, ...]
    examples: tuple[str, ...]

    @property
    def hint(self) -> str:
        """Contract clarity hint for this category."""
        return CLARITY_HINTS[self.category]

    def to_dict(self) -> dict[str, Any]:
        """Return the group as a JSON-compatible mapping."""
        return {
            "category": self.category,
            "count": self.count,
            "share": self.share,
            "sources": list(self.sources),
            "examples": list(self.examples),
            "hint": self.hint,
        }


@dataclass(frozen=True)
class RejectionPatternReport:
    """All categorized findings: ``groups`` sorted by count, then category order."""

    total: int
    groups: tuple[PatternGroup, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-compatible mapping."""
        return {"total": self.total, "groups": [group.to_dict() for group in self.groups]}


def categorize_finding(text: str) -> str:
    """Return the category for one finding ``text``.

    Raises :class:`TypeError` for a non-string and :class:`ValueError` for a
    blank string.
    """
    return _classify(_normalize(text, "text"))


def mine_rejection_patterns(findings: Iterable[Any], *, max_examples: int = 3) -> RejectionPatternReport:
    """Categorize ``findings`` and group them by category.

    Only non-empty categories are reported, highest count first with ties
    broken by :data:`CATEGORIES` order. Shares are rounded to one decimal
    place. Empty input yields a report with ``total == 0`` and no groups.

    Raises :class:`TypeError` when ``findings`` is not an iterable of
    mappings/objects, a ``text`` is not a string or ``max_examples`` is not an
    int, and :class:`ValueError` for a blank or missing ``text``, an unknown
    ``source`` or a negative ``max_examples``.
    """
    if isinstance(max_examples, bool) or not isinstance(max_examples, int):
        raise TypeError(f"max_examples must be an int, got {type(max_examples).__name__}")
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}")
    if findings is None or isinstance(findings, (str, bytes, Mapping)) or not isinstance(findings, Iterable):
        raise TypeError(f"findings must be an iterable of findings, got {type(findings).__name__}")

    counts = {category: 0 for category in CATEGORIES}
    sources: dict[str, set[str]] = {category: set() for category in CATEGORIES}
    examples: dict[str, list[str]] = {category: [] for category in CATEGORIES}
    total = 0
    for index, item in enumerate(findings):
        text, source = _finding_fields(item, index)
        category = _classify(text)
        counts[category] += 1
        sources[category].add(source)
        if len(examples[category]) < max_examples and text not in examples[category]:
            examples[category].append(text)
        total += 1

    ranked = sorted(
        (category for category in CATEGORIES if counts[category]),
        key=lambda category: (-counts[category], CATEGORIES.index(category)),
    )
    groups = tuple(
        PatternGroup(
            category=category,
            count=counts[category],
            share=round(100.0 * counts[category] / total, 1),
            sources=tuple(source for source in SOURCES if source in sources[category]),
            examples=tuple(examples[category]),
        )
        for category in ranked
    )
    return RejectionPatternReport(total=total, groups=groups)


def render_markdown(report: RejectionPatternReport, *, title: str = DEFAULT_TITLE) -> str:
    """Render ``report`` as a Markdown section signed by :data:`SIGNATURE`.

    Raises :class:`TypeError` for a non-report or a non-string title.
    """
    if not isinstance(report, RejectionPatternReport):
        raise TypeError(f"report must be a RejectionPatternReport, got {type(report).__name__}")
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    lines = [f"## {_escape(title)}", ""]
    if not report.groups:
        lines.append("_No Graded findings._")
    else:
        lines += [
            f"{report.total} Graded findings.",
            "",
            "| Category | Count | Share | Sources | Contract hint |",
            "| --- | ---: | ---: | --- | --- |",
        ]
        for group in report.groups:
            lines.append(
                f"| {group.category} | {group.count} | {group.share:.1f}% "
                f"| {', '.join(group.sources)} | {_escape(group.hint)} |"
            )
    lines += ["", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"


def _normalize(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string, got {type(value).__name__}")
    text = " ".join(value.split()).lower()
    if not text:
        raise ValueError(f"{context} must be a non-empty string")
    return text


def _classify(text: str) -> str:
    for category, pattern in _PATTERNS:
        if pattern.search(text):
            return category
    return OTHER


def _finding_fields(item: Any, index: int) -> tuple[str, str]:
    if isinstance(item, Mapping):
        text = item.get("text")
        source = item.get("source", PUBLIC_REPO)
    else:
        text = getattr(item, "text", None)
        source = getattr(item, "source", PUBLIC_REPO)
    if text is None:
        raise ValueError(f"finding {index}: text is required")
    normalized = _normalize(text, f"finding {index}: text")
    if source is None:
        source = PUBLIC_REPO
    if source not in SOURCES:
        raise ValueError(f"finding {index}: source must be one of {SOURCES}, got {source!r}")
    return normalized, source


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
