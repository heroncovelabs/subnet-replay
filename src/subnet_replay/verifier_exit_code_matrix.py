"""Verifier exit-code matrix: exit codes per task category plus top failure signatures.

Stdlib only. Each event is a mapping or an object with matching attributes
providing:

``category``
    Non-empty task category name.
``exit_code``
    Integer verifier exit code. The known codes are listed in
    :data:`EXIT_CODE_LABELS`; any other code gets its own ``unknown`` column.
``signature`` (optional)
    Free-form failure signature, e.g. the first line of the failing assertion.
    Whitespace runs are collapsed. When absent, ``None`` or blank, failures
    are grouped under the exit code label instead.

The matrix is deterministic: categories are sorted, known codes keep the
order of :data:`EXIT_CODE_LABELS` and unknown codes follow in ascending
order, and failure signatures are ranked by descending count, then by exit
code, then by signature text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "EXIT_CODE_LABELS",
    "ExitCodeMatrix",
    "FailureSignature",
    "build_exit_code_matrix",
    "label_exit_code",
    "render_matrix_markdown",
]

PASS_EXIT_CODE = 0
EXIT_CODE_LABELS: dict[int, str] = {
    0: "pass",
    1: "test fail",
    86: "assertion fail",
    98: "runtime unavailable",
    124: "timeout",
    125: "output cap",
}
UNKNOWN_LABEL = "unknown"
DEFAULT_TOP_N = 5


@dataclass(frozen=True)
class FailureSignature:
    """A distinct failure signature and how often it occurred."""

    exit_code: int
    signature: str
    count: int
    categories: tuple[str, ...]


@dataclass(frozen=True)
class ExitCodeMatrix:
    """Event counts per (category, exit code) and the top failure signatures.

    ``cells[i][j]`` is the number of events of ``categories[i]`` that exited
    with ``exit_codes[j]``.
    """

    categories: tuple[str, ...]
    exit_codes: tuple[int, ...]
    cells: tuple[tuple[int, ...], ...]
    top_signatures: tuple[FailureSignature, ...]

    def count(self, category: str, exit_code: int) -> int:
        """Return the number of ``category`` events exiting with ``exit_code``."""
        if category not in self.categories or exit_code not in self.exit_codes:
            return 0
        return self.cells[self.categories.index(category)][self.exit_codes.index(exit_code)]

    def row_total(self, category: str) -> int:
        """Return the number of events in ``category``."""
        if category not in self.categories:
            return 0
        return sum(self.cells[self.categories.index(category)])

    def column_total(self, exit_code: int) -> int:
        """Return the number of events exiting with ``exit_code`` across categories."""
        if exit_code not in self.exit_codes:
            return 0
        column = self.exit_codes.index(exit_code)
        return sum(row[column] for row in self.cells)

    @property
    def total(self) -> int:
        """Return the number of events in the matrix."""
        return sum(sum(row) for row in self.cells)

    def pass_rate(self, category: str | None = None) -> float | None:
        """Return the pass fraction of ``category`` (or overall), ``None`` if empty."""
        if category is None:
            passed, total = self.column_total(PASS_EXIT_CODE), self.total
        else:
            passed, total = self.count(category, PASS_EXIT_CODE), self.row_total(category)
        return None if total == 0 else passed / total


def build_exit_code_matrix(events: Iterable[Any], *, top_n: int = DEFAULT_TOP_N) -> ExitCodeMatrix:
    """Aggregate verifier ``events`` into an :class:`ExitCodeMatrix`.

    ``top_n`` caps the number of failure signatures kept. Raises
    :class:`TypeError` or :class:`ValueError` for malformed events or a
    negative ``top_n``.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an integer, got {top_n!r}")
    if top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n!r}")

    counts: dict[tuple[str, int], int] = {}
    failures: dict[tuple[int, str], dict[str, int]] = {}
    for index, event in enumerate(events):
        category, exit_code, signature = _parse(event, index)
        counts[(category, exit_code)] = counts.get((category, exit_code), 0) + 1
        if exit_code != PASS_EXIT_CODE:
            per_category = failures.setdefault((exit_code, signature), {})
            per_category[category] = per_category.get(category, 0) + 1

    categories = tuple(sorted({category for category, _ in counts}))
    unknown = sorted({code for _, code in counts if code not in EXIT_CODE_LABELS})
    exit_codes = (*EXIT_CODE_LABELS, *unknown)
    cells = tuple(tuple(counts.get((category, code), 0) for code in exit_codes) for category in categories)

    ranked = sorted(
        (
            FailureSignature(code, signature, sum(per_category.values()), tuple(sorted(per_category)))
            for (code, signature), per_category in failures.items()
        ),
        key=lambda item: (-item.count, item.exit_code, item.signature),
    )
    return ExitCodeMatrix(categories, exit_codes, cells, tuple(ranked[:top_n]))


def render_matrix_markdown(matrix: ExitCodeMatrix) -> str:
    """Render an :class:`ExitCodeMatrix` as Markdown."""
    passed = matrix.column_total(PASS_EXIT_CODE)
    lines = [
        "# Verifier exit-code matrix",
        "",
        f"- Events: {matrix.total} ({passed} passed, {matrix.total - passed} failed)",
        f"- Pass rate: {_fmt_rate(matrix.pass_rate())}",
        "",
        "## Exit codes by category",
        "",
    ]
    header = ["Category", *(f"{code} {label_exit_code(code)}" for code in matrix.exit_codes), "Total", "Pass rate"]
    rows = [
        [_escape(category), *map(str, row), str(sum(row)), _fmt_rate(matrix.pass_rate(category))]
        for category, row in zip(matrix.categories, matrix.cells)
    ]
    if rows:
        totals = [str(matrix.column_total(code)) for code in matrix.exit_codes]
        rows.append(["**Total**", *totals, str(matrix.total), _fmt_rate(matrix.pass_rate())])
    lines += _md_table(header, rows)

    signature_rows = [
        [
            str(rank),
            f"{item.exit_code} {label_exit_code(item.exit_code)}",
            _escape(item.signature),
            str(item.count),
            _escape(", ".join(item.categories)),
        ]
        for rank, item in enumerate(matrix.top_signatures, start=1)
    ]
    lines += ["", "## Top failure signatures", ""]
    lines += _md_table(["Rank", "Exit code", "Signature", "Count", "Categories"], signature_rows)
    return "\n".join(lines) + "\n"


def label_exit_code(exit_code: int) -> str:
    """Return the human-readable label of ``exit_code``."""
    return EXIT_CODE_LABELS.get(exit_code, UNKNOWN_LABEL)


def _parse(event: Any, index: int) -> tuple[str, int, str]:
    category = _field(event, "category", index)
    if not isinstance(category, str) or not category.strip():
        raise ValueError(f"event {index} category must be a non-empty string, got {category!r}")
    exit_code = _field(event, "exit_code", index)
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise TypeError(f"event {index} exit_code must be an integer, got {exit_code!r}")
    signature = event.get("signature") if isinstance(event, Mapping) else getattr(event, "signature", None)
    if signature is not None and not isinstance(signature, str):
        raise TypeError(f"event {index} signature must be a string or None, got {signature!r}")
    normalized = " ".join(signature.split()) if signature else ""
    return category.strip(), exit_code, normalized or label_exit_code(exit_code)


def _field(event: Any, name: str, index: int) -> Any:
    if isinstance(event, Mapping):
        if name not in event:
            raise ValueError(f"event {index} is missing {name!r}")
        return event[name]
    if not hasattr(event, name):
        raise ValueError(f"event {index} is missing {name!r}")
    return getattr(event, name)


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"
