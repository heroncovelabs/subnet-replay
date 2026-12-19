"""Compare two trace files for CI: terminal table, Markdown PR summary, exit code.

Stdlib only. Both files are JSON arrays or JSONL of span records as accepted by
:func:`~subnet_replay.diff.diff_trace_runs`. The command prints an aligned
plain-text table of findings, optionally writes a Markdown summary suitable for
a pull-request comment, and exits with:

* :data:`EXIT_OK` (0) when no finding counts as a regression;
* :data:`EXIT_REGRESSION` (1) when at least one finding is a regression;
* :data:`EXIT_INVALID` (2) for usage errors or unreadable/invalid input.

Every finding kind is a regression unless it is listed with ``--allow``.
Output never contains timestamps or other run-dependent values, so identical
inputs always produce identical output.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from .cli import CliError, load_json_or_jsonl
from .diff import FINDING_KINDS, _describe, diff_trace_runs

__all__ = [
    "EXIT_INVALID",
    "EXIT_OK",
    "EXIT_REGRESSION",
    "build_parser",
    "main",
    "regression_findings",
    "render_markdown",
    "render_table",
]

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_INVALID = 2

PROG = "subnet-replay-trace-diff"

_TABLE_HEADERS = ("KIND", "TRACE", "SPAN", "DETAIL")


def regression_findings(report: Mapping[str, Any], allowed_kinds: Collection[str] = ()) -> list[dict[str, Any]]:
    """Return the findings of ``report`` whose kind is not in ``allowed_kinds``."""
    return [finding for finding in report["findings"] if finding["kind"] not in allowed_kinds]


def _finding_row(finding: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        finding["kind"],
        finding["trace_id"],
        finding["span_id"],
        _describe(finding["kind"], finding["detail"]),
    )


def _span_summary(report: Mapping[str, Any]) -> str:
    return "spans: baseline={} candidate={} matched={}".format(
        report["baseline_span_count"], report["candidate_span_count"], report["matched_span_count"]
    )


def render_table(report: Mapping[str, Any], allowed_kinds: Collection[str] = ()) -> str:
    """Render ``report`` as an aligned plain-text table for a terminal."""
    regressions = regression_findings(report, allowed_kinds)
    lines = [_span_summary(report)]
    if report["findings"]:
        rows = [_TABLE_HEADERS] + [_finding_row(finding) for finding in report["findings"]]
        widths = [max(len(row[column]) for row in rows) for column in range(len(_TABLE_HEADERS))]
        rendered = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
        rendered.insert(1, "  ".join("-" * width for width in widths))
        lines.extend(rendered)
    else:
        lines.append("no differences found")
    lines.append(f"result: {_verdict(len(regressions), len(report['findings']))}")
    return "\n".join(lines)


def _verdict(regression_count: int, finding_count: int) -> str:
    if regression_count:
        return f"FAIL ({regression_count} regression{'s' if regression_count != 1 else ''})"
    if finding_count:
        return f"PASS ({finding_count} allowed finding{'s' if finding_count != 1 else ''})"
    return "PASS"


def _md_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|") or " "


def render_markdown(
    report: Mapping[str, Any],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    allowed_kinds: Collection[str] = (),
) -> str:
    """Render ``report`` as a Markdown summary for a pull-request comment."""
    regressions = regression_findings(report, allowed_kinds)
    icon = ":x:" if regressions else ":white_check_mark:"
    lines = [
        f"## {icon} Trace diff: {_verdict(len(regressions), len(report['findings']))}",
        "",
        f"Baseline {_md_cell(baseline_name)} vs candidate {_md_cell(candidate_name)} "
        f"(latency threshold {report['latency_regression_pct']:g}%).",
        "",
        "| Spans | Baseline | Candidate | Matched |",
        "| --- | ---: | ---: | ---: |",
        "| count | {} | {} | {} |".format(
            report["baseline_span_count"], report["candidate_span_count"], report["matched_span_count"]
        ),
        "",
        "| Finding | Count | Gates |",
        "| --- | ---: | --- |",
    ]
    for kind in sorted(report["counts"]):
        gates = "allowed" if kind in allowed_kinds else "fails"
        lines.append(f"| `{kind}` | {report['counts'][kind]} | {gates} |")
    lines.append("")
    if report["findings"]:
        lines.extend(["| Kind | Trace | Span | Detail |", "| --- | --- | --- | --- |"])
        for finding in report["findings"]:
            lines.append("| " + " | ".join(_md_cell(cell) for cell in _finding_row(finding)) + " |")
    else:
        lines.append("No differences found.")
    return "\n".join(lines) + "\n"


def _load(path: str) -> list[Any]:
    records = load_json_or_jsonl(path)
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise CliError(f"record {index} in {path!r}: expected a JSON object")
    return records


def _write_markdown(text: str, path: str) -> None:
    if path == "-":
        sys.stdout.write(text)
        return
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise CliError(f"cannot write {path!r}: {exc.strerror or exc}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Compare a baseline and a candidate trace file and fail on regressions.",
    )
    parser.add_argument("baseline", help="baseline spans (JSON array or JSONL)")
    parser.add_argument("candidate", help="candidate spans (JSON array or JSONL)")
    parser.add_argument(
        "--threshold-pct",
        type=float,
        default=25.0,
        help="latency increase (percent) reported as a regression (default: 25)",
    )
    parser.add_argument(
        "--markdown",
        metavar="PATH",
        help="write a Markdown PR summary to PATH; '-' prints it instead of the table",
    )
    parser.add_argument(
        "--allow",
        action="append",
        default=[],
        choices=FINDING_KINDS,
        metavar="KIND",
        help=f"report but do not fail on this finding kind (repeatable; one of {', '.join(FINDING_KINDS)})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the trace diff and return a process exit code (never raises for bad input)."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # argparse already printed usage/help
        return exc.code if isinstance(exc.code, int) else EXIT_INVALID

    allowed = frozenset(args.allow)
    try:
        report = diff_trace_runs(
            _load(args.baseline), _load(args.candidate), latency_regression_pct=args.threshold_pct
        )
        if args.markdown is not None:
            markdown = render_markdown(
                report, baseline_name=args.baseline, candidate_name=args.candidate, allowed_kinds=allowed
            )
            _write_markdown(markdown, args.markdown)
        if args.markdown != "-":
            sys.stdout.write(render_table(report, allowed) + "\n")
    except (CliError, TypeError, ValueError) as exc:
        sys.stderr.write(f"{PROG}: error: {exc}\n")
        return EXIT_INVALID
    return EXIT_REGRESSION if regression_findings(report, allowed) else EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
