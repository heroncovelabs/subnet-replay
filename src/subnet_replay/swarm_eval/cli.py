"""Command-line entry point for the swarm eval pipeline (ticket P7-08).

Reads a JSONL trace file, runs :func:`~.pipeline.run_swarm_eval` and writes
a JSON or Markdown report (see :mod:`.reporting`) to stdout or ``--output``.

Exit codes: ``0`` when the gate passes, ``2`` when it fails, and ``1`` when
the input file cannot be read or the report cannot be written.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

from .pipeline import PipelineConfig, PipelineReport, run_swarm_eval
from .reporting import render_json_report, render_markdown_report

__all__ = ["EXIT_GATE_FAILED", "EXIT_IO_ERROR", "EXIT_PASSED", "main"]

EXIT_PASSED = 0
EXIT_IO_ERROR = 1
EXIT_GATE_FAILED = 2
PROG = "swarm-eval"
_RENDERERS = {"json": render_json_report, "markdown": render_markdown_report}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="trace JSONL file")
    parser.add_argument("--format", choices=sorted(_RENDERERS), default="json", help="report format")
    parser.add_argument("--strict", action="store_true", help="also fail on quarantined lines, late events or any anomaly")
    parser.add_argument("--allowed-lateness", type=float, default=0.0, help="seconds an event may arrive late")
    parser.add_argument("--latency-spike", type=float, default=300.0, help="duration in seconds flagged as a spike")
    parser.add_argument("--min-lease-ttl", type=float, default=120.0, help="minimum lease TTL in seconds")
    parser.add_argument("--streak-threshold", type=int, default=3, help="no-delivery streak length flagged per miner")
    parser.add_argument("--output", help="write the report to this file instead of stdout")
    return parser


def _report_view(report: PipelineReport) -> dict[str, Any]:
    """Map a ``PipelineReport`` onto the fields the reporting module renders."""
    return {
        "gate_passed": report.gate_passed,
        "counts": {
            "events": len(report.load_result.events),
            "quarantined_lines": len(report.load_result.quarantined),
            "late_events": len(report.schedule.late_event_ids),
            "anomalies": len(report.anomalies),
        },
        "costs": report.costs,
        "anomalies": report.anomalies,
        "quarantined": report.load_result.quarantined,
        "failure_reasons": report.failure_reasons,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the swarm eval CLI and return its exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = PipelineConfig(
        allowed_lateness_s=args.allowed_lateness,
        latency_spike_s=args.latency_spike,
        min_lease_ttl_s=args.min_lease_ttl,
        no_delivery_streak_threshold=args.streak_threshold,
        strict=args.strict,
    )

    try:
        with open(args.input, encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        print(f"{PROG}: error: cannot read input {args.input!r}: {exc}", file=sys.stderr)
        return EXIT_IO_ERROR

    try:
        report = run_swarm_eval(text, config)
    except ValueError as exc:  # invalid threshold override
        parser.error(str(exc))
    rendered = _RENDERERS[args.format](_report_view(report))

    if args.output is None:
        sys.stdout.write(rendered)
    else:
        try:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(rendered)
        except OSError as exc:
            print(f"{PROG}: error: cannot write output {args.output!r}: {exc}", file=sys.stderr)
            return EXIT_IO_ERROR
    return EXIT_PASSED if report.gate_passed else EXIT_GATE_FAILED


if __name__ == "__main__":
    sys.exit(main())
