"""Command line entry point for the swarm evaluation pipeline (P7-08).

Run as ``python -m subnet_replay.swarm_eval.cli --input trace.jsonl``.

Exit codes:

* ``0`` - the release gate passed (``report.gate_passed`` is True).
* ``2`` - the release gate failed.
* ``1`` - I/O error (missing or unreadable input, unwritable ``--output``) or
  invalid command line usage. ``2`` is reserved for gate failures, so argparse
  usage errors are mapped to ``1`` instead of argparse's default ``2``.

Stdlib only.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from .pipeline import PipelineConfig, run_swarm_eval
from .reporting import render_json_report, render_markdown_report

__all__ = ["EXIT_PASS", "EXIT_GATE_FAIL", "EXIT_IO_ERROR", "main"]

EXIT_PASS = 0
EXIT_GATE_FAIL = 2
EXIT_IO_ERROR = 1

_FORMATS = ("json", "markdown")


def _finite_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be finite: {text!r}")
    return value


def _non_negative_float(text: str) -> float:
    value = _finite_float(text)
    if value < 0.0:
        raise argparse.ArgumentTypeError(f"must be >= 0: {text!r}")
    return value


def _positive_float(text: str) -> float:
    value = _finite_float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0: {text!r}")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1: {text!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m subnet_replay.swarm_eval.cli",
        description="Evaluate a swarm trace JSONL file and report the release gate.",
    )
    parser.add_argument("--input", required=True, metavar="PATH",
                        help="JSONL trace file to evaluate")
    parser.add_argument("--format", choices=_FORMATS, default="json",
                        help="report format (default: json)")
    parser.add_argument("--strict", action="store_true",
                        help="also fail on quarantined lines, late events and any anomaly")
    parser.add_argument("--allowed-lateness", type=_non_negative_float, default=0.0,
                        metavar="SECONDS", help="allowed lateness in seconds (default: 0.0)")
    parser.add_argument("--latency-spike", type=_positive_float, default=300.0,
                        metavar="SECONDS", help="latency spike threshold (default: 300.0)")
    parser.add_argument("--min-lease-ttl", type=_positive_float, default=120.0,
                        metavar="SECONDS", help="minimum lease TTL (default: 120.0)")
    parser.add_argument("--streak-threshold", type=_positive_int, default=3,
                        metavar="N", help="no-delivery streak threshold (default: 3)")
    parser.add_argument("--output", metavar="PATH",
                        help="write the report to PATH instead of stdout")
    return parser


def _check_argv(argv: object) -> list[str] | None:
    if argv is None:
        return None
    if not isinstance(argv, (list, tuple)) or not all(isinstance(a, str) for a in argv):
        raise TypeError("argv must be None or a list of strings")
    return list(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the swarm evaluation CLI and return the process exit code."""
    args_list = _check_argv(argv)
    parser = _build_parser()
    try:
        args = parser.parse_args(args_list)
    except SystemExit as exc:
        # --help exits 0; usage errors are mapped to the I/O/usage code 1.
        return EXIT_PASS if exc.code == 0 else EXIT_IO_ERROR

    try:
        text = Path(args.input).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"error: cannot read input {args.input!r}: {exc}", file=sys.stderr)
        return EXIT_IO_ERROR

    config = PipelineConfig(
        allowed_lateness_s=args.allowed_lateness,
        latency_spike_s=args.latency_spike,
        min_lease_ttl_s=args.min_lease_ttl,
        no_delivery_streak_threshold=args.streak_threshold,
        strict=args.strict,
    )
    report = run_swarm_eval(text, config)

    if args.format == "markdown":
        rendered = render_markdown_report(report)
    else:
        rendered = render_json_report(report) + "\n"

    if args.output is not None:
        try:
            Path(args.output).write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write output {args.output!r}: {exc}", file=sys.stderr)
            return EXIT_IO_ERROR
    else:
        sys.stdout.write(rendered)

    return EXIT_PASS if report.gate_passed else EXIT_GATE_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
