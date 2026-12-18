"""Second-generation, stdlib-only command line interface for subnet-replay.

Subcommands
-----------
``demo``
    Diff a built-in baseline/candidate pair; optionally write both as JSONL.
``diff``
    Compare two span files (``trace_id``/``span_id`` keyed) and report findings.
``slo``
    Evaluate success-rate and p95 latency objectives over a trace file.
``timeline-html``
    Render a trace file as a self-contained static HTML waterfall.
``junit``
    Render a span diff as JUnit XML for CI dashboards.

Input files are JSON arrays or JSONL (``-`` reads stdin). All output is
deterministic, and invalid input is reported on stderr as a non-zero exit code
rather than a traceback.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cli import EXIT_ERROR, EXIT_OK, EXIT_USAGE, CliError, load_json_or_jsonl
from .diff import diff_trace_runs, summarize_diff
from .export_junit import render_replay_junit_xml
from .html_timeline import render_trace_timeline_html
from .slo import evaluate_slo_budget

PROG = "subnet-replay-v2"

COMMANDS = ("demo", "diff", "slo", "timeline-html", "junit")

DEMO_BASELINE: tuple[Mapping[str, Any], ...] = (
    {"trace_id": "t1", "span_id": "s1", "subnet_uid": 1, "operation": "chat",
     "status_code": 200, "latency_ms": 40.0, "output": {"text": "hello"}},
    {"trace_id": "t1", "span_id": "s2", "subnet_uid": 76, "operation": "quote",
     "status_code": 200, "latency_ms": 20.0, "output": {"price": 1.5}},
    {"trace_id": "t1", "span_id": "s3", "subnet_uid": 76, "operation": "fill",
     "status_code": 200, "latency_ms": 10.0, "output": {"filled": True}},
)
DEMO_CANDIDATE: tuple[Mapping[str, Any], ...] = (
    {"trace_id": "t1", "span_id": "s1", "subnet_uid": 1, "operation": "chat",
     "status_code": 200, "latency_ms": 42.0, "output": {"text": "hello"}},
    {"trace_id": "t1", "span_id": "s2", "subnet_uid": 76, "operation": "quote",
     "status_code": 200, "latency_ms": 35.0, "output": {"price": "1.5"}},
    {"trace_id": "t1", "span_id": "s4", "subnet_uid": 76, "operation": "settle",
     "status_code": 503, "latency_ms": 5.0, "output": None},
)


# ---------------------------------------------------------------------------
# Input / output helpers
# ---------------------------------------------------------------------------


def load_objects(path: str, label: str) -> list[Mapping[str, Any]]:
    """Load a JSON array or JSONL file whose items must all be JSON objects."""
    items = load_json_or_jsonl(path)
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise CliError(f"{label} {index} in {path!r}: expected a JSON object")
    return items


def _require_fields(records: Sequence[Mapping[str, Any]], fields: Sequence[str], path: str) -> None:
    for index, record in enumerate(records):
        missing = [name for name in fields if name not in record]
        if missing:
            raise CliError(f"record {index} in {path!r}: missing fields {missing}")


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _emit(text: str) -> None:
    sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _write_or_emit(text: str, output: str | None) -> None:
    if output and output != "-":
        try:
            Path(output).write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        except OSError as exc:
            raise CliError(f"cannot write {output!r}: {exc.strerror or exc}") from None
    else:
        _emit(text)


def _fail(message: str) -> None:
    sys.stderr.write(f"{PROG}: error: {message}\n")


def _diff_files(baseline_path: str, candidate_path: str, threshold_pct: float) -> dict[str, Any]:
    baseline = load_objects(baseline_path, "record")
    candidate = load_objects(candidate_path, "record")
    try:
        return diff_trace_runs(baseline, candidate, latency_regression_pct=threshold_pct)
    except (TypeError, ValueError) as exc:
        raise CliError(str(exc)) from None


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_demo(args: argparse.Namespace) -> int:
    if args.output_dir:
        directory = Path(args.output_dir)
        for name, records in (("baseline.jsonl", DEMO_BASELINE), ("candidate.jsonl", DEMO_CANDIDATE)):
            text = "".join(_dumps(record) + "\n" for record in records)
            target = directory / name
            try:
                target.write_text(text, encoding="utf-8")
            except OSError as exc:
                raise CliError(f"cannot write {str(target)!r}: {exc.strerror or exc}") from None
    report = diff_trace_runs(DEMO_BASELINE, DEMO_CANDIDATE)
    _emit(_dumps(report) if args.json else summarize_diff(report))
    return EXIT_OK


def cmd_diff(args: argparse.Namespace) -> int:
    report = _diff_files(args.baseline, args.candidate, args.threshold_pct)
    _emit(_dumps(report) if args.json else summarize_diff(report))
    return EXIT_OK if report["ok"] or args.allow_findings else EXIT_ERROR


def cmd_slo(args: argparse.Namespace) -> int:
    records = load_objects(args.trace, "record")
    _require_fields(records, ("status_code", "latency_ms"), args.trace)
    try:
        result = evaluate_slo_budget(
            records, target_success_rate=args.target, p95_limit_ms=args.p95_limit_ms
        )
    except (TypeError, ValueError) as exc:
        raise CliError(f"cannot evaluate {args.trace!r}: {exc}") from None
    if args.json:
        _emit(_dumps(result))
    else:
        _emit(
            "status: {status}\n"
            "records: {count} successes: {successes} failures: {failures}\n"
            "success_rate: {success_rate:.4f} target: {target_success_rate}\n"
            "burn_rate: {burn_rate:.4f}\n"
            "p95_ms: {p95_ms} limit: {p95_limit_ms}".format(**result)
        )
    return EXIT_OK if result["status"] == "pass" else EXIT_ERROR


def cmd_timeline_html(args: argparse.Namespace) -> int:
    records = load_objects(args.trace, "record")
    try:
        document = render_trace_timeline_html(records, title=args.title)
    except (TypeError, ValueError) as exc:
        raise CliError(f"cannot render {args.trace!r}: {exc}") from None
    _write_or_emit(document, args.output)
    return EXIT_OK


def cmd_junit(args: argparse.Namespace) -> int:
    report = _diff_files(args.baseline, args.candidate, args.threshold_pct)
    _write_or_emit(render_replay_junit_xml(report, suite_name=args.suite_name), args.output)
    return EXIT_OK


# ---------------------------------------------------------------------------
# Argument parsing / entrypoint
# ---------------------------------------------------------------------------


def _add_diff_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("baseline", help="baseline spans (JSON array or JSONL); '-' for stdin")
    parser.add_argument("candidate", help="candidate spans (JSON array or JSONL)")
    parser.add_argument(
        "--threshold-pct",
        type=float,
        default=25.0,
        help="latency increase (percent) reported as a regression (default: 25)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Deterministic offline diffing, SLO checks, HTML timelines and JUnit export.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{" + ",".join(COMMANDS) + "}")

    demo_parser = subparsers.add_parser("demo", help="diff a built-in baseline/candidate pair")
    demo_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    demo_parser.add_argument(
        "--output-dir", help="also write baseline.jsonl and candidate.jsonl into this directory"
    )
    demo_parser.set_defaults(handler=cmd_demo)

    diff_parser = subparsers.add_parser("diff", help="compare two span files")
    _add_diff_arguments(diff_parser)
    diff_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    diff_parser.add_argument(
        "--allow-findings", action="store_true", help="exit 0 even when differences are found"
    )
    diff_parser.set_defaults(handler=cmd_diff)

    slo_parser = subparsers.add_parser("slo", help="evaluate success-rate and p95 latency objectives")
    slo_parser.add_argument("trace", help="trace file with status_code/latency_ms per record")
    slo_parser.add_argument("--target", type=float, default=0.99, help="target success rate (default: 0.99)")
    slo_parser.add_argument("--p95-limit-ms", type=float, default=500.0, help="p95 latency limit (default: 500)")
    slo_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    slo_parser.set_defaults(handler=cmd_slo)

    timeline_parser = subparsers.add_parser("timeline-html", help="render a static HTML waterfall")
    timeline_parser.add_argument("trace", help="trace file with latency_ms per record")
    timeline_parser.add_argument("--title", default="Subnet Replay Timeline", help="page title")
    timeline_parser.add_argument("-o", "--output", help="write to this file instead of stdout")
    timeline_parser.set_defaults(handler=cmd_timeline_html)

    junit_parser = subparsers.add_parser("junit", help="render a span diff as JUnit XML")
    _add_diff_arguments(junit_parser)
    junit_parser.add_argument("--suite-name", default="subnet-replay", help="JUnit test suite name")
    junit_parser.add_argument("-o", "--output", help="write to this file instead of stdout")
    junit_parser.set_defaults(handler=cmd_junit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code (never raises for bad input)."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # argparse already printed usage/help
        code = exc.code
        return code if isinstance(code, int) else EXIT_USAGE

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_usage(sys.stderr)
        _fail(f"a subcommand is required ({', '.join(COMMANDS)})")
        return EXIT_USAGE

    try:
        return handler(args)
    except CliError as exc:
        _fail(str(exc))
        return exc.exit_code
    except (TypeError, ValueError) as exc:
        _fail(str(exc))
        return EXIT_ERROR
    except BrokenPipeError:  # pragma: no cover - depends on the consumer
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
