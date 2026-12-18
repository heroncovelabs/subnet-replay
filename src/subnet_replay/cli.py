"""Deterministic, stdlib-only command line interface for subnet-replay.

Subcommands
-----------
``inspect``
    Summarize a JSON/JSONL trace file (call counts, latency, cost, errors).
``replay``
    Replay recorded steps offline against a JSON/JSONL request list.
``export-otlp``
    Render a trace file as an OTLP/JSON ``ExportTraceServiceRequest``.

All output is deterministic: JSON is emitted with sorted keys and compact
separators, and no timestamps or random identifiers are ever generated.
Invalid input never raises a traceback out of :func:`main`; it is reported on
stderr and turned into a non-zero exit code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .otlp import export_otlp_json, summarize_workflow
from .replayer import OfflineTraceReplayer, ReplayMissError
from .trace import TraceRecord

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

PROG = "subnet-replay"

_RECORD_FIELDS = ("subnet_uid", "operation", "request_digest", "status_code", "latency_ms", "cost_usd")


class CliError(Exception):
    """A user-facing failure that maps to a non-zero exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_ERROR) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise CliError(f"cannot read {path!r}: {exc.strerror or exc}") from None
    except UnicodeDecodeError as exc:
        raise CliError(f"cannot decode {path!r} as UTF-8: {exc.reason}") from None


def _parse_json_document(text: str, source: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CliError(f"invalid JSON in {source!r}: {exc.msg} (line {exc.lineno} column {exc.colno})") from None


def load_json_or_jsonl(path: str) -> list[Any]:
    """Load a JSON array document or a JSONL file (one JSON value per line).

    Blank lines are ignored. A file whose first non-blank character is ``[`` is
    parsed as a single JSON array; anything else is parsed line by line.
    """
    text = _read_text(path)
    stripped = text.lstrip()
    if not stripped:
        return []
    if stripped.startswith("["):
        document = _parse_json_document(text, path)
        if not isinstance(document, list):
            raise CliError(f"{path!r} must contain a JSON array")
        return document

    items: list[Any] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise CliError(f"invalid JSONL in {path!r} at line {lineno}: {exc.msg}") from None
    return items


def load_records(path: str) -> list[TraceRecord]:
    """Load trace records, validating each one through the OTLP validator."""
    items = load_json_or_jsonl(path)
    records: list[TraceRecord] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise CliError(f"record {index} in {path!r}: expected a JSON object")
        missing = [name for name in _RECORD_FIELDS if name not in item]
        if missing:
            raise CliError(f"record {index} in {path!r}: missing fields {missing}")
        row = {name: item[name] for name in _RECORD_FIELDS}
        try:
            # summarize_workflow validates and normalizes a single record.
            summarize_workflow([row])
        except (TypeError, ValueError) as exc:
            raise CliError(f"record {index} in {path!r}: {exc}") from None
        records.append(TraceRecord(**row))
    return records


def load_steps(path: str) -> list[Mapping[str, Any]]:
    """Load recorded replay steps (``subnet_uid``/``operation``/``payload``/``response``)."""
    items = load_json_or_jsonl(path)
    steps: list[Mapping[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise CliError(f"step {index} in {path!r}: expected a JSON object")
        missing = sorted({"subnet_uid", "operation", "payload", "response"} - item.keys())
        if missing:
            raise CliError(f"step {index} in {path!r}: missing fields {missing}")
        steps.append(item)
    return steps


def load_requests(path: str) -> list[Mapping[str, Any]]:
    """Load replay requests (``subnet_uid``/``operation``/``payload``)."""
    items = load_json_or_jsonl(path)
    requests: list[Mapping[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise CliError(f"request {index} in {path!r}: expected a JSON object")
        missing = sorted({"subnet_uid", "operation", "payload"} - item.keys())
        if missing:
            raise CliError(f"request {index} in {path!r}: missing fields {missing}")
        requests.append(item)
    return requests


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _summary_payload(records: Sequence[TraceRecord]) -> dict[str, Any]:
    summary = summarize_workflow(records)
    return {
        "call_count": summary.call_count,
        "total_latency_ms": summary.total_latency_ms,
        "total_cost_usd": summary.total_cost_usd,
        "error_count": summary.error_count,
        "by_subnet": [
            {
                "subnet_uid": sub.subnet_uid,
                "call_count": sub.call_count,
                "total_latency_ms": sub.total_latency_ms,
                "total_cost_usd": sub.total_cost_usd,
                "error_count": sub.error_count,
            }
            for sub in summary.by_subnet.values()
        ],
    }


def _render_summary_text(payload: Mapping[str, Any]) -> str:
    lines = [
        f"calls: {payload['call_count']}",
        f"errors: {payload['error_count']}",
        f"total_latency_ms: {payload['total_latency_ms']}",
        f"total_cost_usd: {payload['total_cost_usd']}",
    ]
    for sub in payload["by_subnet"]:
        lines.append(
            "subnet {uid}: calls={calls} errors={errors} latency_ms={latency} cost_usd={cost}".format(
                uid=sub["subnet_uid"],
                calls=sub["call_count"],
                errors=sub["error_count"],
                latency=sub["total_latency_ms"],
                cost=sub["total_cost_usd"],
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> int:
    records = load_records(args.trace)
    payload = _summary_payload(records)
    if args.json:
        _emit(_dumps(payload))
    else:
        _emit(_render_summary_text(payload))
    return EXIT_OK


def cmd_replay(args: argparse.Namespace) -> int:
    steps = load_steps(args.trace)
    requests = load_requests(args.requests)
    try:
        replayer = OfflineTraceReplayer(steps)
    except (TypeError, ValueError) as exc:
        raise CliError(f"invalid trace {args.trace!r}: {exc}") from None

    results: list[dict[str, Any]] = []
    misses = 0
    for index, request in enumerate(requests):
        subnet_uid = request["subnet_uid"]
        operation = request["operation"]
        payload = request["payload"]
        try:
            response = replayer.replay(subnet_uid, operation, payload)
        except ReplayMissError as exc:
            misses += 1
            results.append({"index": index, "hit": False, "error": str(exc)})
            continue
        except (TypeError, ValueError) as exc:
            raise CliError(f"request {index} in {args.requests!r}: {exc}") from None
        results.append({"index": index, "hit": True, "response": response})

    hits = len(results) - misses
    report = {"hits": hits, "misses": misses, "total": len(results), "results": results}

    if args.json:
        _emit(_dumps(report))
    else:
        for result in results:
            if result["hit"]:
                _emit(f"[{result['index']}] hit {_dumps(result['response'])}")
            else:
                _emit(f"[{result['index']}] miss {result['error']}")
        _emit(f"hits: {hits} misses: {misses} total: {len(results)}")

    if misses and not args.allow_miss:
        return EXIT_ERROR
    return EXIT_OK


def cmd_export_otlp(args: argparse.Namespace) -> int:
    records = load_records(args.trace)
    try:
        document = export_otlp_json(args.workflow_id, records)
    except (TypeError, ValueError) as exc:
        raise CliError(f"cannot export {args.trace!r}: {exc}") from None
    if args.output and args.output != "-":
        try:
            Path(args.output).write_text(document + "\n", encoding="utf-8")
        except OSError as exc:
            raise CliError(f"cannot write {args.output!r}: {exc.strerror or exc}") from None
    else:
        _emit(document)
    return EXIT_OK


# ---------------------------------------------------------------------------
# Argument parsing / entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Deterministic offline inspection, replay and OTLP export of subnet traces.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{inspect,replay,export-otlp}")

    inspect_parser = subparsers.add_parser("inspect", help="summarize a JSON/JSONL trace file")
    inspect_parser.add_argument("trace", help="trace file (JSON array or JSONL); '-' for stdin")
    inspect_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    inspect_parser.set_defaults(handler=cmd_inspect)

    replay_parser = subparsers.add_parser("replay", help="replay recorded steps offline")
    replay_parser.add_argument("trace", help="recorded steps file (JSON array or JSONL)")
    replay_parser.add_argument("--requests", required=True, help="requests file (JSON array or JSONL)")
    replay_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    replay_parser.add_argument(
        "--allow-miss",
        action="store_true",
        help="exit 0 even when some requests have no recorded step",
    )
    replay_parser.set_defaults(handler=cmd_replay)

    export_parser = subparsers.add_parser("export-otlp", help="export a trace file as OTLP/JSON")
    export_parser.add_argument("trace", help="trace file (JSON array or JSONL)")
    export_parser.add_argument("--workflow-id", required=True, help="workflow identifier for span ids")
    export_parser.add_argument("-o", "--output", help="write to this file instead of stdout")
    export_parser.add_argument("--json", action="store_true", help="accepted for symmetry; output is JSON")
    export_parser.set_defaults(handler=cmd_export_otlp)

    return parser


def _emit(text: str) -> None:
    sys.stdout.write(text + "\n")


def _fail(message: str) -> None:
    sys.stderr.write(f"{PROG}: error: {message}\n")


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
        _fail("a subcommand is required (inspect, replay, export-otlp)")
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
