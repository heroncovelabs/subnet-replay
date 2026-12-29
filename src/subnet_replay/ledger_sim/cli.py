"""Stdlib-only command line interface for the ledger simulator database.

Usage: ``python -m subnet_replay.ledger_sim.cli <subcommand> ...``

Subcommands
-----------
``init --db PATH``
    Create the escrow, ledger and idempotency tables.
``replay-script --db PATH --script JSONL``
    Execute one escrow action per JSONL line (see :data:`ACTIONS`).
``reconcile --db PATH [--now FLOAT]``
    Refund expired leases, enqueue missing webhooks and audit the ledger.
``export-report --db PATH --format json|markdown [--out PATH]``
    Render the read-only audit bundle.
``verify-invariants --db PATH``
    Check ledger conservation, the journal hash chain and every escrow hold.

Exit codes: 0 when clean, 2 when ``reconcile`` or ``verify-invariants`` finds
an invariant or chain violation, 1 on a missing file, usage or I/O error.

A script line is a JSON object with an ``action`` key, the action's fields,
and optionally ``now_s`` (pins the clock from that line on; the wall clock is
used until then) and ``idempotency_key`` (defaults to one derived from the
line number and contents, so re-running a script is a no-op). Every action
commits on its own; replay stops at the first rejected line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .audit_exporter import build_audit_bundle, render_audit_json, render_audit_markdown
from .escrow_service import EscrowService
from .reconciler import reconcile_database

__all__ = ["ACTIONS", "main"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_VIOLATION = 2

PROG = "python -m subnet_replay.ledger_sim.cli"

_CONTROL_FIELDS = frozenset({"action", "now_s", "idempotency_key"})

# Plain decimal literal; float() alone would also accept whitespace and "1_0".
_DECIMAL_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")

# action -> (required fields, optional fields, call(service, fields, idempotency_key))
ACTIONS: dict[str, tuple[frozenset[str], frozenset[str], Callable[..., Any]]] = {
    "credit": (
        frozenset({"account", "amount_micros"}),
        frozenset(),
        lambda svc, f, key: svc.credit_account(f["account"], f["amount_micros"], key),
    ),
    "fund": (
        frozenset({"escrow_id", "buyer_account", "amount_micros"}),
        frozenset(),
        lambda svc, f, key: svc.create_and_fund(
            f["escrow_id"], f["buyer_account"], f["amount_micros"], key
        ),
    ),
    "lease": (
        frozenset({"escrow_id", "miner_account", "lease_ttl_s"}),
        frozenset(),
        lambda svc, f, key: svc.lease(f["escrow_id"], f["miner_account"], f["lease_ttl_s"], key),
    ),
    "deliver": (
        frozenset({"escrow_id", "delivery_ref"}),
        frozenset({"cost_micros", "cost_known"}),
        lambda svc, f, key: svc.deliver(
            f["escrow_id"],
            f["delivery_ref"],
            key,
            cost_micros=f.get("cost_micros"),
            cost_known=f.get("cost_known", False),
        ),
    ),
    "settle_paid": (
        frozenset({"escrow_id"}),
        frozenset(),
        lambda svc, f, key: svc.settle_paid(f["escrow_id"], key),
    ),
    "settle_refund": (
        frozenset({"escrow_id"}),
        frozenset({"reason"}),
        lambda svc, f, key: svc.settle_refund(f["escrow_id"], key, reason=f.get("reason", "")),
    ),
    "dispute": (
        frozenset({"escrow_id"}),
        frozenset({"reason"}),
        lambda svc, f, key: svc.open_dispute(f["escrow_id"], key, reason=f.get("reason", "")),
    ),
    "resolve": (
        frozenset({"escrow_id", "decision"}),
        frozenset(),
        lambda svc, f, key: svc.resolve_dispute(f["escrow_id"], f["decision"], key),
    ),
}


class CliError(Exception):
    """A user-facing failure reported on stderr with exit code 1."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise CliError(f"{self.prog}: {message}")


class _ReplayClock:
    """Wall clock until a script line pins the time with ``now_s``."""

    def __init__(self) -> None:
        self.pinned_s: float | None = None

    def now(self) -> float:
        return time.time() if self.pinned_s is None else self.pinned_s


def _finite_float(text: str) -> float:
    if not _DECIMAL_RE.fullmatch(text):
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be finite: {text!r}")
    return value


def _require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise CliError(f"{what} not found: {path}")
    return path


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _parse_line(text: str, lineno: int) -> dict[str, Any]:
    def reject_constant(name: str) -> None:
        raise ValueError(f"non-finite number {name}")

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    if not text.strip():
        raise CliError(f"line {lineno}: empty line")
    try:
        item = json.loads(text, parse_constant=reject_constant, object_pairs_hook=no_duplicates)
    except ValueError as exc:
        raise CliError(f"line {lineno}: invalid JSON: {exc}") from None
    if not isinstance(item, dict):
        raise CliError(f"line {lineno}: expected a JSON object")
    return item


def _run_line(service: EscrowService, clock: _ReplayClock, item: dict[str, Any], lineno: int) -> None:
    action = item.get("action")
    if not isinstance(action, str) or action not in ACTIONS:
        raise CliError(f"line {lineno}: unknown action {action!r}")
    required, optional, call = ACTIONS[action]
    fields = {k: v for k, v in item.items() if k not in _CONTROL_FIELDS}
    missing = sorted(required - fields.keys())
    unexpected = sorted(fields.keys() - required - optional)
    if missing:
        raise CliError(f"line {lineno}: {action} is missing {', '.join(missing)}")
    if unexpected:
        raise CliError(f"line {lineno}: {action} does not accept {', '.join(unexpected)}")

    if "now_s" in item:
        now_s = item["now_s"]
        if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s):
            raise CliError(f"line {lineno}: now_s must be a finite number, got {now_s!r}")
        clock.pinned_s = float(now_s)
    key = item.get(
        "idempotency_key",
        f"replay:{lineno}:{hashlib.sha256(_dump(item).encode('utf-8')).hexdigest()[:16]}",
    )
    try:
        call(service, fields, key)
    except (TypeError, ValueError) as exc:
        raise CliError(f"line {lineno}: {action} rejected: {exc}") from None


def _cmd_init(args: argparse.Namespace) -> int:
    EscrowService(args.db).close()
    print(f"initialized {args.db}")
    return EXIT_OK


def _cmd_replay_script(args: argparse.Namespace) -> int:
    _require_file(args.db, "database")
    text = _require_file(args.script, "script").read_text(encoding="utf-8")
    items = [_parse_line(line, lineno) for lineno, line in enumerate(text.splitlines(), 1)]
    clock = _ReplayClock()
    service = EscrowService(args.db, clock=clock)
    try:
        for lineno, item in enumerate(items, 1):
            _run_line(service, clock, item, lineno)
    finally:
        service.close()
    print(f"replayed {len(items)} actions")
    return EXIT_OK


def _cmd_reconcile(args: argparse.Namespace) -> int:
    _require_file(args.db, "database")
    now_s = time.time() if args.now is None else args.now
    report = reconcile_database(args.db, now_s=now_s)
    print(_dump({
        "expired_leases_refunded": list(report.expired_leases_refunded),
        "webhooks_enqueued": list(report.webhooks_enqueued),
        "invariants_ok": report.invariants_ok,
        "violations": list(report.violations),
    }))
    return EXIT_OK if report.invariants_ok else EXIT_VIOLATION


def _cmd_export_report(args: argparse.Namespace) -> int:
    _require_file(args.db, "database")
    bundle = build_audit_bundle(args.db, now_s=time.time())
    render = render_audit_json if args.format == "json" else render_audit_markdown
    rendered = render(bundle)
    if args.out is None:
        print(rendered)
    else:
        args.out.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")
    return EXIT_OK


def _cmd_verify_invariants(args: argparse.Namespace) -> int:
    _require_file(args.db, "database")
    service = EscrowService(args.db)
    try:
        ok, problems = service.verify_invariants()
    finally:
        service.close()
    if ok:
        print("invariants ok")
        return EXIT_OK
    for problem in problems:
        print(f"violation: {problem}", file=sys.stderr)
    return EXIT_VIOLATION


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(prog=PROG, description="Ledger simulator database tools.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_ArgumentParser)

    def add(name: str, handler: Callable[[argparse.Namespace], int], help_text: str):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
        cmd.set_defaults(handler=handler)
        return cmd

    add("init", _cmd_init, "create the database schema")
    replay = add("replay-script", _cmd_replay_script, "execute JSONL escrow actions")
    replay.add_argument("--script", type=Path, required=True, help="JSONL action script")
    reconcile = add("reconcile", _cmd_reconcile, "repair expired leases and audit")
    reconcile.add_argument("--now", type=_finite_float, help="reconcile time in epoch seconds")
    export = add("export-report", _cmd_export_report, "render the audit report")
    export.add_argument("--format", choices=("json", "markdown"), required=True)
    export.add_argument("--out", type=Path, help="write the report here instead of stdout")
    add("verify-invariants", _cmd_verify_invariants, "check ledger and escrow invariants")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code; never raises for bad input."""
    try:
        args = _build_parser().parse_args(argv)
        return args.handler(args)
    except SystemExit as exc:  # --help
        return exc.code if isinstance(exc.code, int) else EXIT_OK
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
