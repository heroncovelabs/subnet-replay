"""Command-line interface for the ledger simulator (stdlib only).

Run as ``python -m subnet_replay.ledger_sim.cli <command> ...``::

    init              --db PATH
    replay-script     --db PATH --script JSONL_PATH
    reconcile         --db PATH [--now FLOAT]
    export-report     --db PATH --format json|markdown [--out PATH]
    verify-invariants --db PATH

Each line of a replay script is one JSON object with an ``action`` key and the
arguments of the matching ``EscrowService`` call::

    credit         account, amount_micros
    fund           escrow_id, buyer_account, amount_micros
    lease          escrow_id, miner_account, lease_ttl_s
    deliver        escrow_id, delivery_ref [, cost_micros, cost_known]
    settle_paid    escrow_id
    settle_refund  escrow_id [, reason]
    dispute        escrow_id [, reason]
    resolve        escrow_id, decision ("paid" | "refunded")

Every action may also carry ``idempotency_key`` (defaults to one derived from
the line number and contents) and ``at`` (the simulated time in seconds for
this and later actions; defaults to the wall clock). Actions run in order and
each one commits on its own; the first failing line stops the replay.

Exit codes: 0 when clean, 2 when ``reconcile`` or ``verify-invariants`` finds
an invariant or hash-chain violation, 1 on a missing file, usage or I/O error.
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
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.metrics_rollup import compute_metrics
from subnet_replay.ledger_sim.reconciler import reconcile_database

__all__ = ["main"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_VIOLATION = 2

_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

# action -> (EscrowService method, required fields, optional keyword fields).
# Required fields are passed positionally, followed by the idempotency key.
_ACTIONS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "credit": ("credit_account", ("account", "amount_micros"), ()),
    "fund": ("create_and_fund", ("escrow_id", "buyer_account", "amount_micros"), ()),
    "lease": ("lease", ("escrow_id", "miner_account", "lease_ttl_s"), ()),
    "deliver": ("deliver", ("escrow_id", "delivery_ref"), ("cost_micros", "cost_known")),
    "settle_paid": ("settle_paid", ("escrow_id",), ()),
    "settle_refund": ("settle_refund", ("escrow_id",), ("reason",)),
    "dispute": ("open_dispute", ("escrow_id",), ("reason",)),
    "resolve": ("resolve_dispute", ("escrow_id", "decision"), ()),
}
_COMMON_FIELDS = frozenset({"action", "idempotency_key", "at"})


class CliError(Exception):
    """A usage, input or I/O problem that maps to exit code 1."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        raise CliError(message)


class _ScriptClock:
    """Clock whose time is set by the ``at`` field of replayed actions."""

    def __init__(self, start_s: float) -> None:
        self.now_s = start_s

    def now(self) -> float:
        return self.now_s


def _finite_float(text: str) -> float:
    if not _FLOAT_RE.fullmatch(text):
        raise argparse.ArgumentTypeError(f"not a decimal number: {text!r}")
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"not a finite number: {text!r}")
    return value


def _require_db(db: str) -> Path:
    path = Path(db)
    if not path.is_file():
        raise CliError(f"database not found: {db}")
    return path


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


# -- replay-script -------------------------------------------------------------


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite number {name} is not allowed")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _parse_action(line: str) -> dict[str, Any]:
    if not line.strip():
        raise ValueError("empty line")
    obj = json.loads(line, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    if not isinstance(obj, dict):
        raise ValueError("each line must be a JSON object")
    action = obj.get("action")
    if not isinstance(action, str) or action not in _ACTIONS:
        raise ValueError(f"unknown action {action!r}; expected one of {sorted(_ACTIONS)}")
    _, required, optional = _ACTIONS[action]
    missing = [name for name in required if name not in obj]
    if missing:
        raise ValueError(f"{action}: missing field(s) {missing}")
    unknown = sorted(set(obj) - _COMMON_FIELDS - set(required) - set(optional))
    if unknown:
        raise ValueError(f"{action}: unknown field(s) {unknown}")
    at = obj.get("at")
    if "at" in obj and (
        isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at)
    ):
        raise ValueError(f"at must be a finite number, got {at!r}")
    return obj


def _default_idempotency_key(line_no: int, obj: dict[str, Any]) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"replay:{line_no}:{digest[:32]}"


def _apply_action(svc: EscrowService, obj: dict[str, Any], key: str) -> None:
    method, required, optional = _ACTIONS[obj["action"]]
    positional = [obj[name] for name in required]
    keywords = {name: obj[name] for name in optional if name in obj}
    getattr(svc, method)(*positional, key, **keywords)


def _cmd_init(args: argparse.Namespace) -> int:
    EscrowService(args.db).close()
    print(f"initialized {args.db}")
    return EXIT_OK


def _cmd_replay_script(args: argparse.Namespace) -> int:
    db = _require_db(args.db)
    script = Path(args.script)
    if not script.is_file():
        raise CliError(f"script not found: {args.script}")
    lines = script.read_text(encoding="utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()

    clock = _ScriptClock(time.time())
    with closing(EscrowService(db, clock=clock)) as svc:
        for line_no, line in enumerate(lines, start=1):
            try:
                obj = _parse_action(line)
                if "at" in obj:
                    clock.now_s = float(obj["at"])
                key = obj.get("idempotency_key", _default_idempotency_key(line_no, obj))
                _apply_action(svc, obj, key)
            except (ValueError, TypeError, KeyError) as exc:
                raise CliError(f"{args.script}:{line_no}: {exc}") from exc
    _print_json({"actions_applied": len(lines)})
    return EXIT_OK


# -- reconcile / verify-invariants ----------------------------------------------


def _cmd_reconcile(args: argparse.Namespace) -> int:
    db = _require_db(args.db)
    now_s = args.now if args.now is not None else time.time()
    report = reconcile_database(db, now_s=now_s)
    _print_json(asdict(report))
    return EXIT_OK if report.invariants_ok else EXIT_VIOLATION


def _cmd_verify_invariants(args: argparse.Namespace) -> int:
    db = _require_db(args.db)
    with closing(EscrowService(db)) as svc:
        ok, problems = svc.verify_invariants()
    _print_json({"ok": ok, "violations": problems})
    return EXIT_OK if ok else EXIT_VIOLATION


# -- export-report ---------------------------------------------------------------


def _build_report(db: Path) -> dict[str, Any]:
    with closing(EscrowService(db)) as svc:
        escrows = svc.list_escrows()
        ok, problems = svc.verify_invariants()
    with closing(sqlite3.connect(db)) as conn:
        balances = LedgerStore(conn).all_balances()
    return {
        "invariants": {"ok": ok, "violations": problems},
        "metrics": asdict(compute_metrics(escrows)),
        "balances_micros": balances,
        "escrows": [asdict(record) for record in escrows],
    }


def _md_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(_md_cell(cell) for cell in row) + " |" for row in rows]
    return lines


def _render_markdown(report: dict[str, Any]) -> str:
    invariants = report["invariants"]
    lines = ["# Ledger report", "", "## Invariants", ""]
    if invariants["ok"]:
        lines.append("All invariants hold.")
    else:
        lines += [f"- {_md_cell(problem)}" for problem in invariants["violations"]]
    lines += ["", "## Metrics", ""]
    lines += _md_table(("metric", "value"), list(report["metrics"].items()))
    lines += ["", "## Balances", ""]
    lines += _md_table(("account", "balance_micros"), list(report["balances_micros"].items()))
    lines += ["", "## Escrows", ""]
    columns = ("escrow_id", "state", "buyer_account", "miner_account", "amount_micros")
    lines += _md_table(
        columns, [[record[column] for column in columns] for record in report["escrows"]]
    )
    return "\n".join(lines) + "\n"


def _cmd_export_report(args: argparse.Namespace) -> int:
    report = _build_report(_require_db(args.db))
    if args.format == "json":
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    else:
        text = _render_markdown(report)
    if args.out is None:
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
    return EXIT_OK


# -- entry point -----------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="python -m subnet_replay.ledger_sim.cli",
        description="Ledger simulator: replay escrow scripts, reconcile and audit the ledger.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="create the database schema")
    init.set_defaults(handler=_cmd_init)

    replay = commands.add_parser("replay-script", help="apply JSONL escrow actions")
    replay.add_argument("--script", required=True, help="path to a JSONL action script")
    replay.set_defaults(handler=_cmd_replay_script)

    reconcile = commands.add_parser("reconcile", help="refund expired leases and audit")
    reconcile.add_argument(
        "--now", type=_finite_float, default=None, help="reconcile time in seconds"
    )
    reconcile.set_defaults(handler=_cmd_reconcile)

    export = commands.add_parser("export-report", help="write a ledger report")
    export.add_argument("--format", required=True, choices=("json", "markdown"))
    export.add_argument("--out", default=None, help="output path (default: stdout)")
    export.set_defaults(handler=_cmd_export_report)

    verify = commands.add_parser("verify-invariants", help="check ledger invariants")
    verify.set_defaults(handler=_cmd_verify_invariants)

    for command in (init, replay, reconcile, export, verify):
        command.add_argument("--db", required=True, help="path to the SQLite database")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        return args.handler(args)
    except SystemExit as exc:  # --help
        return EXIT_OK if exc.code in (None, 0) else EXIT_ERROR
    except (CliError, OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
