"""Command-line interface for ledger initialization, scripted replay, reconciliation, and audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from .audit_exporter import (
    build_audit_bundle,
    render_audit_json,
    render_audit_markdown,
)
from .clock_and_retry import ManualClock
from .escrow_service import EscrowService
from .reconciler import reconcile_database
from .webhook_queue import WebhookQueue


def _load_script_steps(script_path: Path) -> list[dict[str, Any]]:
    raw = script_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        steps: list[dict[str, Any]] = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"script line {idx} must be a JSON object")
            steps.append(item)
        return steps

    if isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise ValueError(f"script item {idx} must be a JSON object")
        return parsed
    if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
        return parsed["steps"]
    raise ValueError("script must be a JSON list, JSONL, or {'steps': [...]}")


def _cmd_init(args: argparse.Namespace) -> int:
    with EscrowService(args.db) as service:
        WebhookQueue(service.connection, secret=args.webhook_secret).init_schema()
    print(json.dumps({"status": "initialized", "db": str(args.db)}, sort_keys=True))
    return 0


def _cmd_replay_script(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"error: script file not found: {script_path}", file=sys.stderr)
        return 1

    try:
        steps = _load_script_steps(script_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: failed to load script: {exc}", file=sys.stderr)
        return 1

    clock = ManualClock(start_s=float(args.start_s))
    executed = 0
    try:
        with EscrowService(args.db, clock=clock) as service:
            for step in steps:
                action = step.get("action")
                if action == "credit":
                    service.credit_account(
                        account=step["account"],
                        amount_micros=step["amount_micros"],
                        memo=step.get("memo", "credit"),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "create_and_fund":
                    service.create_and_fund(
                        escrow_id=step["escrow_id"],
                        buyer_account=step["buyer_account"],
                        amount_micros=step["amount_micros"],
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "lease":
                    service.lease(
                        escrow_id=step["escrow_id"],
                        miner_account=step["miner_account"],
                        lease_ttl_s=step.get("lease_ttl_s", 300.0),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "deliver":
                    service.deliver(
                        escrow_id=step["escrow_id"],
                        delivery_ref=step["delivery_ref"],
                        miner_account=step.get("miner_account"),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "settle_paid":
                    service.settle_paid(
                        escrow_id=step["escrow_id"],
                        settled_cost_micros=step.get("settled_cost_micros"),
                        cost_known=step.get("cost_known"),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "settle_refund":
                    service.settle_refund(
                        escrow_id=step["escrow_id"],
                        reason=step.get("reason", "refund"),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "open_dispute":
                    service.open_dispute(
                        escrow_id=step["escrow_id"],
                        reason=step.get("reason", "dispute"),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "resolve_dispute":
                    service.resolve_dispute(
                        escrow_id=step["escrow_id"],
                        pay_miner=step["pay_miner"],
                        settled_cost_micros=step.get("settled_cost_micros"),
                        cost_known=step.get("cost_known"),
                        idempotency_key=step.get("idempotency_key"),
                    )
                elif action == "advance_clock":
                    clock.advance(step["seconds"])
                else:
                    raise ValueError(f"unknown script action: {action!r}")
                executed += 1
    except Exception as exc:  # noqa: BLE001
        print(f"error: replay failed at step {executed}: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "ok",
                "steps_executed": executed,
                "final_clock_s": clock.now(),
            },
            sort_keys=True,
        )
    )
    return 0


def _cmd_reconcile(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"error: database file not found: {db_path}", file=sys.stderr)
        return 1
    now_s = time.time() if args.now_s is None else float(args.now_s)
    report = reconcile_database(db_path, now_s=now_s)
    print(json.dumps(report.to_dict(), sort_keys=True, indent=2))
    return 0 if report.invariants_ok else 2


def _cmd_export_report(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"error: database file not found: {db_path}", file=sys.stderr)
        return 1
    now_s = time.time() if args.now_s is None else float(args.now_s)
    bundle = build_audit_bundle(db_path, now_s=now_s)
    if args.format == "markdown":
        rendered = render_audit_markdown(bundle)
    else:
        rendered = render_audit_json(bundle)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


def _cmd_verify_invariants(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"error: database file not found: {db_path}", file=sys.stderr)
        return 1
    with EscrowService(db_path) as service:
        ok, violations = service.verify_invariants()
    print(
        json.dumps(
            {"invariants_ok": ok, "violations": violations},
            sort_keys=True,
            indent=2,
        )
    )
    return 0 if ok else 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ledger-sim",
        description="Escrow & double-entry ledger simulator CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize ledger SQLite database")
    p_init.add_argument("--db", required=True, help="SQLite database path")
    p_init.add_argument(
        "--webhook-secret",
        default="test-secret",
        help="Webhook signing secret",
    )
    p_init.set_defaults(func=_cmd_init)

    p_replay = sub.add_parser(
        "replay-script", help="Replay a JSON/JSONL script against the ledger"
    )
    p_replay.add_argument("--db", required=True, help="SQLite database path")
    p_replay.add_argument("--script", required=True, help="Path to script JSON/JSONL")
    p_replay.add_argument(
        "--start-s",
        type=float,
        default=1_700_000_000.0,
        help="Initial simulated Unix timestamp",
    )
    p_replay.set_defaults(func=_cmd_replay_script)

    p_rec = sub.add_parser(
        "reconcile", help="Refund expired leases, recover webhooks, and verify invariants"
    )
    p_rec.add_argument("--db", required=True, help="SQLite database path")
    p_rec.add_argument(
        "--now-s",
        type=float,
        default=None,
        help="Simulated current Unix timestamp",
    )
    p_rec.set_defaults(func=_cmd_reconcile)

    p_exp = sub.add_parser(
        "export-report", help="Export JSON or Markdown audit report"
    )
    p_exp.add_argument("--db", required=True, help="SQLite database path")
    p_exp.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format",
    )
    p_exp.add_argument("--out", default=None, help="Optional output file path")
    p_exp.add_argument(
        "--now-s",
        type=float,
        default=None,
        help="Report timestamp in Unix seconds",
    )
    p_exp.set_defaults(func=_cmd_export_report)

    p_ver = sub.add_parser(
        "verify-invariants", help="Verify ledger hash chain and financial invariants"
    )
    p_ver.add_argument("--db", required=True, help="SQLite database path")
    p_ver.set_defaults(func=_cmd_verify_invariants)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint returning 0 on success, 2 on invariant violation, 1 on usage/file error."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code == 0:
            return 0
        return 1
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
