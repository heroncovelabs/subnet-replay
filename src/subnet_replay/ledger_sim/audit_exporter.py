"""Deterministic JSON and Markdown audit report exporter enforcing Cost Honesty."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .clock_and_retry import ManualClock
from .escrow_service import EscrowService
from .metrics_rollup import compute_metrics
from .money import Money
from .webhook_queue import WebhookQueue


def _format_micros_usd(micros: int) -> str:
    return f"${Money(micros=micros).to_usd_str()}"


def build_audit_bundle(db_path: str | Path, *, now_s: float) -> dict[str, Any]:
    """Build a complete, read-only audit snapshot of the ledger database."""
    clock = ManualClock(start_s=float(now_s))
    with EscrowService(db_path, clock=clock) as service:
        chain_ok, chain_error = service.ledger.verify_chain()
        invariants_ok, violations = service.verify_invariants()
        escrows = service.list_escrows()
        metrics = compute_metrics(escrows)
        balances = service.all_balances()
        entries = service.ledger.list_entries()

        outbox_row = service.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'webhook_outbox'"
        ).fetchone()
        webhook_summary: dict[str, int] | None = None
        if outbox_row is not None:
            queue = WebhookQueue(service.connection, secret="")
            events = queue.list_events()
            webhook_summary = {
                "total": len(events),
                "pending": sum(1 for e in events if e.status == "pending"),
                "delivered": sum(1 for e in events if e.status == "delivered"),
                "dead_letter": sum(1 for e in events if e.status == "dead_letter"),
            }

        return {
            "generated_at_s": float(now_s),
            "db_path": str(db_path),
            "invariants_ok": invariants_ok,
            "violations": list(violations),
            "chain_ok": chain_ok,
            "chain_error": chain_error,
            "entry_count": len(entries),
            "last_entry_hash": entries[-1].entry_hash if entries else None,
            "metrics": metrics.to_dict(),
            "balances": balances,
            "escrows": [e.to_dict() for e in escrows],
            "webhook_summary": webhook_summary,
        }


def render_audit_json(bundle: dict[str, Any]) -> str:
    """Render an audit bundle as canonical sorted-key JSON."""
    return json.dumps(bundle, sort_keys=True, indent=2, ensure_ascii=False)


def render_audit_markdown(bundle: dict[str, Any]) -> str:
    """Render an audit bundle as Markdown, never fabricating $0.00 for unknown costs."""
    metrics = bundle["metrics"]
    invariants_status = "PASS" if bundle["invariants_ok"] else "FAIL"
    chain_status = "PASS" if bundle["chain_ok"] else "FAIL"

    unknown_cost_count = int(metrics["unknown_cost_count"])
    total_cost_micros = metrics["total_cost_micros"]
    avg_cost = metrics["avg_cost_per_paid_usd"]
    acceptance_rate = metrics["acceptance_rate"]

    if unknown_cost_count > 0 or total_cost_micros is None:
        total_cost_str = "unknown (N/A)"
    else:
        total_cost_str = _format_micros_usd(int(total_cost_micros))

    if unknown_cost_count > 0:
        avg_cost_str = "unknown (N/A)"
    elif avg_cost is None:
        avg_cost_str = "N/A"
    else:
        avg_cost_str = f"${float(avg_cost):.6f}"

    acceptance_str = (
        "N/A" if acceptance_rate is None else f"{float(acceptance_rate) * 100.0:.2f}%"
    )

    lines: list[str] = [
        "# Ledger Simulation Audit Report",
        "",
        f"- **Generated At:** `{bundle['generated_at_s']}`",
        f"- **Database:** `{bundle['db_path']}`",
        f"- **Invariants:** `{invariants_status}`",
        f"- **Journal Hash Chain:** `{chain_status}` (`{bundle['entry_count']}` entries)",
    ]

    if bundle.get("violations"):
        lines.append("")
        lines.append("## Invariant Violations")
        lines.append("")
        for violation in bundle["violations"]:
            lines.append(f"- {violation}")

    lines.extend(
        [
            "",
            "## Metrics Summary",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total Escrows | {metrics['total_escrows']} |",
            f"| Paid Escrows | {metrics['paid_count']} |",
            f"| Refunded Escrows | {metrics['refunded_count']} |",
            f"| Disputed Escrows | {metrics['disputed_count']} |",
            f"| Active Escrows | {metrics['active_count']} |",
            f"| Settled Paid Volume | {_format_micros_usd(int(metrics['settled_paid_micros']))} |",
            f"| Refunded Volume | {_format_micros_usd(int(metrics['refunded_micros']))} |",
            f"| Known Cost Count | {metrics['known_cost_count']} |",
            f"| Unknown Cost Count | {unknown_cost_count} |",
            f"| Total Settled Cost | {total_cost_str} |",
            f"| Avg Cost per Paid Escrow | {avg_cost_str} |",
            f"| Acceptance Rate | {acceptance_str} |",
        ]
    )

    lines.extend(["", "## Account Balances", ""])
    balances: dict[str, int] = bundle.get("balances", {})
    if balances:
        lines.append("| Account | Balance (USD) | Balance (micros) |")
        lines.append("| --- | --- | --- |")
        for account in sorted(balances):
            bal = int(balances[account])
            lines.append(f"| `{account}` | {_format_micros_usd(bal)} | {bal} |")
    else:
        lines.append("_No ledger entries recorded._")

    lines.extend(["", "## Escrows", ""])
    escrows: list[dict[str, Any]] = bundle.get("escrows", [])
    if escrows:
        lines.append("| Escrow ID | State | Amount | Settled Cost |")
        lines.append("| --- | --- | --- | --- |")
        for escrow in escrows:
            amount_str = _format_micros_usd(int(escrow["amount_micros"]))
            if escrow["cost_known"] and escrow["settled_cost_micros"] is not None:
                cost_str = _format_micros_usd(int(escrow["settled_cost_micros"]))
            elif escrow["state"] in ("settled_paid", "resolved_paid"):
                cost_str = "unknown"
            else:
                cost_str = "N/A"
            lines.append(
                f"| `{escrow['escrow_id']}` | `{escrow['state']}` | {amount_str} | {cost_str} |"
            )
    else:
        lines.append("_No escrows recorded._")

    return "\n".join(lines) + "\n"
