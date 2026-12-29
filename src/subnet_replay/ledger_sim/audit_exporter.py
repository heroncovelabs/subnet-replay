"""Audit bundle export for the ledger simulator database (stdlib only).

``build_audit_bundle`` opens the database read-only and gathers, straight from
SQLite, the account balances, the journal hash-chain verification and a
``MetricsSnapshot`` of the ``escrows`` table, plus an invariant audit
(conservation, hash chain, terminal escrows holding no funds).

The bundle renders to canonical JSON (``render_audit_json``) or to a Markdown
report (``render_audit_markdown``). Cost Honesty: an unknown cost is rendered
as ``unknown`` / ``N/A`` in Markdown, never as ``$0.00``.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from subnet_replay.ledger_sim.ledger_store import GENESIS_HASH, LedgerStore
from subnet_replay.ledger_sim.metrics_rollup import compute_metrics
from subnet_replay.ledger_sim.money import Money
from subnet_replay.ledger_sim.state_machine import TERMINAL_STATES

__all__ = ["build_audit_bundle", "render_audit_json", "render_audit_markdown"]

_UNKNOWN_COST = "unknown"
_NOT_APPLICABLE = "N/A"


def _read_escrows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT escrow_id, state, amount_micros, cost_known, settled_cost_micros"
        " FROM escrows ORDER BY escrow_id"
    ).fetchall()
    return [
        {
            "escrow_id": escrow_id,
            "state": state,
            "amount_micros": amount_micros,
            "cost_known": bool(cost_known),
            "settled_cost_micros": settled_cost_micros,
        }
        for escrow_id, state, amount_micros, cost_known, settled_cost_micros in rows
    ]


def _audit(
    balances: dict[str, int],
    chain_error: str | None,
    escrows: list[dict[str, Any]],
) -> list[str]:
    violations: list[str] = []
    total = sum(balances.values())
    if total != 0:
        violations.append(f"conservation: account balances sum to {total} micros, expected 0")
    if chain_error is not None:
        violations.append(f"hash_chain: {chain_error}")
    for escrow in escrows:
        if escrow["state"] not in TERMINAL_STATES:
            continue
        account = f"escrow:{escrow['escrow_id']}"
        held = balances.get(account, 0)
        if held != 0:
            violations.append(
                f"escrow_hold: {account} holds {held} micros in terminal state {escrow['state']!r}"
            )
    return violations


def build_audit_bundle(db_path: str | Path, *, now_s: float) -> dict[str, Any]:
    """Collect balances, chain verification, metrics and invariants from ``db_path``."""
    if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s):
        raise ValueError(f"now_s must be a finite number, got {now_s!r}")
    # mode=ro refuses to create a missing database and never writes to it.
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        ledger = LedgerStore(conn)
        balances = ledger.all_balances()
        entries = ledger.list_entries()
        chain_ok, chain_error = ledger.verify_chain()
        escrows = _read_escrows(conn)

    metrics = compute_metrics(escrows)
    violations = _audit(balances, chain_error, escrows)
    return {
        "generated_at_s": float(now_s),
        "chain_head_hash": entries[-1].entry_hash if entries else GENESIS_HASH,
        "invariants_ok": not violations,
        "violations": violations,
        "balances": balances,
        "journal": {
            "entry_count": len(entries),
            "chain_ok": chain_ok,
            "chain_error": chain_error,
        },
        "metrics": dataclasses.asdict(metrics),
    }


def render_audit_json(bundle: dict[str, Any]) -> str:
    """Render ``bundle`` as canonical JSON (sorted keys, fixed separators)."""
    return json.dumps(
        bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _usd(micros: int) -> str:
    return f"{Money(micros).to_usd_str()} USD"


def _cost_usd(micros: int | None) -> str:
    return _UNKNOWN_COST if micros is None else _usd(micros)


def _avg_usd(value: float | None) -> str:
    return _NOT_APPLICABLE if value is None else f"{value:.6f} USD"


def _rate(value: float | None) -> str:
    return _NOT_APPLICABLE if value is None else f"{value:.2%}"


def render_audit_markdown(bundle: dict[str, Any]) -> str:
    """Render ``bundle`` as a human-readable Markdown audit report."""
    metrics = bundle["metrics"]
    journal = bundle["journal"]
    lines = [
        "# Ledger Audit Report",
        "",
        f"- Generated at (s): {bundle['generated_at_s']}",
        f"- Invariants OK: {'yes' if bundle['invariants_ok'] else 'no'}",
        f"- Chain head hash: `{bundle['chain_head_hash']}`",
        "",
        "## Journal",
        "",
        f"- Entries: {journal['entry_count']}",
        f"- Chain verified: {'yes' if journal['chain_ok'] else 'no'}",
    ]
    if journal["chain_error"] is not None:
        lines.append(f"- Chain error: {journal['chain_error']}")

    lines += ["", "## Violations", ""]
    lines += [f"- {violation}" for violation in bundle["violations"]] or ["- none"]

    lines += ["", "## Balances", "", "| Account | Balance |", "| --- | ---: |"]
    lines += [
        f"| {account} | {_usd(micros)} |"
        for account, micros in sorted(bundle["balances"].items())
    ]

    lines += [
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total escrows | {metrics['total_escrows']} |",
        f"| Paid | {metrics['paid_count']} |",
        f"| Refunded | {metrics['refunded_count']} |",
        f"| Disputed | {metrics['disputed_count']} |",
        f"| Active | {metrics['active_count']} |",
        f"| Settled paid | {_usd(metrics['settled_paid_micros'])} |",
        f"| Refunded amount | {_usd(metrics['refunded_micros'])} |",
        f"| Known-cost escrows | {metrics['known_cost_count']} |",
        f"| Unknown-cost escrows | {metrics['unknown_cost_count']} |",
        f"| Total cost | {_cost_usd(metrics['total_cost_micros'])} |",
        f"| Avg cost per paid | {_avg_usd(metrics['avg_cost_per_paid_usd'])} |",
        f"| Acceptance rate | {_rate(metrics['acceptance_rate'])} |",
    ]
    return "\n".join(lines) + "\n"
