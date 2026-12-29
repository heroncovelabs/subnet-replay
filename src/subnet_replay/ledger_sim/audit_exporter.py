"""Read-only audit export of a ledger simulator database (pure stdlib).

:func:`build_audit_bundle` opens an existing SQLite database read-only and
collects, straight from the canonical ``escrows`` and ``ledger_entries``
tables:

* every account balance and whether they sum to zero;
* the journal hash-chain verification and the chain head hash;
* whether each escrow hold matches its state (the full amount while the
  escrow holds funds, zero otherwise);
* a :class:`MetricsSnapshot` of all escrows.

:func:`render_audit_json` serialises the bundle as canonical JSON and
:func:`render_audit_markdown` as a human-readable report.

Cost Honesty: an unknown cost (``None`` in the metrics) is rendered as
``unknown`` or ``N/A`` in Markdown, never as ``$0.00``.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from .escrow_service import MINT_ACCOUNT, escrow_account
from .ledger_store import GENESIS_HASH, LedgerStore
from .metrics_rollup import compute_metrics
from .money import Money
from .state_machine import EscrowState

__all__ = ["build_audit_bundle", "render_audit_json", "render_audit_markdown"]

REQUIRED_FIELDS = ("invariants_ok", "chain_ok", "chain_head_hash", "balances", "metrics")

_HOLDING_STATES = frozenset({
    EscrowState.FUNDED,
    EscrowState.LEASED,
    EscrowState.DELIVERED,
    EscrowState.DISPUTED,
})


def _load_escrows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT escrow_id, state, amount_micros, settled_cost_micros, cost_known"
        " FROM escrows ORDER BY escrow_id"
    )
    return [
        {
            "escrow_id": escrow_id,
            "state": state,
            "amount_micros": amount_micros,
            "settled_cost_micros": settled_cost_micros,
            "cost_known": bool(cost_known),
        }
        for escrow_id, state, amount_micros, settled_cost_micros, cost_known in rows
    ]


def _violations(
    balances: dict[str, int], chain_reason: str | None, escrows: list[dict[str, Any]]
) -> list[str]:
    violations = []
    total = sum(balances.values())
    if total != 0:
        violations.append(f"ledger balances sum to {total} micros, expected 0")
    if chain_reason is not None:
        violations.append(f"journal hash chain broken: {chain_reason}")
    for account, balance in balances.items():
        if account != MINT_ACCOUNT and balance < 0:
            violations.append(f"account {account!r} has negative balance {balance}")
    for escrow in escrows:
        state = EscrowState(escrow["state"])
        expected = escrow["amount_micros"] if state in _HOLDING_STATES else 0
        account = escrow_account(escrow["escrow_id"])
        held = balances.get(account, 0)
        if held != expected:
            violations.append(
                f"escrow {escrow['escrow_id']!r} in state {state.value!r} holds {held} micros"
                f" in {account}, expected {expected}"
            )
    return violations


def build_audit_bundle(db_path: str | Path, *, now_s: float) -> dict[str, Any]:
    """Audit ``db_path`` without modifying it and return a JSON-ready bundle.

    The database must already exist; it is opened read-only.
    """
    if not isinstance(db_path, (str, Path)):
        raise TypeError(f"db_path must be a str or Path, got {type(db_path).__name__}")
    if isinstance(now_s, bool) or not isinstance(now_s, (int, float)):
        raise TypeError(f"now_s must be a number, got {type(now_s).__name__}")
    if not math.isfinite(now_s):
        raise ValueError(f"now_s must be finite, got {now_s!r}")

    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        ledger = LedgerStore(conn)
        balances = ledger.all_balances()
        chain_ok, chain_reason = ledger.verify_chain()
        entries = ledger.list_entries()
        escrows = _load_escrows(conn)
    finally:
        conn.close()

    metrics = compute_metrics(escrows)
    violations = _violations(balances, chain_reason, escrows)
    return {
        "generated_at_s": float(now_s),
        "invariants_ok": not violations,
        "violations": violations,
        "chain_ok": chain_ok,
        "chain_head_hash": entries[-1].entry_hash if entries else GENESIS_HASH,
        "entry_count": len(entries),
        "balances": balances,
        "balances_sum_micros": sum(balances.values()),
        "metrics": dataclasses.asdict(metrics),
    }


def _require_bundle(bundle: dict[str, Any]) -> None:
    if not isinstance(bundle, dict):
        raise TypeError(f"bundle must be a dict, got {type(bundle).__name__}")
    missing = [name for name in REQUIRED_FIELDS if name not in bundle]
    if missing:
        raise ValueError(f"bundle is missing required fields: {', '.join(missing)}")


def render_audit_json(bundle: dict[str, Any]) -> str:
    """Return ``bundle`` as canonical JSON: sorted keys, compact, no NaN."""
    _require_bundle(bundle)
    return json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _usd(micros: int) -> str:
    # No "$" prefix, so no rendered amount can be mistaken for "$0.00".
    return f"{Money(micros).to_usd_str()} USD"


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|")


def render_audit_markdown(bundle: dict[str, Any]) -> str:
    """Return a Markdown audit report for ``bundle``.

    Unknown costs are shown as ``unknown`` / ``N/A``, never as a dollar amount.
    """
    _require_bundle(bundle)
    metrics = bundle["metrics"]
    total_cost = metrics["total_cost_micros"]
    avg_cost = metrics["avg_cost_per_paid_usd"]
    acceptance = metrics["acceptance_rate"]

    lines = [
        "# Ledger Audit Report",
        "",
        "## Integrity",
        "",
        f"- Invariants OK: {'yes' if bundle['invariants_ok'] else 'no'}",
        f"- Journal chain OK: {'yes' if bundle['chain_ok'] else 'no'}",
        f"- Chain head hash: `{bundle['chain_head_hash']}`",
    ]
    violations = bundle.get("violations", [])
    if violations:
        lines += ["", "### Violations", ""]
        lines += [f"- {violation}" for violation in violations]

    lines += ["", "## Balances", ""]
    if bundle["balances"]:
        lines += ["| Account | Balance (USD) |", "| --- | ---: |"]
        lines += [
            f"| {_cell(account)} | {_usd(micros)} |"
            for account, micros in sorted(bundle["balances"].items())
        ]
    else:
        lines.append("No ledger entries.")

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
        f"| Known cost escrows | {metrics['known_cost_count']} |",
        f"| Unknown cost escrows | {metrics['unknown_cost_count']} |",
        f"| Total cost | {'unknown' if total_cost is None else _usd(total_cost)} |",
        f"| Avg cost per paid escrow | {'N/A' if avg_cost is None else f'{avg_cost:.6f} USD'} |",
        f"| Acceptance rate | {'N/A' if acceptance is None else f'{acceptance:.2%}'} |",
        "",
    ]
    return "\n".join(lines)
