"""Gamma-funded batch replay and client receipt bundle exporter.

Each replay job funded with Gamma yields a :class:`ReplayReceipt`. A bundle
aggregates receipts into the total Gamma charged (rounded to 2 decimals),
accepted and rejected counts, and the receipts sorted by ``receipt_id`` with
digests shortened to a 16-character lowercase prefix. Exported JSON is
canonical (sorted keys, compact separators) so identical inputs always yield
byte-identical output.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Iterable

BUNDLE_VERSION = 1
DIGEST_PREFIX_LEN = 16


@dataclass(frozen=True)
class ReplayReceipt:
    receipt_id: str
    job_id: str
    gamma_charged: float
    accepted: bool
    digest: str


def _receipt_entry(receipt: ReplayReceipt) -> dict:
    if receipt.gamma_charged < 0:
        raise ValueError(f"negative gamma_charged for receipt {receipt.receipt_id!r}")
    if len(receipt.digest) < DIGEST_PREFIX_LEN:
        raise ValueError(
            f"digest for receipt {receipt.receipt_id!r} must have at least {DIGEST_PREFIX_LEN} characters"
        )
    return {
        "receipt_id": receipt.receipt_id,
        "job_id": receipt.job_id,
        "gamma_charged": float(receipt.gamma_charged),
        "accepted": bool(receipt.accepted),
        "digest": receipt.digest[:DIGEST_PREFIX_LEN].lower(),
    }


def build_receipt_bundle(receipts: Iterable[ReplayReceipt]) -> dict:
    """Aggregate ``receipts`` into a bundle sorted by ``receipt_id``."""
    entries: dict[str, dict] = {}
    for receipt in receipts:
        if receipt.receipt_id in entries:
            raise ValueError(f"duplicate receipt_id: {receipt.receipt_id!r}")
        entries[receipt.receipt_id] = _receipt_entry(receipt)
    ordered = [entries[rid] for rid in sorted(entries)]
    accepted_count = sum(1 for entry in ordered if entry["accepted"])
    return {
        "bundle_version": BUNDLE_VERSION,
        "total_gamma": round(math.fsum(entry["gamma_charged"] for entry in ordered), 2),
        "accepted_count": accepted_count,
        "rejected_count": len(ordered) - accepted_count,
        "receipts": ordered,
    }


def export_receipt_json(receipts: Iterable[ReplayReceipt]) -> str:
    """Return the receipt bundle as canonical JSON (sorted keys, compact separators)."""
    return json.dumps(build_receipt_bundle(receipts), sort_keys=True, separators=(",", ":"))


__all__ = [
    "BUNDLE_VERSION",
    "DIGEST_PREFIX_LEN",
    "ReplayReceipt",
    "build_receipt_bundle",
    "export_receipt_json",
]
