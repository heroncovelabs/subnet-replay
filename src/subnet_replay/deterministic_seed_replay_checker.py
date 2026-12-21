"""Deterministic seed replay checker.

Runs a seeded evaluation several times, hashes the output of every step, and
asserts that all runs produce identical digests. When they do not, the first
diverging step is localized. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

__all__ = [
    "Divergence",
    "ReplayCheckResult",
    "SeedReplayError",
    "assert_deterministic_replay",
    "check_deterministic_replay",
    "check_recorded_runs",
    "digest_output",
    "digest_run",
    "first_divergence",
]


class SeedReplayError(AssertionError):
    """Raised when repeated seeded runs do not produce identical digests."""


@dataclass(frozen=True)
class Divergence:
    step_index: int
    baseline_run: int
    diverging_run: int
    baseline_digest: Optional[str]
    diverging_digest: Optional[str]
    reason: str  # "digest_mismatch" or "length_mismatch"

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index,
            "baseline_run": self.baseline_run,
            "diverging_run": self.diverging_run,
            "baseline_digest": self.baseline_digest,
            "diverging_digest": self.diverging_digest,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ReplayCheckResult:
    seed: Any
    run_count: int
    identical: bool
    run_digests: Tuple[Tuple[str, ...], ...] = field(default_factory=tuple)
    final_digests: Tuple[str, ...] = field(default_factory=tuple)
    divergence: Optional[Divergence] = None

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "run_count": self.run_count,
            "identical": self.identical,
            "final_digests": list(self.final_digests),
            "divergence": self.divergence.to_dict() if self.divergence else None,
        }


def _canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=repr
    )


def digest_output(output: Any) -> str:
    """SHA-256 hex digest of a canonical encoding of one step output."""
    if isinstance(output, bytes):
        return hashlib.sha256(b"bytes:" + output).hexdigest()
    return hashlib.sha256(("json:" + _canonical(output)).encode("utf-8")).hexdigest()


def digest_run(outputs: Iterable[Any]) -> Tuple[str, ...]:
    """Per-step digests for one run."""
    return tuple(digest_output(o) for o in outputs)


def _run_digest(step_digests: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(step_digests).encode("ascii")).hexdigest()


def first_divergence(runs: Sequence[Sequence[str]]) -> Optional[Divergence]:
    """Find the earliest step index at which any run differs from run 0."""
    if len(runs) < 2:
        return None
    base = runs[0]
    best: Optional[Divergence] = None
    for r in range(1, len(runs)):
        other = runs[r]
        found: Optional[Divergence] = None
        for i in range(min(len(base), len(other))):
            if base[i] != other[i]:
                found = Divergence(i, 0, r, base[i], other[i], "digest_mismatch")
                break
        if found is None and len(base) != len(other):
            i = min(len(base), len(other))
            found = Divergence(
                i,
                0,
                r,
                base[i] if i < len(base) else None,
                other[i] if i < len(other) else None,
                "length_mismatch",
            )
        if found is not None and (best is None or found.step_index < best.step_index):
            best = found
    return best


def check_recorded_runs(runs: Sequence[Iterable[Any]], seed: Any = None) -> ReplayCheckResult:
    """Compare already-recorded runs, each an iterable of step outputs."""
    digests = tuple(digest_run(r) for r in runs)
    div = first_divergence(digests)
    return ReplayCheckResult(
        seed=seed,
        run_count=len(digests),
        identical=div is None,
        run_digests=digests,
        final_digests=tuple(_run_digest(d) for d in digests),
        divergence=div,
    )


def check_deterministic_replay(
    evaluate: Callable[[Any], Iterable[Any]], seed: Any, runs: int = 2
) -> ReplayCheckResult:
    """Call ``evaluate(seed)`` ``runs`` times and compare step digests."""
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 2:
        raise ValueError("runs must be an integer >= 2")
    return check_recorded_runs([list(evaluate(seed)) for _ in range(runs)], seed=seed)


def assert_deterministic_replay(
    evaluate: Callable[[Any], Iterable[Any]], seed: Any, runs: int = 2
) -> ReplayCheckResult:
    """Like :func:`check_deterministic_replay` but raises on divergence."""
    result = check_deterministic_replay(evaluate, seed, runs)
    if not result.identical:
        d = result.divergence
        raise SeedReplayError(
            f"seed {seed!r}: run {d.diverging_run} diverged from run "
            f"{d.baseline_run} at step {d.step_index} ({d.reason})"
        )
    return result
