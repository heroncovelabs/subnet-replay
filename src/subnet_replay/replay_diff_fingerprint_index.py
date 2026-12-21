"""Canonical unified-diff fingerprint index for replay candidate patches.

Stdlib only. A unified diff is reduced to a canonical form that ignores
cosmetic differences (line endings, ``diff --git``/``index`` headers,
timestamps on ``---``/``+++`` lines, ``a/``/``b/`` prefixes, hunk line numbers,
file ordering) and hashed with SHA-256. Candidates are recorded per replay
seed so duplicates can be detected and convergence across seeds measured.

Output depends only on the set of recorded observations, never on insertion
order.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Observation",
    "ConvergenceReport",
    "ReplayDiffFingerprintIndex",
    "canonicalize_diff",
    "fingerprint_diff",
]

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def _clean_path(raw: str) -> str:
    raw = raw.split("\t", 1)[0].rstrip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        raw = raw[1:-1]
    if raw == "/dev/null":
        return raw
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    return raw


def canonicalize_diff(diff: str) -> str:
    """Return the canonical text form of a unified diff.

    Files are sorted by (old path, new path); hunks keep their order; only
    ``---``/``+++`` paths, hunk markers (``@@``) and hunk body lines survive.
    """
    if not isinstance(diff, str):
        raise TypeError("diff must be a string")
    lines = diff.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list[tuple[str, str, list[str]]] = []
    current: tuple[str, str, list[str]] | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        is_header = (
            line.startswith("--- ")
            and i + 2 < len(lines)
            and lines[i + 1].startswith("+++ ")
            and _HUNK_RE.match(lines[i + 2]) is not None
        )
        if is_header:
            current = (_clean_path(line[4:]), _clean_path(lines[i + 1][4:]), [])
            files.append(current)
            i += 2
            continue
        if current is not None:
            if _HUNK_RE.match(line):
                current[2].append("@@")
            elif line[:1] in (" ", "+", "-", "\\"):
                current[2].append(line)
            elif line == "":
                current[2].append(" ")  # context line whose space was stripped
        i += 1
    files.sort(key=lambda f: (f[0], f[1], f[2]))
    out: list[str] = []
    for old, new, body in files:
        out.append(f"--- {old}")
        out.append(f"+++ {new}")
        out.extend(body)
    return "\n".join(out) + ("\n" if out else "")


def fingerprint_diff(diff: str) -> str:
    """SHA-256 hex digest of the canonical form of ``diff``."""
    return hashlib.sha256(canonicalize_diff(diff).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Observation:
    seed: int | str
    candidate_id: str
    fingerprint: str


@dataclass(frozen=True)
class ConvergenceReport:
    seeds: tuple
    total_candidates: int
    distinct_fingerprints: int
    duplicate_candidates: int
    modal_fingerprint: str | None
    modal_seed_count: int
    convergence_ratio: float
    fully_converged: bool

    def as_dict(self) -> dict:
        return {
            "seeds": list(self.seeds),
            "total_candidates": self.total_candidates,
            "distinct_fingerprints": self.distinct_fingerprints,
            "duplicate_candidates": self.duplicate_candidates,
            "modal_fingerprint": self.modal_fingerprint,
            "modal_seed_count": self.modal_seed_count,
            "convergence_ratio": self.convergence_ratio,
            "fully_converged": self.fully_converged,
        }


def _seed_key(seed) -> tuple:
    if isinstance(seed, int):
        return (0, seed, "")
    return (1, 0, seed)


class ReplayDiffFingerprintIndex:
    """Index of candidate patches keyed by canonical diff fingerprint."""

    def __init__(self) -> None:
        self._obs: dict[tuple, Observation] = {}

    def add(self, candidate_id: str, seed, diff: str) -> str:
        """Record a candidate; returns its fingerprint.

        Re-adding the same (seed, candidate_id) with an identical fingerprint
        is idempotent; a conflicting one raises ``ValueError``.
        """
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        if isinstance(seed, bool) or not isinstance(seed, (int, str)):
            raise TypeError("seed must be an int or str")
        fp = fingerprint_diff(diff)
        key = (_seed_key(seed), candidate_id)
        prev = self._obs.get(key)
        if prev is not None and prev.fingerprint != fp:
            raise ValueError(f"conflicting diff for seed={seed!r} candidate={candidate_id!r}")
        self._obs[key] = Observation(seed, candidate_id, fp)
        return fp

    def add_many(self, items: Iterable[tuple]) -> None:
        for candidate_id, seed, diff in items:
            self.add(candidate_id, seed, diff)

    def __len__(self) -> int:
        return len(self._obs)

    def observations(self) -> list[Observation]:
        return [self._obs[k] for k in sorted(self._obs)]

    def duplicate_groups(self) -> dict[str, list[tuple]]:
        """Fingerprint -> sorted [(seed, candidate_id)] for groups of size >= 2."""
        groups: dict[str, list[Observation]] = defaultdict(list)
        for k in sorted(self._obs):
            o = self._obs[k]
            groups[o.fingerprint].append(o)
        return {
            fp: [(o.seed, o.candidate_id) for o in obs]
            for fp, obs in sorted(groups.items())
            if len(obs) >= 2
        }

    def seed_fingerprints(self) -> dict:
        """Seed -> sorted list of distinct fingerprints produced under it."""
        per: dict[tuple, set] = defaultdict(set)
        names: dict[tuple, object] = {}
        for (sk, _), o in self._obs.items():
            per[sk].add(o.fingerprint)
            names[sk] = o.seed
        return {names[sk]: sorted(per[sk]) for sk in sorted(per)}

    def convergence(self) -> ConvergenceReport:
        """Measure how many seeds agree on the same patch.

        ``convergence_ratio`` is the share of seeds that produced the modal
        fingerprint (ties broken by smallest fingerprint); 0.0 when empty.
        ``fully_converged`` requires exactly one distinct fingerprint overall.
        """
        per_seed = self.seed_fingerprints()
        seeds = tuple(per_seed)
        counts: dict[str, int] = defaultdict(int)
        for fps in per_seed.values():
            for fp in fps:
                counts[fp] += 1
        total = len(self._obs)
        distinct = len({o.fingerprint for o in self._obs.values()})
        if counts:
            modal = min(counts, key=lambda f: (-counts[f], f))
            modal_n = counts[modal]
        else:
            modal, modal_n = None, 0
        ratio = round(modal_n / len(seeds), 6) if seeds else 0.0
        return ConvergenceReport(
            seeds=seeds,
            total_candidates=total,
            distinct_fingerprints=distinct,
            duplicate_candidates=total - distinct,
            modal_fingerprint=modal,
            modal_seed_count=modal_n,
            convergence_ratio=ratio,
            fully_converged=distinct == 1 and total > 0,
        )
