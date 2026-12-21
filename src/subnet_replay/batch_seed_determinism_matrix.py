"""Multi-seed replay determinism matrix (stdlib only).

Input is an iterable of run records (mappings) with the fields
``test_case`` (str), ``seed`` (``str`` or ``int``; ``bool`` rejected),
``environment`` (str) and ``digest`` (non-empty output digest, compared after
stripping and lowercasing). The same ``(test_case, seed, environment)`` may
appear several times (repeat runs).

For every ``(test_case, seed)`` cell the digests observed across all
environments and repeats are collected. A cell is *consistent* when exactly
one distinct digest was seen, and *divergent* otherwise. A divergent cell is
classified as ``"cross_environment"`` when every environment is internally
stable but environments disagree, or ``"intra_environment"`` when at least
one environment produced different digests for the same seed. A test case
is flagged nondeterministic when any of its cells is divergent. Different
seeds are allowed to produce different digests.

Raises :class:`TypeError` for malformed input and :class:`ValueError` for
invalid or missing field values. The input is never mutated.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "CROSS_ENVIRONMENT",
    "INTRA_ENVIRONMENT",
    "CaseDeterminism",
    "DeterminismMatrix",
    "SeedCell",
    "build_determinism_matrix",
    "render_matrix_text",
]

CROSS_ENVIRONMENT = "cross_environment"
INTRA_ENVIRONMENT = "intra_environment"


@dataclasses.dataclass(frozen=True)
class SeedCell:
    """Digests observed for one test case under one seed."""

    test_case: str
    seed: str
    digests_by_environment: tuple[tuple[str, tuple[str, ...]], ...]
    distinct_digests: tuple[str, ...]
    consistent: bool
    divergence: str | None


@dataclasses.dataclass(frozen=True)
class CaseDeterminism:
    """Per test case verdict."""

    test_case: str
    deterministic: bool
    seeds_checked: int
    divergent_seeds: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class DeterminismMatrix:
    """Outcome of :func:`build_determinism_matrix`."""

    environments: tuple[str, ...]
    seeds: tuple[str, ...]
    cells: tuple[SeedCell, ...]
    cases: tuple[CaseDeterminism, ...]
    nondeterministic_cases: tuple[str, ...]
    deterministic_cases: tuple[str, ...]
    determinism_pct: float


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    value = value.strip()
    if not value:
        raise ValueError(f"{field} must be non-empty")
    return value


def _seed(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError("seed must be an int or str")
    return _text(str(value), "seed")


def build_determinism_matrix(records: Iterable[Mapping[str, Any]]) -> DeterminismMatrix:
    """Build the determinism matrix from run records."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    grouped: dict[tuple[str, str], dict[str, list[str]]] = {}
    envs: set[str] = set()
    seeds: set[str] = set()
    for rec in records:
        if not isinstance(rec, Mapping):
            raise TypeError("each record must be a mapping")
        for key in ("test_case", "seed", "environment", "digest"):
            if key not in rec:
                raise ValueError(f"record missing {key!r}")
        case = _text(rec["test_case"], "test_case")
        seed = _seed(rec["seed"])
        env = _text(rec["environment"], "environment")
        digest = _text(rec["digest"], "digest").lower()
        envs.add(env)
        seeds.add(seed)
        grouped.setdefault((case, seed), {}).setdefault(env, []).append(digest)

    cells = []
    for case, seed in sorted(grouped):
        per_env = grouped[(case, seed)]
        distinct = tuple(sorted({d for ds in per_env.values() for d in ds}))
        consistent = len(distinct) == 1
        divergence = None
        if not consistent:
            unstable = any(len(set(ds)) > 1 for ds in per_env.values())
            divergence = INTRA_ENVIRONMENT if unstable else CROSS_ENVIRONMENT
        cells.append(
            SeedCell(
                test_case=case,
                seed=seed,
                digests_by_environment=tuple(
                    (e, tuple(per_env[e])) for e in sorted(per_env)
                ),
                distinct_digests=distinct,
                consistent=consistent,
                divergence=divergence,
            )
        )

    by_case: dict[str, list[SeedCell]] = {}
    for cell in cells:
        by_case.setdefault(cell.test_case, []).append(cell)
    cases = []
    for case in sorted(by_case):
        bad = [c for c in by_case[case] if not c.consistent]
        cases.append(
            CaseDeterminism(
                test_case=case,
                deterministic=not bad,
                seeds_checked=len(by_case[case]),
                divergent_seeds=tuple(c.seed for c in bad),
                reasons=tuple(sorted({c.divergence for c in bad if c.divergence})),
            )
        )
    nondet = tuple(c.test_case for c in cases if not c.deterministic)
    det = tuple(c.test_case for c in cases if c.deterministic)
    pct = round(100 * len(det) / len(cases), 2) if cases else 100.0
    return DeterminismMatrix(
        environments=tuple(sorted(envs)),
        seeds=tuple(sorted(seeds)),
        cells=tuple(cells),
        cases=tuple(cases),
        nondeterministic_cases=nondet,
        deterministic_cases=det,
        determinism_pct=pct,
    )


def render_matrix_text(matrix: DeterminismMatrix) -> str:
    """Render a stable plain-text summary (one line per test case)."""
    if not isinstance(matrix, DeterminismMatrix):
        raise TypeError("matrix must be a DeterminismMatrix")
    lines = [f"determinism {matrix.determinism_pct:.2f}%"]
    for c in matrix.cases:
        if c.deterministic:
            lines.append(f"{c.test_case}: ok ({c.seeds_checked} seeds)")
        else:
            lines.append(
                f"{c.test_case}: NONDETERMINISTIC seeds={','.join(c.divergent_seeds)} "
                f"reasons={','.join(c.reasons)}"
            )
    return "\n".join(lines) + "\n"
