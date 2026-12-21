"""Pairwise drift matrix across N named replay runs.

Stdlib only. Each named run is a sequence of step records; a step record is
either a mapping (with an optional ``key``/``step_key``/``request_digest``
identity and an optional ``output``/``status_code``/``latency_ms`` payload) or
a plain hashable value used directly as the step identity.

Two runs are compared with a Jaccard-style similarity over their step
identities: ``|A & B| / |A | B|``. The divergence is ``1 - similarity``. The
matrix is symmetric with a similarity of ``1.0`` on the diagonal, and the most
divergent run is chosen deterministically (highest mean divergence, ties broken
by the lexicographically smallest run name).

The returned mapping is::

    {
        "runs": ["a", "b", ...],                 # sorted run names
        "similarity": {"a": {"a": 1.0, "b": 0.5}, ...},
        "divergence": {"a": {"a": 0.0, "b": 0.5}, ...},
        "pairs": [{"left": "a", "right": "b", "similarity": 0.5,
                   "divergence": 0.5, "shared_steps": 1,
                   "left_only_steps": 1, "right_only_steps": 0}, ...],
        "mean_divergence": {"a": 0.5, "b": 0.5},
        "most_divergent_run": "a",
        "most_divergent_score": 0.5,
        "run_count": 2,
        "ok": True,
    }
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

_IDENTITY_FIELDS = ("key", "step_key", "request_digest", "id", "step")


def build_drift_matrix(run_map: Mapping[str, Iterable[Any]]) -> dict[str, Any]:
    """Compare every pair of named runs and return a deterministic matrix.

    ``run_map`` maps a run name to an iterable of step records. Step identity is
    taken from the first present field of ``key``, ``step_key``,
    ``request_digest``, ``id`` or ``step`` for mappings, and from the value
    itself otherwise. Duplicate identities within a run are collapsed.

    Raises ``TypeError`` if ``run_map`` is not a mapping of iterables, and
    ``ValueError`` if a run name is not a non-empty string or a step record is
    not hashable.
    """
    if not isinstance(run_map, Mapping):
        raise TypeError("run_map must be a mapping of run name to step records")

    steps_by_run: dict[str, frozenset[Any]] = {}
    for name in run_map:
        if not isinstance(name, str) or not name:
            raise ValueError("run names must be non-empty strings")
        steps_by_run[name] = _step_identities(run_map[name], name)

    runs = sorted(steps_by_run)
    similarity: dict[str, dict[str, float]] = {name: {} for name in runs}
    divergence: dict[str, dict[str, float]] = {name: {} for name in runs}
    pairs: list[dict[str, Any]] = []

    for index, left in enumerate(runs):
        left_steps = steps_by_run[left]
        similarity[left][left] = 1.0
        divergence[left][left] = 0.0
        for right in runs[index + 1 :]:
            right_steps = steps_by_run[right]
            shared = len(left_steps & right_steps)
            union = len(left_steps | right_steps)
            sim = 1.0 if union == 0 else shared / union
            div = 1.0 - sim
            similarity[left][right] = similarity[right][left] = sim
            divergence[left][right] = divergence[right][left] = div
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "similarity": sim,
                    "divergence": div,
                    "shared_steps": shared,
                    "left_only_steps": len(left_steps - right_steps),
                    "right_only_steps": len(right_steps - left_steps),
                }
            )

    mean_divergence: dict[str, float] = {}
    for name in runs:
        others = [divergence[name][other] for other in runs if other != name]
        mean_divergence[name] = math.fsum(others) / len(others) if others else 0.0

    most_divergent_run: str | None = None
    most_divergent_score = 0.0
    if runs:
        most_divergent_run = min(runs, key=lambda name: (-mean_divergence[name], name))
        most_divergent_score = mean_divergence[most_divergent_run]

    return {
        "runs": runs,
        "similarity": similarity,
        "divergence": divergence,
        "pairs": pairs,
        "mean_divergence": mean_divergence,
        "most_divergent_run": most_divergent_run,
        "most_divergent_score": most_divergent_score,
        "run_count": len(runs),
        "ok": all(pair["divergence"] == 0.0 for pair in pairs),
    }


def _step_identities(records: Iterable[Any], name: str) -> frozenset[Any]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"run {name!r}: step records must be an iterable of records")
    identities: set[Any] = set()
    for index, record in enumerate(records):
        identity = _identity(record, name, index)
        try:
            identities.add(identity)
        except TypeError as exc:  # pragma: no cover - defensive
            raise ValueError(f"run {name!r} record {index}: step identity must be hashable") from exc
    return frozenset(identities)


def _identity(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        for field in _IDENTITY_FIELDS:
            if field in record:
                value = record[field]
                if isinstance(value, (list, dict, set)):
                    raise ValueError(
                        f"run {name!r} record {index}: step identity {field!r} must be hashable"
                    )
                return value
        raise ValueError(
            f"run {name!r} record {index}: mapping needs one of {', '.join(_IDENTITY_FIELDS)}"
        )
    if isinstance(record, (list, dict, set)):
        raise ValueError(f"run {name!r} record {index}: step identity must be hashable")
    return record
