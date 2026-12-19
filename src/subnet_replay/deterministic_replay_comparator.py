"""Deterministic step-by-step comparison of two replay runs (stdlib only).

A replay run is a mapping with a ``steps`` sequence, or a bare sequence of
step mappings. Each step is identified by its ``step_key`` (a non-empty str
that must be unique within its run) and supplies the following facets:

``exit_code``
    Optional ``int`` (``bool`` rejected); a missing value counts as ``None``.
``output`` / ``output_digest``
    The normalized output of the step. Raw ``output`` (any JSON-serializable
    value) is normalized and hashed with SHA-256: mapping keys are sorted,
    sequence order is preserved, trailing whitespace is stripped from every
    line of text, text that parses as JSON is re-serialized canonically, and
    the top-level volatile keys in :data:`DEFAULT_VOLATILE_KEYS` are dropped.
    ``output_digest`` may be supplied instead of (or consistently alongside)
    raw output; when both sides of a compared pair supply a digest, the
    digests are compared directly, otherwise the digest is derived from the
    raw output.
``duration_ms`` / ``duration_bucket``
    Optional finite non-negative ``duration_ms`` (``bool`` rejected) is
    compared by bucket on a doubling scale: bucket ``0`` covers ``[0, 10)``
    ms, bucket ``k >= 1`` covers ``[10 * 2 ** (k - 1), 10 * 2 ** k)`` ms. A
    precomputed non-negative int ``duration_bucket`` may be supplied instead
    of (or consistently alongside) ``duration_ms``.

The runs are paired by index in listed order. A pair is identical when its
``step_key`` and all three facets agree. Any differing pair, step-key mismatch
or unpaired trailing step is divergent. ``first_divergence_index`` is the
index of the earliest divergent pair, or ``None`` when there is none.
``similarity_pct`` is ``round(100 * identical / max(len(baseline), len(candidate)), 2)``
and ``100.0`` when both runs are empty. ``identical_steps`` and
``divergent_steps`` are sorted tuples of step keys; a divergent key is added
from both sides (every distinct key appears once, across the two tuples).

Raises :class:`TypeError` for malformed runs, steps or options and
:class:`ValueError` for invalid facet values, inconsistent facets or duplicate
``step_key`` values. Neither run is mutated.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "BASE_DURATION_BUCKET_MS",
    "DEFAULT_VOLATILE_KEYS",
    "ReplayComparison",
    "compare_deterministic_replays",
    "duration_bucket_for_ms",
    "normalize_output_digest",
]

#: Bucket ``0`` covers ``[0, 10)`` ms; every later edge doubles.
BASE_DURATION_BUCKET_MS = 10.0

#: Top-level output keys ignored when normalizing raw output.
DEFAULT_VOLATILE_KEYS = frozenset(
    {"duration_ms", "request_id", "timestamp", "timestamp_utc", "trace_id"}
)

_FACETS = ("exit_code", "output_digest", "duration_bucket")


@dataclasses.dataclass(frozen=True)
class ReplayComparison:
    """Outcome of :func:`compare_deterministic_replays`.

    ``identical_steps`` and ``divergent_steps`` hold step keys sorted by name.
    ``divergent_details`` explains each divergence: its ``index``, its
    ``reason`` (``"mismatch"``, ``"missing_candidate"`` or ``"unexpected"``),
    the baseline and candidate ``step_key`` values (``None`` where absent) and
    the ``mismatched_fields`` among ``step_key``, ``exit_code``,
    ``output_digest`` and ``duration_bucket``.
    """

    identical_steps: tuple[str, ...]
    divergent_steps: tuple[str, ...]
    first_divergence_index: int | None
    similarity_pct: float
    divergent_details: tuple[dict[str, Any], ...] = ()

    @property
    def identical(self) -> bool:
        """True when no divergence was found."""
        return self.first_divergence_index is None and not self.divergent_steps

    @property
    def identical_step_count(self) -> int:
        return len(self.identical_steps)

    @property
    def divergent_step_count(self) -> int:
        return len(self.divergent_steps)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict of the comparison."""
        return {
            "identical": self.identical,
            "identical_steps": list(self.identical_steps),
            "divergent_steps": list(self.divergent_steps),
            "first_divergence_index": self.first_divergence_index,
            "similarity_pct": self.similarity_pct,
            "divergent_details": [dict(detail) for detail in self.divergent_details],
        }

    def to_json(self) -> str:
        """Return the comparison as indented, key-sorted JSON ending with a newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def duration_bucket_for_ms(
    duration_ms: float, *, base_ms: float = BASE_DURATION_BUCKET_MS
) -> int:
    """Return the doubling-scale bucket for ``duration_ms``.

    With ``base_ms`` (a positive finite number, default 10 ms), bucket ``0``
    covers ``[0, base_ms)`` and bucket ``k >= 1`` covers
    ``[base_ms * 2 ** (k - 1), base_ms * 2 ** k)``. Raises :class:`TypeError`
    for a non-number and :class:`ValueError` for a ``bool``, non-finite or
    negative duration, or a non-positive ``base_ms``.
    """
    value = _duration_value(duration_ms, "duration_ms")
    width = _positive_number(base_ms, "base_ms")
    return _bucket(value, width)


def normalize_output_digest(
    output: Any,
    *,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
) -> str:
    """Return the SHA-256 hex digest of ``output`` after normalization.

    Mapping keys are sorted, sequence order is preserved, trailing whitespace
    is stripped from each line of text (text that parses as a JSON object,
    array or scalar is re-serialized canonically), and ``volatile_keys`` are
    dropped from a top-level mapping. Raises :class:`TypeError` for output
    that cannot be represented as canonical JSON. Non-finite floats and
    non-string mapping keys are rejected.
    """
    keys = _volatile_key_set(volatile_keys)
    normalized = _normalize_value(output, keys)
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


def compare_deterministic_replays(
    baseline: Any,
    candidate: Any,
    *,
    duration_bucket_ms: float = BASE_DURATION_BUCKET_MS,
) -> ReplayComparison:
    """Compare replay run ``candidate`` against ``baseline`` step by step.

    ``baseline`` and ``candidate`` are each a mapping with a ``steps``
    sequence or a bare sequence of step mappings. ``duration_bucket_ms`` is
    the width of duration bucket ``0`` and must be a positive finite number.
    Raises :class:`TypeError` or :class:`ValueError` for malformed inputs.
    """
    width = _positive_number(duration_bucket_ms, "duration_bucket_ms")
    base_steps = _parse_run(baseline, "baseline", width)
    cand_steps = _parse_run(candidate, "candidate", width)

    identical: list[str] = []
    divergent: set[str] = set()
    details: list[dict[str, Any]] = []
    for index in range(max(len(base_steps), len(cand_steps))):
        base_step = base_steps[index] if index < len(base_steps) else None
        cand_step = cand_steps[index] if index < len(cand_steps) else None
        if base_step is None:
            key = cand_step["step_key"]
            divergent.add(key)
            details.append(_detail(index, "unexpected", None, key, ()))
            continue
        if cand_step is None:
            key = base_step["step_key"]
            divergent.add(key)
            details.append(_detail(index, "missing_candidate", key, None, ()))
            continue
        fields = [facet for facet in _FACETS if not _facet_matches(facet, base_step, cand_step)]
        if base_step["step_key"] != cand_step["step_key"]:
            fields.insert(0, "step_key")
        if not fields:
            identical.append(base_step["step_key"])
            continue
        divergent.add(base_step["step_key"])
        divergent.add(cand_step["step_key"])
        details.append(
            _detail(index, "mismatch", base_step["step_key"], cand_step["step_key"], tuple(fields))
        )

    identical_steps = tuple(sorted(set(identical) - divergent))
    divergent_steps = tuple(sorted(divergent))
    compared = max(len(base_steps), len(cand_steps))
    similarity = 100.0 if compared == 0 else round(100.0 * len(identical_steps) / compared, 2)
    return ReplayComparison(
        identical_steps=identical_steps,
        divergent_steps=divergent_steps,
        first_divergence_index=details[0]["index"] if details else None,
        similarity_pct=float(similarity),
        divergent_details=tuple(details),
    )


# --- scalar validation ------------------------------------------------------


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _duration_value(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


def _bucket(value: float, width: float) -> int:
    if value < width:
        return 0
    ratio = value / width
    exponent = math.floor(math.log2(ratio))
    # Correct float rounding at exact power-of-two bucket edges.
    while ratio >= math.ldexp(1.0, exponent + 1):
        exponent += 1
    while ratio < math.ldexp(1.0, exponent):
        exponent -= 1
    return exponent + 1


def _volatile_key_set(volatile_keys: Any) -> frozenset[str]:
    if isinstance(volatile_keys, (str, bytes)) or not isinstance(volatile_keys, (set, frozenset)):
        raise TypeError("volatile_keys must be a set or frozenset of key names")
    for key in volatile_keys:
        if not isinstance(key, str):
            raise TypeError(f"volatile_keys must contain only str, got {type(key).__name__}")
    return frozenset(volatile_keys)


# --- run parsing ------------------------------------------------------------


def _parse_run(run: Any, label: str, width: float) -> list[dict[str, Any]]:
    if isinstance(run, Mapping):
        if "steps" not in run:
            raise ValueError(f"{label} run must be a mapping with a 'steps' sequence")
        raw_steps = run["steps"]
    elif isinstance(run, Sequence) and not isinstance(run, (str, bytes, bytearray)):
        raw_steps = run
    else:
        raise TypeError(
            f"{label} run must be a mapping with 'steps' or a sequence of steps, "
            f"got {type(run).__name__}"
        )
    if isinstance(raw_steps, (str, bytes, bytearray)) or not isinstance(raw_steps, Sequence):
        raise TypeError(f"{label} run: steps must be a sequence of mappings")

    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_steps):
        where = f"{label} step {index}"
        if not isinstance(raw, Mapping):
            raise TypeError(f"{where}: must be a mapping")
        key = raw.get("step_key")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{where}: step_key must be a non-empty str")
        if key in seen:
            raise ValueError(f"{where}: duplicate step_key {key!r}")
        seen.add(key)

        exit_code = raw.get("exit_code")
        if exit_code is not None and (isinstance(exit_code, bool) or not isinstance(exit_code, int)):
            raise ValueError(f"{where}: exit_code must be an int or None")

        digest = raw.get("output_digest")
        if digest is not None and (not isinstance(digest, str) or not digest):
            raise ValueError(f"{where}: output_digest must be a non-empty str")
        raw_output = raw.get("output")
        derived_digest = None
        if raw_output is not None:
            try:
                derived_digest = normalize_output_digest(raw_output)
            except TypeError as exc:
                raise ValueError(f"{where}: output is not JSON-serializable: {exc}") from exc
            if digest is not None and digest != derived_digest:
                raise ValueError(f"{where}: output_digest does not match the normalized output")

        bucket = raw.get("duration_bucket")
        if bucket is not None and (
            isinstance(bucket, bool) or not isinstance(bucket, int) or bucket < 0
        ):
            raise ValueError(f"{where}: duration_bucket must be a non-negative int")
        duration = raw.get("duration_ms")
        derived_bucket = None
        if duration is not None:
            try:
                derived_bucket = _bucket(_duration_value(duration, "duration_ms"), width)
            except TypeError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            if bucket is not None and bucket != derived_bucket:
                raise ValueError(f"{where}: duration_bucket does not match duration_ms")

        steps.append(
            {
                "step_key": key,
                "exit_code": exit_code,
                "output_digest": digest,
                "derived_digest": derived_digest,
                "duration_bucket": bucket,
                "derived_bucket": derived_bucket,
            }
        )
    return steps


# --- facet comparison -------------------------------------------------------


def _facet_matches(facet: str, base_step: Mapping[str, Any], cand_step: Mapping[str, Any]) -> bool:
    if facet == "exit_code":
        return base_step["exit_code"] == cand_step["exit_code"]
    if facet == "output_digest":
        base = base_step["output_digest"]
        cand = cand_step["output_digest"]
        if base is not None and cand is not None:
            return base == cand
        base_value = base if base is not None else base_step["derived_digest"]
        cand_value = cand if cand is not None else cand_step["derived_digest"]
        return base_value == cand_value
    base = base_step["duration_bucket"]
    cand = cand_step["duration_bucket"]
    if base is not None and cand is not None:
        return base == cand
    base_value = base if base is not None else base_step["derived_bucket"]
    cand_value = cand if cand is not None else cand_step["derived_bucket"]
    return base_value == cand_value


def _detail(
    index: int,
    reason: str,
    baseline_key: str | None,
    candidate_key: str | None,
    mismatched_fields: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "index": index,
        "reason": reason,
        "baseline_step_key": baseline_key,
        "candidate_step_key": candidate_key,
        "mismatched_fields": list(mismatched_fields),
    }


# --- output normalization ---------------------------------------------------


def _normalize_value(value: Any, volatile_keys: frozenset[str]) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"output contains a non-finite float: {value!r}")
        return value
    if isinstance(value, str):
        return _normalize_text(value)
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"mapping keys must be str, got {type(key).__name__}")
            if key in volatile_keys:
                continue
            normalized[key] = _normalize_value(item, frozenset())
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item, frozenset()) for item in value]
    raise TypeError(f"output contains a non-JSON value of type {type(value).__name__}")


def _normalize_text(text: str) -> Any:
    stripped = "\n".join(line.rstrip() for line in text.splitlines())
    candidate = stripped.strip()
    if candidate[:1] in ("{", "[", '"') or candidate in ("true", "false", "null"):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            return stripped
        return _normalize_value(parsed, frozenset())
    return stripped


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
