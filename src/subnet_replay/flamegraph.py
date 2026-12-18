"""Folded-stack export of subnet trace records for flamegraph generation.

Stdlib only. Each record is a mapping (or an object with matching attributes)
providing:

``netuid``
    Non-negative integer subnet id; the root frame of the stack.
``method``
    Non-empty string naming the called method; the second frame.
``step``
    Non-empty string, or a non-empty sequence of strings for nested steps
    (outermost first); the remaining frames.
``duration_us``
    Finite non-negative duration in microseconds. Floats are rounded to the
    nearest integer (ties to even), as folded stacks carry integer weights.

:func:`build_folded_stacks` renders Brendan Gregg folded-stack lines
(``netuid;method;step duration_us``) consumable by ``flamegraph.pl``. Records
sharing a stack are summed, stacks totalling zero are omitted, and lines are
sorted by stack so the same inputs always produce identical output. Frame
names have ``;``, carriage returns and newlines replaced with ``_`` so they
cannot split a frame or a line.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

__all__ = ["build_folded_stacks", "top_slowest_paths"]

_FIELDS = ("netuid", "method", "step", "duration_us")
_UNSAFE_FRAME_CHARS = str.maketrans({";": "_", "\r": "_", "\n": "_"})


def build_folded_stacks(records: Iterable[Any]) -> str:
    """Return folded-stack text, one ``stack duration_us`` line per stack.

    The result ends with a newline unless it is empty. Raises
    :class:`TypeError` or :class:`ValueError` for malformed records.
    """
    totals, _ = _aggregate(records)
    lines = [f"{stack} {total}" for stack, total in sorted(totals.items()) if total > 0]
    return "".join(line + "\n" for line in lines)


def top_slowest_paths(records: Iterable[Any], *, limit: int = 10) -> list[dict[str, Any]]:
    """Return up to ``limit`` stacks with the largest total duration.

    Each entry is ``{"path": str, "duration_us": int, "count": int}`` where
    ``count`` is the number of records folded into the path. Entries are
    ordered by descending duration, then ascending path.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    totals, counts = _aggregate(records)
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"path": path, "duration_us": total, "count": counts[path]}
        for path, total in ranked[:limit]
    ]


def _aggregate(records: Iterable[Any]) -> tuple[dict[str, int], dict[str, int]]:
    totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    for index, record in enumerate(records):
        stack, duration = _parse_record(record, index)
        totals[stack] = totals.get(stack, 0) + duration
        counts[stack] = counts.get(stack, 0) + 1
    return totals, counts


def _parse_record(record: Any, index: int) -> tuple[str, int]:
    values = {name: _field(record, name, index) for name in _FIELDS}

    netuid = values["netuid"]
    if not isinstance(netuid, int) or isinstance(netuid, bool) or netuid < 0:
        raise ValueError(f"record {index}: netuid must be a non-negative integer")

    method = _frame(values["method"], "method", index)
    step = values["step"]
    if isinstance(step, str):
        steps = [_frame(step, "step", index)]
    elif isinstance(step, (list, tuple)) and step:
        steps = [_frame(part, "step", index) for part in step]
    else:
        raise ValueError(f"record {index}: step must be a string or a non-empty list of strings")

    stack = ";".join([str(netuid), method, *steps])
    return stack, _duration(values["duration_us"], index)


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise ValueError(f"record {index}: missing field {name!r}")
        return record[name]
    if not hasattr(record, name):
        raise TypeError(f"record {index}: expected a mapping or object with field {name!r}")
    return getattr(record, name)


def _frame(value: Any, name: str, index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"record {index}: {name} must be a non-empty string")
    return value.translate(_UNSAFE_FRAME_CHARS)


def _duration(value: Any, index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index}: duration_us must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index}: duration_us must be finite and non-negative")
    return round(value)
