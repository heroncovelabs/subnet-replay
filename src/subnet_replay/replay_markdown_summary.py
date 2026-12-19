"""Concise Markdown replay card for GitHub PRs and issues (stdlib only).

:func:`render_replay_card_md` summarizes one replay trace, given as a mapping
or an object with matching attributes:

``verdict``
    Required non-empty str (for example ``"pass"``); shown upper-cased.
``wall_time_ms``
    Required finite, non-negative number of milliseconds.
``checks``
    Optional iterable of mappings or objects, each with a non-empty str
    ``name`` and a non-bool int ``exit_code``; ``0`` means the check passed.
``diff``
    Optional mapping or object with non-negative int ``files_changed``,
    ``insertions`` and ``deletions``. Only these counts are rendered; paths,
    hunks and any other diff content are never read.
``artifact_digest``
    Optional SHA-256 hex digest, with or without a ``sha256:`` prefix.

The card never names a model or provider: fields such as ``model`` and
``provider`` are not rendered, and any of their str values (or str items of a
list or tuple) appearing in the verdict or a check name are replaced with
:data:`REDACTED`, case-insensitively. Non-printable characters in
user-supplied text are replaced with ``?``. Identical inputs always render
byte-identical output.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

__all__ = ["REDACTED", "render_replay_card_md"]

REDACTED = "[redacted]"
_SENSITIVE_FIELDS = ("model", "provider")
_DIFF_FIELDS = ("files_changed", "insertions", "deletions")
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_MISSING = object()


def render_replay_card_md(trace: Any) -> str:
    """Render ``trace`` as a Markdown replay card ending with a newline.

    Raises :class:`TypeError` or :class:`ValueError` for a malformed trace.
    """
    if trace is None or isinstance(trace, (str, bytes)):
        raise TypeError(f"trace must be a mapping or object, got {type(trace).__name__}")
    scrub = _scrubber(trace)
    verdict = _verdict(_required(trace, "trace", "verdict"), scrub)
    wall_time_ms = _wall_time(_required(trace, "trace", "wall_time_ms"))
    checks = _checks(_get(trace, "checks", None), scrub)
    diff = _get(trace, "diff", None)
    digest = _digest(_get(trace, "artifact_digest", None))

    lines = [
        f"### Replay card: {verdict}",
        "",
        f"- **Wall time:** {wall_time_ms / 1000:.3f} s",
        f"- **Checks:** {_checks_summary(checks)}",
        f"- **Diff (redacted):** {_diff_summary(diff)}",
        f"- **Artifact digest:** {f'`sha256:{digest}`' if digest else 'none'}",
    ]
    if checks:
        lines += ["", "| Check | Exit code |", "| --- | ---: |"]
        lines += [f"| {_md_cell(name)} | {code} |" for name, code in checks]
    return "\n".join(lines) + "\n"


def _scrubber(trace: Any) -> Any:
    names: set[str] = set()
    for field in _SENSITIVE_FIELDS:
        value = _get(trace, field, None)
        items = value if isinstance(value, (list, tuple)) else [value]
        names.update(item.strip() for item in items if isinstance(item, str) and item.strip())
    if not names:
        return lambda text: text
    # Longest first so a name containing another is redacted whole.
    pattern = re.compile("|".join(re.escape(name) for name in sorted(names, key=lambda n: (-len(n), n))), re.IGNORECASE)
    return lambda text: pattern.sub(REDACTED, text)


def _verdict(value: Any, scrub: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"trace: verdict must be a non-empty str, got {value!r}")
    return _md_cell(scrub(_clean(value.strip())).upper())


def _wall_time(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"trace: wall_time_ms must be a number, got {value!r}")
    try:
        wall_time_ms = float(value)
    except OverflowError:
        wall_time_ms = math.inf
    if not math.isfinite(wall_time_ms) or wall_time_ms < 0:
        raise ValueError(f"trace: wall_time_ms must be finite and >= 0, got {value!r}")
    return wall_time_ms


def _checks(value: Any, scrub: Any) -> list[tuple[str, int]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"trace: checks must be an iterable of mappings or objects, got {type(value).__name__}")
    checks = []
    for index, check in enumerate(value, start=1):
        label = f"check {index}"
        name = _required(check, label, "name")
        exit_code = _required(check, label, "exit_code")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label}: name must be a non-empty str, got {name!r}")
        if isinstance(exit_code, bool) or not isinstance(exit_code, int):
            raise TypeError(f"{label}: exit_code must be an int, got {exit_code!r}")
        checks.append((scrub(_clean(name.strip())), exit_code))
    return checks


def _checks_summary(checks: list[tuple[str, int]]) -> str:
    if not checks:
        return "none run"
    failed = sum(1 for _, code in checks if code != 0)
    summary = f"{len(checks) - failed}/{len(checks)} passed"
    return f"{summary}, {failed} failed" if failed else summary


def _diff_summary(diff: Any) -> str:
    if diff is None:
        return "no changes"
    files, insertions, deletions = (_count(_required(diff, "diff", field), field) for field in _DIFF_FIELDS)
    return f"{files} file{'' if files == 1 else 's'} changed, +{insertions} -{deletions}"


def _count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"diff: {field} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"diff: {field} must be >= 0, got {value!r}")
    return value


def _digest(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"trace: artifact_digest must be a str, got {value!r}")
    digest = value.strip().lower().removeprefix("sha256:")
    if not _HEX_DIGEST.fullmatch(digest):
        raise ValueError(f"trace: artifact_digest must be a SHA-256 hex digest, got {value!r}")
    return digest


def _required(source: Any, label: str, name: str) -> Any:
    value = _get(source, name)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value


def _get(source: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _clean(text: str) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
