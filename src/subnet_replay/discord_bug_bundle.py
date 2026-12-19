"""Shareable Discord bug-report bundle for a replay trace (stdlib only).

:func:`build_discord_bug_bundle` packages trace records into one folder that
can be zipped and dropped into a Discord support channel:

``trace.redacted.jsonl``
    Every record after :class:`~subnet_replay.redactor.TraceRedactor`, as
    compact key-sorted JSON lines. Only redacted data reaches any artifact.
``discord_snippet.md``
    A concise troubleshooting message (at most :data:`DISCORD_SNIPPET_LIMIT`
    characters) summarizing record, error and subnet counts plus the first
    failing steps, ready to paste into a Discord message.
``viewer.html``
    A self-contained HTML page listing every redacted record; it has no
    scripts or external resources, so it opens offline in any browser.
``manifest.json``
    The SHA-256 of each artifact above.

Every artifact is rendered in memory before anything is written, the target
directory must be missing or empty, and the same inputs always produce
byte-identical bundles.
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .redactor import TraceRedactor

__all__ = [
    "DISCORD_SNIPPET_LIMIT",
    "MANIFEST_FILE",
    "SNIPPET_FILE",
    "TRACE_FILE",
    "VIEWER_FILE",
    "DiscordBugBundle",
    "build_discord_bug_bundle",
    "render_discord_snippet",
    "render_viewer_html",
]

TRACE_FILE = "trace.redacted.jsonl"
SNIPPET_FILE = "discord_snippet.md"
VIEWER_FILE = "viewer.html"
MANIFEST_FILE = "manifest.json"

DISCORD_SNIPPET_LIMIT = 1500
DEFAULT_TITLE = "Subnet Replay Bug Report"

# Failing steps listed individually in the snippet; the rest are counted.
_MAX_LISTED_FAILURES = 10
_MAX_FIELD_CHARS = 80
_ELLIPSIS = "…"
# A zero-width space after "@" stops Discord from resolving @everyone/@here mentions.
_DEFUSED_AT = "@" + chr(0x200B)
_WHITESPACE = re.compile(r"\s+")


@dataclasses.dataclass(frozen=True)
class DiscordBugBundle:
    """Where the bundle was written, its snippet, and the SHA-256 of each artifact."""

    output_dir: Path
    record_count: int
    error_count: int
    snippet: str
    files: dict[str, str]


def build_discord_bug_bundle(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | os.PathLike[str],
    *,
    title: str = DEFAULT_TITLE,
    salt: str = "",
    redact_hotkeys: bool = False,
    max_snippet_chars: int = DISCORD_SNIPPET_LIMIT,
) -> DiscordBugBundle:
    """Redact ``records`` and write the trace, snippet, viewer and manifest into ``output_dir``.

    ``salt`` and ``redact_hotkeys`` configure the redactor, which also scrubs
    ``title``. Raises :class:`TypeError` for non-mapping records or values the
    redactor cannot inspect, and :class:`FileExistsError` when ``output_dir``
    is not a missing or empty directory.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    redactor = TraceRedactor(salt=salt, redact_hotkeys=redact_hotkeys)
    redacted = [redactor.redact(record) for record in _validate_records(records)]
    safe_title = redactor.redact_text(title)
    target = Path(output_dir)
    _require_clean_dir(target)

    snippet = render_discord_snippet(redacted, title=safe_title, max_chars=max_snippet_chars)
    artifacts = {
        TRACE_FILE: "".join(_dumps_compact(record) + "\n" for record in redacted),
        SNIPPET_FILE: snippet + "\n",
        VIEWER_FILE: render_viewer_html(redacted, title=safe_title),
    }
    encoded = {name: text.encode("utf-8") for name, text in artifacts.items()}
    files = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(encoded.items())}
    manifest = {"record_count": len(redacted), "files": files}
    encoded[MANIFEST_FILE] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")

    target.mkdir(parents=True, exist_ok=True)
    for name, data in encoded.items():
        (target / name).write_bytes(data)
    return DiscordBugBundle(
        output_dir=target,
        record_count=len(redacted),
        error_count=sum(1 for record in redacted if _is_error(record)),
        snippet=snippet,
        files=files,
    )


def render_discord_snippet(
    records: Iterable[Mapping[str, Any]],
    *,
    title: str = DEFAULT_TITLE,
    max_chars: int = DISCORD_SNIPPET_LIMIT,
) -> str:
    """Return a Discord-ready summary of ``records`` no longer than ``max_chars``.

    Records are not redacted here; pass already redacted records. Values are
    flattened to one line, backticks are neutralized and ``@`` mentions are
    defused so the snippet cannot ping anyone or break its own formatting.
    When failing steps do not fit, trailing ones are replaced by a count.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise TypeError("max_chars must be an int")
    if not 1 <= max_chars <= DISCORD_SNIPPET_LIMIT:
        raise ValueError(f"max_chars must be between 1 and {DISCORD_SNIPPET_LIMIT}")
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    rows = _validate_records(records)
    failures = [(index, row) for index, row in enumerate(rows, start=1) if _is_error(row)]
    subnets = sorted({row["subnet_uid"] for row in rows if _is_int(row.get("subnet_uid"))})
    latency = sum(value for value in (_latency(row) for row in rows) if value is not None)

    stats = [_plural(len(rows), "record"), _plural(len(failures), "error")]
    if subnets:
        stats.append("subnets " + ", ".join(str(uid) for uid in subnets))
    stats.append(f"{latency:.1f} ms total")
    head = [f"**{_clean(title) or DEFAULT_TITLE}**", "`" + " | ".join(stats) + "`"]
    head.append("Failing steps:" if failures else "No failing steps recorded.")
    items = [_failure_line(index, row) for index, row in failures[:_MAX_LISTED_FAILURES]]
    tail = [f"Attached: `{TRACE_FILE}` (redacted trace), `{VIEWER_FILE}` (open offline in a browser)."]

    shown = len(items)
    while True:
        lines = head + items[:shown]
        if shown < len(failures):
            lines.append(f"- {_ELLIPSIS} and {len(failures) - shown} more")
        text = "\n".join(lines + tail)
        if len(text) <= max_chars or shown == 0:
            break
        shown -= 1
    if len(text) > max_chars:
        text = text[: max_chars - 1] + _ELLIPSIS
    return text


def render_viewer_html(records: Iterable[Mapping[str, Any]], *, title: str = DEFAULT_TITLE) -> str:
    """Return a static, script-free HTML page listing every record.

    Each row shows the subnet, operation, status and latency, with the full
    record as pretty-printed JSON in an expandable block. Error rows are
    highlighted. Every value passes through :func:`html.escape`.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    rows = _validate_records(records)
    errors = sum(1 for row in rows if _is_error(row))
    body = []
    for index, row in enumerate(rows, start=1):
        latency = _latency(row)
        row_class = ' class="error"' if _is_error(row) else ""
        cells = [
            str(index),
            _escape(row.get("subnet_uid", "")),
            _escape(row.get("operation", "")),
            _escape(row.get("status_code", "")),
            "" if latency is None else f"{latency:.1f}",
        ]
        details = _escape(json.dumps(row, sort_keys=True, indent=2, ensure_ascii=False, default=repr))
        body.append(
            f"<tr{row_class}>"
            + "".join(f"<td>{cell}</td>" for cell in cells)
            + f"<td><details><summary>record</summary><pre>{details}</pre></details></td></tr>"
        )
    escaped_title = _escape(title)
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            f"<title>{escaped_title}</title>",
            "<style>",
            "body{font-family:sans-serif;margin:1.5rem}",
            "table{border-collapse:collapse;width:100%}",
            "th,td{border:1px solid #ccc;padding:.3rem .5rem;text-align:left;vertical-align:top}",
            "tr.error td{background:#fde2e2}",
            "pre{margin:0;white-space:pre-wrap}",
            "</style>",
            "</head>",
            "<body>",
            f"<h1>{escaped_title}</h1>",
            f"<p>{_plural(len(rows), 'record')}, {_plural(errors, 'error')}. Secrets were redacted before export.</p>",
            "<table>",
            "<thead><tr><th>#</th><th>Subnet</th><th>Operation</th><th>Status</th>"
            "<th>Latency (ms)</th><th>Details</th></tr></thead>",
            "<tbody>",
            *body,
            "</tbody>",
            "</table>",
            "</body>",
            "</html>",
            "",
        ]
    )


def _validate_records(records: Any) -> list[Mapping[str, Any]]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"records must be an iterable of mappings, got {type(records).__name__}")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index}: expected a mapping, got {type(row).__name__}")
    return rows


def _require_clean_dir(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir():
        raise FileExistsError(f"output path {str(path)!r} exists and is not a directory")
    if any(path.iterdir()):
        raise FileExistsError(f"output directory {str(path)!r} is not empty")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_error(row: Mapping[str, Any]) -> bool:
    status = row.get("status_code")
    return (_is_int(status) and status >= 400) or bool(row.get("error"))


def _latency(row: Mapping[str, Any]) -> float | None:
    value = row.get("latency_ms")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _failure_line(index: int, row: Mapping[str, Any]) -> str:
    parts = [f"- #{index}"]
    if "subnet_uid" in row:
        parts.append(f"subnet {_clean(row['subnet_uid'])}")
    if "operation" in row:
        parts.append(f"`{_clean(row['operation'])}`")
    if "status_code" in row:
        parts.append(f"→ {_clean(row['status_code'])}")
    latency = _latency(row)
    if latency is not None:
        parts.append(f"({latency:.1f} ms)")
    line = " ".join(parts)
    if row.get("error"):
        line += f": {_clean(row['error'])}"
    return line


def _clean(value: Any) -> str:
    """Flatten ``value`` to one short line that cannot break Discord markdown or ping anyone."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)
    text = _WHITESPACE.sub(" ", text).strip().replace("`", "'").replace("@", _DEFUSED_AT)
    if len(text) > _MAX_FIELD_CHARS:
        text = text[: _MAX_FIELD_CHARS - 1] + _ELLIPSIS
    return text


def _escape(value: Any) -> str:
    return html.escape(value if isinstance(value, str) else str(value))


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _dumps_compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
