"""Static HTML gallery index of redacted replay traces (stdlib only).

Each :class:`GalleryEntry` describes one already-redacted replay trace: its id,
a verdict (``"accepted"`` or ``"rejected"``), its duration in milliseconds and
optionally a subnet uid and a short summary. :func:`render_trace_gallery_html`
renders the entries as one self-contained HTML page:

* every entry shows a verdict badge and a duration bar scaled to the slowest
  entry in the gallery;
* "All / Accepted / Rejected" filter buttons hide entries by verdict using pure
  CSS (radio inputs and ``:checked`` selectors), so the page needs no
  JavaScript, stylesheets, fonts or images from anywhere else;
* all user-supplied text is HTML-escaped, including quotes.

Entries keep their input order and identical inputs always render
byte-identical output.
"""
from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Iterable

__all__ = ["VERDICTS", "GalleryEntry", "render_trace_gallery_html"]

VERDICTS = ("accepted", "rejected")


@dataclass(frozen=True)
class GalleryEntry:
    trace_id: str
    verdict: str
    duration_ms: float
    subnet_uid: int | None = None
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError(f"trace_id must be a non-empty str, got {self.trace_id!r}")
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}, got {self.verdict!r}")
        duration = self.duration_ms
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise TypeError(f"duration_ms must be a number, got {duration!r}")
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"duration_ms must be finite and >= 0, got {duration!r}")
        uid = self.subnet_uid
        if uid is not None and (isinstance(uid, bool) or not isinstance(uid, int)):
            raise TypeError(f"subnet_uid must be an int or None, got {uid!r}")
        if not isinstance(self.summary, str):
            raise TypeError(f"summary must be a str, got {self.summary!r}")


def render_trace_gallery_html(entries: Iterable[GalleryEntry], *, title: str = "Public Replay Gallery") -> str:
    """Render ``entries`` as a self-contained HTML page ending with a newline.

    Raises :class:`TypeError` if ``title`` is not a str or an entry is not a
    :class:`GalleryEntry`.
    """
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, got {title!r}")
    if entries is None or isinstance(entries, (str, bytes)):
        raise TypeError(f"entries must be an iterable of GalleryEntry, got {type(entries).__name__}")
    items = list(entries)
    for index, entry in enumerate(items):
        if not isinstance(entry, GalleryEntry):
            raise TypeError(f"entry {index} must be a GalleryEntry, got {type(entry).__name__}")

    counts = {verdict: sum(entry.verdict == verdict for entry in items) for verdict in VERDICTS}
    longest = max((entry.duration_ms for entry in items), default=0.0)
    safe_title = _esc(title)

    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{safe_title}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        f"<h1>{safe_title}</h1>",
        '<input type="radio" name="verdict" id="filter-all" checked>',
        '<input type="radio" name="verdict" id="filter-accepted">',
        '<input type="radio" name="verdict" id="filter-rejected">',
        '<nav class="filters">',
        f'<label for="filter-all">All ({len(items)})</label>',
        f'<label for="filter-accepted">Accepted ({counts["accepted"]})</label>',
        f'<label for="filter-rejected">Rejected ({counts["rejected"]})</label>',
        "</nav>",
    ]
    if items:
        lines.append('<ul class="gallery">')
        lines += [_render_entry(entry, longest) for entry in items]
        lines.append("</ul>")
    else:
        lines.append('<p class="empty">No traces to show.</p>')
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


_CSS = (
    "body{font-family:system-ui,sans-serif;margin:2rem;color:#222}"
    "input[name=verdict]{position:absolute;opacity:0}"
    ".filters label{display:inline-block;margin-right:.5rem;padding:.25rem .75rem;"
    "border:1px solid #888;border-radius:1rem;cursor:pointer}"
    "#filter-all:checked~.filters label[for=filter-all],"
    "#filter-accepted:checked~.filters label[for=filter-accepted],"
    "#filter-rejected:checked~.filters label[for=filter-rejected]{background:#222;color:#fff}"
    "#filter-accepted:checked~.gallery .verdict-rejected,"
    "#filter-rejected:checked~.gallery .verdict-accepted{display:none}"
    ".gallery{list-style:none;padding:0}"
    ".entry{margin:.75rem 0;padding:.5rem;border:1px solid #ddd;border-radius:.25rem}"
    ".badge{display:inline-block;padding:0 .5rem;border-radius:.5rem;color:#fff;font-size:.85em}"
    ".badge-accepted{background:#2e7d32}"
    ".badge-rejected{background:#c62828}"
    ".bar{height:.5rem;background:#eee;margin-top:.25rem}"
    ".bar-fill{height:100%;background:#1565c0}"
)


def _render_entry(entry: GalleryEntry, longest: float) -> str:
    percent = 100.0 * entry.duration_ms / longest if longest > 0 else 0.0
    parts = [
        f'<li class="entry verdict-{entry.verdict}">',
        f'<span class="badge badge-{entry.verdict}">{entry.verdict}</span> ',
        f'<code class="trace-id">{_esc(entry.trace_id)}</code>',
    ]
    if entry.subnet_uid is not None:
        parts.append(f' <span class="subnet">subnet {entry.subnet_uid}</span>')
    parts.append(f' <span class="duration">{entry.duration_ms:.2f} ms</span>')
    if entry.summary:
        parts.append(f'<p class="summary">{_esc(entry.summary)}</p>')
    parts.append(
        f'<div class="bar" title="{entry.duration_ms:.2f} ms">'
        f'<div class="bar-fill" style="width:{percent:.1f}%"></div></div>'
    )
    parts.append("</li>")
    return "".join(parts)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)
