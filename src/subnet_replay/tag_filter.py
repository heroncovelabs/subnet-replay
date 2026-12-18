"""Deterministic tag-based filtering and tag frequency counting (pure stdlib).

Each record is a mapping whose optional ``tags`` field holds a list, tuple,
set or frozenset of string tags. A missing or ``None`` ``tags`` field counts
as no tags. Duplicate tags within one record count once.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

__all__ = ["count_tag_frequencies", "filter_by_tags"]

_TAG_CONTAINERS = (list, tuple, set, frozenset)


def _as_records(records: Iterable[Mapping[str, Any]]) -> list[dict]:
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of trace record mappings")
    out: list[dict] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"trace record must be a mapping, got {type(record).__name__}")
        out.append(dict(record))
    return out


def _record_tags(record: Mapping[str, Any], index: int) -> frozenset[str]:
    tags = record.get("tags")
    if tags is None:
        return frozenset()
    if not isinstance(tags, _TAG_CONTAINERS):
        raise TypeError(f"record {index}: tags must be a list, tuple or set, got {type(tags).__name__}")
    for tag in tags:
        if not isinstance(tag, str):
            raise TypeError(f"record {index}: tags must be strings, got {type(tag).__name__}")
    return frozenset(tags)


def _tag_set(tags: Iterable[str] | None, name: str) -> frozenset[str]:
    if tags is None:
        return frozenset()
    if isinstance(tags, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of tags, not a string")
    out = frozenset(tags)
    for tag in out:
        if not isinstance(tag, str):
            raise TypeError(f"{name} entries must be strings, got {type(tag).__name__}")
    return out


def filter_by_tags(
    records: Iterable[Mapping[str, Any]],
    *,
    include_tags: Iterable[str] | None = None,
    exclude_tags: Iterable[str] | None = None,
    match_all: bool = True,
) -> list[dict]:
    """Return records selected by ``include_tags`` and not hit by ``exclude_tags``.

    With ``match_all`` true a record must carry every include tag; otherwise
    any one include tag suffices. ``None`` or empty ``include_tags`` keeps all
    records. A record carrying any exclude tag is dropped, even when it also
    matches ``include_tags``. Input order is preserved and the returned records
    are shallow copies, so inputs are not mutated.
    """
    include = _tag_set(include_tags, "include_tags")
    exclude = _tag_set(exclude_tags, "exclude_tags")
    result: list[dict] = []
    for index, record in enumerate(_as_records(records)):
        tags = _record_tags(record, index)
        if include:
            matched = include <= tags if match_all else not include.isdisjoint(tags)
            if not matched:
                continue
        if not exclude.isdisjoint(tags):
            continue
        result.append(record)
    return result


def count_tag_frequencies(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Return how many records carry each tag.

    Keys are ordered by descending count, then ascending tag name, so the
    result is identical regardless of tag order within records.
    """
    counts: dict[str, int] = {}
    for index, record in enumerate(_as_records(records)):
        for tag in _record_tags(record, index):
            counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
