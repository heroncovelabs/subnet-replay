"""Count free-text reject reasons by a fixed taxonomy and render sorted percentages.

Stdlib only. Each reject reason is a mapping with:

``reason``
    Non-empty string holding the free-text reject reason.
``taxonomy``
    Optional per-reason taxonomy restricting that reason's match to the named
    buckets: a single bucket name, an iterable of bucket names, a mapping of
    bucket name to case-insensitive keywords, or an iterable of
    ``(bucket, keyword)`` pairs in priority order. When it is absent the
    taxonomy passed to :func:`count_reject_reasons` (or the built-in
    :data:`DEFAULT_TAXONOMY`) applies.

A reason is normalized to a :class:`RejectBucket`: its lower-cased, whitespace
collapsed text is checked against the taxonomy's keywords in order and the
first match wins. ``timeout``, ``timed out``, ``deadline exceeded`` and
``rate limit`` always classify as ``timeout``, and a reason matching nothing
is :data:`OTHER`.

:func:`count_reject_reasons` validates its inputs, consumes ``reasons`` once
and returns one :class:`RejectBucket` per non-empty bucket in descending count
order with ties broken by ascending bucket name. Percentages are rounded to
:data:`PERCENT_PLACES` decimal places and always sum to ``100.0``. Empty input
returns an empty list. :func:`render_reject_reason_markdown` and
:func:`render_reject_reason_percentages` render the same buckets as a Markdown
table and as sorted ``"bucket: NN.N%"`` lines.

Identical inputs always yield identical output and inputs are never mutated.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CONFLICT",
    "DEFAULT_BUCKET_KEYWORDS",
    "DEFAULT_KEYWORDS",
    "DEFAULT_TAXONOMY",
    "DEFAULT_TITLE",
    "GRADING_MISMATCH",
    "INVALID_DELIVERY",
    "OTHER",
    "PERCENT_PLACES",
    "TAXONOMY",
    "TAXONOMY_BUCKETS",
    "TEST_FAILURE",
    "TIMEOUT",
    "TIMEOUT_KEYWORDS",
    "RejectBucket",
    "count_reject_reasons",
    "normalize_reject_reason",
    "render_reject_reason_markdown",
    "render_reject_reason_percentages",
]

TEST_FAILURE = "test failure"
CONFLICT = "conflict"
TIMEOUT = "timeout"
GRADING_MISMATCH = "grading mismatch"
INVALID_DELIVERY = "invalid delivery"
OTHER = "other"

TAXONOMY_BUCKETS = (
    TEST_FAILURE,
    CONFLICT,
    TIMEOUT,
    GRADING_MISMATCH,
    INVALID_DELIVERY,
    OTHER,
)

#: Percentage rounding step: shares are rounded to one decimal place.
PERCENT_PLACES = 1

#: Built-in case-insensitive keywords per bucket, in priority order.
DEFAULT_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    TEST_FAILURE: (
        "test failure",
        "tests failed",
        "test failed",
        "failing test",
        "assertionerror",
        "assertion failed",
        "pytest",
        "exit code 1",
    ),
    CONFLICT: (
        "merge conflict",
        "conflict",
        "already merged",
        "duplicate",
    ),
    TIMEOUT: (
        "timeout",
        "timed out",
        "time out",
        "deadline exceeded",
        "took too long",
        "rate limit",
    ),
    GRADING_MISMATCH: (
        "grading mismatch",
        "grade mismatch",
        "grader mismatch",
        "grading",
        "grader",
        "score mismatch",
        "rubric mismatch",
        "judge mismatch",
        "criterion unmet",
        "criteria unmet",
    ),
    INVALID_DELIVERY: (
        "invalid delivery",
        "invalid submission",
        "invalid bundle",
        "invalid artifact",
        "invalid package",
        "malformed",
        "missing file",
        "missing artifact",
        "missing delivery",
        "corrupt",
        "empty delivery",
    ),
}

#: The built-in taxonomy: a priority-ordered ``keyword -> bucket`` mapping
#: built from :data:`DEFAULT_KEYWORDS`.
DEFAULT_TAXONOMY: Mapping[str, str] = {
    keyword: bucket for bucket, keywords in DEFAULT_KEYWORDS.items() for keyword in keywords
}

#: The built-in taxonomy in the ``bucket -> keywords`` form (a copy so
#: callers can safely extend it).
DEFAULT_BUCKET_KEYWORDS: Mapping[str, tuple[str, ...]] = dict(DEFAULT_KEYWORDS)

#: Alternative name for :data:`DEFAULT_TAXONOMY`.
TAXONOMY = DEFAULT_TAXONOMY

#: Keywords that always classify as :data:`TIMEOUT`.
TIMEOUT_KEYWORDS: tuple[str, ...] = (
    "timeout",
    "timed out",
    "time out",
    "deadline exceeded",
    "rate limit",
)

DEFAULT_TITLE = "Reject reasons by taxonomy"


@dataclass(frozen=True)
class RejectBucket:
    """Reject reasons normalized to one taxonomy bucket, and their share.

    ``bucket`` is the canonical bucket name, ``count`` the number of matched
    reasons and ``percentage`` the rounded percentage share of the total
    (``0.0`` when the total is zero).
    """

    bucket: str
    count: int
    percentage: float

    def __post_init__(self) -> None:
        if not isinstance(self.bucket, str) or self.bucket not in TAXONOMY_BUCKETS:
            raise ValueError(f"bucket must be one of {TAXONOMY_BUCKETS}, got {self.bucket!r}")
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise TypeError(f"count must be an int, got {self.count!r}")
        if self.count < 0:
            raise ValueError(f"count must be >= 0, got {self.count!r}")
        if isinstance(self.percentage, bool) or not isinstance(self.percentage, (int, float)):
            raise TypeError(f"percentage must be a number, got {self.percentage!r}")
        if not math.isfinite(self.percentage) or self.percentage < 0:
            raise ValueError(f"percentage must be finite and >= 0, got {self.percentage!r}")
        object.__setattr__(self, "percentage", float(self.percentage))

    @property
    def name(self) -> str:
        """Alias for :attr:`bucket`."""
        return self.bucket

    @property
    def percent(self) -> float:
        """Alias for :attr:`percentage`."""
        return self.percentage

    @property
    def share(self) -> float:
        """Alias for :attr:`percentage`."""
        return self.percentage

    def __iter__(self):
        """Unpack as ``(bucket, count, percentage)``."""
        yield self.bucket
        yield self.count
        yield self.percentage

    def __getitem__(self, index: int) -> Any:
        """Index into ``(bucket, count, percentage)``."""
        return (self.bucket, self.count, self.percentage)[index]

    def __len__(self) -> int:
        return 3

    def to_dict(self) -> dict[str, Any]:
        """Return the bucket as a JSON-compatible mapping."""
        return {"bucket": self.bucket, "count": self.count, "percentage": self.percentage}


def normalize_reject_reason(reason: str, *, taxonomy: Any = None) -> str:
    """Return the taxonomy bucket name for a free-text ``reason``.

    The reason is lower-cased and whitespace is collapsed before matching.
    ``taxonomy`` is any form accepted by :func:`count_reject_reasons` and
    defaults to the built-in taxonomy. Raises :class:`TypeError` for a
    non-string reason or a malformed taxonomy and :class:`ValueError` for a
    blank reason or a bucket name outside :data:`TAXONOMY_BUCKETS`.
    """
    if not isinstance(reason, str):
        raise TypeError(f"reason must be a string, got {type(reason).__name__}")
    text = " ".join(reason.split()).lower()
    if not text:
        raise ValueError("reason must be a non-empty string")
    return _classify_text(text, _resolve_taxonomy(taxonomy))


def count_reject_reasons(reasons: Iterable[Any], *, taxonomy: Any = None) -> list[RejectBucket]:
    """Count free-text ``reasons`` by taxonomy bucket, sorted for rendering.

    ``reasons`` is an iterable of mappings (or objects with matching
    attributes) each carrying a ``reason`` string and an optional per-reason
    ``taxonomy``. ``taxonomy`` is the fallback taxonomy shared by reasons
    without their own; it may be a mapping of bucket name to an iterable of
    case-insensitive keywords, an iterable of ``(bucket, keyword)`` pairs in
    priority order, or an iterable naming only the allowed buckets. The
    built-in :data:`DEFAULT_TAXONOMY` applies when it is ``None``.

    Empty input returns an empty list; otherwise every bucket in
    :data:`TAXONOMY_BUCKETS` with a count above zero is returned, highest
    count first and ties broken by ascending bucket name. Percentages are
    rounded to :data:`PERCENT_PLACES` decimal places and always add up to
    ``100.0``.

    Raises :class:`TypeError` when ``reasons`` is not an iterable of mappings
    or a taxonomy is malformed and :class:`ValueError` for a blank or missing
    reason or a bucket name outside :data:`TAXONOMY_BUCKETS`.
    """
    if reasons is None or isinstance(reasons, (str, bytes, Mapping)):
        raise TypeError(f"reasons must be an iterable of mappings, got {type(reasons).__name__}")
    fallback = _resolve_taxonomy(taxonomy)

    counts: dict[str, int] = {bucket: 0 for bucket in TAXONOMY_BUCKETS}
    total = 0
    for index, item in enumerate(reasons):
        reason, local = _reason_fields(item, index)
        if reason is None or not reason.strip():
            raise ValueError(f"reason {index}: reason must be a non-empty string")
        text = " ".join(reason.split()).lower()
        terms = fallback if local is None else _resolve_taxonomy(local, f"reason {index}: taxonomy ")
        counts[_classify_text(text, terms)] += 1
        total += 1
    if total == 0:
        return []
    return _ranked_buckets(counts, total)


def render_reject_reason_percentages(buckets: Iterable[RejectBucket]) -> str:
    """Render ``buckets`` as sorted ``"bucket: NN.N%"`` lines ending with a newline.

    Lines are sorted by descending percentage with ties broken by ascending
    bucket name (the order returned by :func:`count_reject_reasons`); an
    empty iterable renders ``""``. Raises :class:`TypeError` when an item is
    not a :class:`RejectBucket`.
    """
    items = _validated_buckets(buckets)
    ordered = sorted(items, key=lambda item: (-item.percentage, item.bucket))
    lines = [f"{item.bucket}: {item.percentage:.{PERCENT_PLACES}f}%" for item in ordered]
    return "".join(line + "\n" for line in lines)


def render_reject_reason_markdown(buckets: Iterable[RejectBucket], *, title: str = DEFAULT_TITLE) -> str:
    """Render ``buckets`` as a Markdown table ending with a newline.

    ``title`` heads a single ``##`` section. Rows are sorted by descending
    percentage with ties broken by ascending bucket name (the order returned
    by :func:`count_reject_reasons`) and show the bucket name, its count and
    its percentage. Raises :class:`TypeError` for a non-string title or a
    non-bucket item.
    """
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    items = sorted(_validated_buckets(buckets), key=lambda item: (-item.percentage, item.bucket))
    lines = [f"## {_escape(title)}", ""]
    if not items:
        lines.append("_No reject reasons._")
        return "\n".join(lines) + "\n"
    lines += ["| Bucket | Count | Share |", "| --- | ---: | ---: |"]
    for item in items:
        lines.append(f"| {_escape(item.bucket)} | {item.count} | {item.percentage:.{PERCENT_PLACES}f}% |")
    return "\n".join(lines) + "\n"


def _validated_buckets(buckets: Iterable[RejectBucket]) -> list[RejectBucket]:
    if buckets is None or isinstance(buckets, (str, bytes, RejectBucket)):
        raise TypeError(f"buckets must be an iterable of RejectBucket, got {type(buckets).__name__}")
    items = list(buckets)
    for item in items:
        if not isinstance(item, RejectBucket):
            raise TypeError(f"expected RejectBucket, got {type(item).__name__}")
    return items


def _resolve_taxonomy(taxonomy: Any, prefix: str = "taxonomy ") -> tuple[tuple[str, str], ...]:
    """Validate ``taxonomy`` and return its ``(term, bucket)`` pairs in match order.

    A term is matched as a case-insensitive substring of the normalized
    reason. Accepted forms are:

    * ``None`` or :data:`DEFAULT_TAXONOMY`: the built-in keywords;
    * a ``bucket -> keywords`` mapping (keys are bucket names; values are a
      keyword string or an iterable of keyword strings), in mapping order
      (:data:`DEFAULT_BUCKET_KEYWORDS` is this form);
    * a sequence of bucket names: :data:`DEFAULT_KEYWORDS` for those buckets
      in :data:`TAXONOMY_BUCKETS` order;
    * a sequence of ``(bucket, keyword)`` pairs in priority order (a
      ``(keyword, bucket)`` sequence also works when no second item names a
      bucket);
    * a single bucket name: matching limited to that bucket's keywords.
    """
    if taxonomy is None or taxonomy is DEFAULT_TAXONOMY:
        return tuple(DEFAULT_TAXONOMY.items())
    if isinstance(taxonomy, str):
        bucket = _check_bucket(taxonomy, f"{prefix}bucket ")
        return tuple((word, bucket) for word in DEFAULT_KEYWORDS.get(bucket, ()))
    if isinstance(taxonomy, bytes):
        raise TypeError(
            f"{prefix}must be a mapping or an iterable of buckets/pairs, got {type(taxonomy).__name__}"
        )

    if isinstance(taxonomy, Mapping):
        if not taxonomy:
            raise ValueError(f"{prefix}must contain at least one bucket")
        return _resolve_bucket_keywords(list(taxonomy.items()), prefix)

    if not isinstance(taxonomy, Iterable):
        raise TypeError(
            f"{prefix}must be a mapping or an iterable of buckets/pairs, got {type(taxonomy).__name__}"
        )

    entries = list(taxonomy)
    if not entries:
        raise ValueError(f"{prefix}must contain at least one bucket")
    if all(isinstance(entry, str) for entry in entries):
        return _resolve_bucket_names(entries, prefix)

    for position, entry in enumerate(entries):
        if not _looks_like_pair(entry):
            raise TypeError(f"{prefix}entry {position} must be a (bucket, keyword) pair, got {entry!r}")
    return _resolve_pairs(entries, prefix)


def _is_bucket_name(value: Any) -> bool:
    return isinstance(value, str) and value in TAXONOMY_BUCKETS


def _looks_like_pair(entry: Any) -> bool:
    return not isinstance(entry, (str, bytes, Mapping)) and isinstance(entry, Iterable)


def _resolve_bucket_names(names: list[str], prefix: str) -> tuple[tuple[str, str], ...]:
    """Expand bucket names to their :data:`DEFAULT_KEYWORDS` in bucket order."""
    resolved: list[str] = []
    for position, entry in enumerate(names):
        bucket = _check_bucket(entry, f"{prefix}entry {position}")
        if bucket not in resolved:
            resolved.append(bucket)
    terms: list[tuple[str, str]] = []
    for bucket in TAXONOMY_BUCKETS:
        if bucket in resolved:
            terms.extend((word, bucket) for word in DEFAULT_KEYWORDS.get(bucket, ()))
    return tuple(terms)


def _resolve_bucket_keywords(entries: list[tuple[Any, Any]], prefix: str) -> tuple[tuple[str, str], ...]:
    """Expand a ``bucket -> keywords`` mapping into ``(term, bucket)`` pairs."""
    terms: list[tuple[str, str]] = []
    for position, (bucket, keywords) in enumerate(entries):
        bucket = _check_bucket(bucket, f"{prefix}entry {position}")
        for word in _keyword_words(keywords, f"{prefix}entry {position}"):
            terms.append((_normalize_term(word, f"{prefix}entry {position}"), bucket))
    return tuple(terms)


def _resolve_pairs(entries: Iterable[Any], prefix: str) -> tuple[tuple[str, str], ...]:
    """Normalize ``(bucket, keyword)`` or ``(keyword, bucket)`` pairs in order."""
    items = list(entries)
    fields_list: list[list[Any]] = []
    for position, entry in enumerate(items):
        fields = list(entry)
        if len(fields) != 2:
            raise ValueError(f"{prefix}entry {position} must be a two-item pair, got {entry!r}")
        fields_list.append(fields)

    first_is_bucket = any(_is_bucket_name(fields[0]) for fields in fields_list)
    last_is_bucket = any(_is_bucket_name(fields[1]) for fields in fields_list)
    if first_is_bucket and last_is_bucket:
        raise ValueError(f"{prefix}entries must consistently be (bucket, keyword) or (keyword, bucket) pairs")
    if last_is_bucket:
        fields_list = [[fields[1], fields[0]] for fields in fields_list]
    elif not first_is_bucket:
        raise ValueError(f"{prefix}entries must name a bucket in every pair")
    return tuple(
        (
            _normalize_term(fields[1], f"{prefix}entry {position}"),
            _check_bucket(fields[0], f"{prefix}entry {position}"),
        )
        for position, fields in enumerate(fields_list)
    )


def _keyword_words(keywords: Any, context: str) -> tuple[str, ...]:
    if isinstance(keywords, str):
        return (keywords,)
    if isinstance(keywords, bytes) or not isinstance(keywords, Iterable):
        raise TypeError(f"{context}: keywords must be strings, got {type(keywords).__name__}")
    words = tuple(keywords)
    if not words:
        raise ValueError(f"{context}: keywords must not be empty")
    return words


def _check_bucket(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context}: bucket must be a string, got {type(value).__name__}")
    if value not in TAXONOMY_BUCKETS:
        raise ValueError(f"{context}: bucket must be one of {TAXONOMY_BUCKETS}, got {value!r}")
    return value


def _normalize_term(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context}: keyword must be a string, got {type(value).__name__}")
    term = " ".join(value.split()).lower()
    if not term:
        raise ValueError(f"{context}: keyword must not be blank")
    return term


def _classify_text(text: str, terms: tuple[tuple[str, str], ...]) -> str:
    """Return the bucket for normalized ``text``; timeout keywords win first."""
    for keyword in TIMEOUT_KEYWORDS:
        if keyword in text:
            return TIMEOUT
    for term, bucket in terms:
        if term in text:
            return bucket
    return OTHER


def _reason_fields(item: Any, index: int) -> tuple[str | None, Any]:
    if isinstance(item, Mapping):
        reason = item.get("reason")
        local = item.get("taxonomy")
    else:
        reason = getattr(item, "reason", None)
        local = getattr(item, "taxonomy", None)
    if reason is None:
        return None, local
    if not isinstance(reason, str):
        raise TypeError(f"reason {index}: reason must be a string, got {type(reason).__name__}")
    return reason, local


def _ranked_buckets(counts: Mapping[str, int], total: int) -> list[RejectBucket]:
    ranked = sorted(
        ((bucket, counts[bucket]) for bucket in TAXONOMY_BUCKETS if counts[bucket] > 0),
        key=lambda item: (-item[1], item[0]),
    )
    shares = _shares([count for _, count in ranked], total)
    return [RejectBucket(bucket, count, share) for (bucket, count), share in zip(ranked, shares)]


def _shares(counts: list[int], total: int) -> list[float]:
    """Return percentages rounded to :data:`PERCENT_PLACES` that sum to 100.0.

    Leftover tenths from rounding go to the buckets with the largest rounding
    error first (ties broken by the earlier, larger bucket), so the printed
    shares always add up to exactly ``100.0``.
    """
    scale = 10 ** PERCENT_PLACES
    raw = [100.0 * count / total for count in counts]
    units = [round(value * scale) for value in raw]
    left = scale * 100 - sum(units)
    if left:
        sign = 1 if left > 0 else -1
        by_error = sorted(
            range(len(raw)),
            key=lambda position: (-sign * (raw[position] * scale - units[position]), position),
        )
        for position in by_error:
            if left == 0:
                break
            if sign < 0 and units[position] == 0:
                continue
            units[position] += sign
            left -= sign
    return [unit / scale for unit in units]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
