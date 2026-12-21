"""Golden replay output hash verifier (pure Python standard library).

A replay output is a JSON-native value: ``null``, ``bool``, ``int``, a finite
``float``, ``str``, a ``list``/``tuple`` or a ``Mapping`` with string keys.
This module normalizes a replay output to canonical JSON, hashes it with
SHA-256 and compares that digest against a golden digest. When the outputs
disagree, the exact field-level differences are reported.

Canonical JSON normalization
----------------------------
:func:`normalize_canonical_json` turns a replay output into plain JSON data:

* Mapping keys are sorted and kept verbatim. Non-string mapping keys are
  rejected so the sort is always well defined.
* Sequence order is preserved and tuples become lists. A string is always
  text and never iterated as a sequence of characters.
* Every line of text has trailing whitespace stripped (``"a  \\nb\\n"``
  becomes ``"a\\nb"``). A text that parses as a JSON object, array or string
  literal is replaced by the canonical JSON of the parsed value, so
  ``'{"b": 1, "a": 2}'`` normalizes like ``{"a": 2, "b": 1}``. Embedded JSON
  is text: it normalizes to canonical JSON *text* and is never expanded into
  containers. String values inside that embedded JSON follow the same text
  rule, so ``'{"a": "{\\"b\\": 1}"}'`` normalizes to ``'{"a":"{\\"b\\":1}"}'``.
  Other text is kept as stripped.
* ``-0.0`` normalizes to ``0``. ``NaN``, ``Infinity`` and ``-Infinity`` are
  rejected.
* Sets, bytes, arbitrary objects and cyclic structures are rejected.

The canonical JSON text uses sorted keys, ``","`` and ``":"`` separators and
UTF-8 text without ASCII escaping, the same layout as
:func:`subnet_replay.golden.build_golden_snapshot`. :func:`canonical_json`
returns that text and :func:`canonical_hash` returns the lowercase hex SHA-256
of its UTF-8 encoding. Identical inputs always produce identical results and
no input is mutated.

Numbers are written as parsed: ``1`` stays ``1`` and ``1.0`` stays ``1.0``, so
the two spellings have different digests. The field-level diff compares
integer-valued numbers as equal, so a field holding ``1`` against one holding
``1.0`` is not reported as changed.

Verification
------------
:func:`build_golden_snapshot` returns a golden snapshot for an output::

    {
        "version": 1,
        "algorithm": "sha256",
        "ignore_fields": ["duration_ms", "timestamp_utc"],
        "digest": "9f86d081...",
        "output": {"status": "ok"},
    }

``output`` is the normalized output with the ignored top-level fields removed
and ``digest`` is the :func:`canonical_hash` of that output.

:func:`verify_replay_output` compares a candidate output against a golden
snapshot and returns a :class:`GoldenHashVerification`. The candidate is
normalized with the snapshot's ``ignore_fields`` and any ``volatile_keys``
removed, then hashed; ``ok`` is ``True`` exactly when the digest equals the
snapshot digest. When the snapshot carries an ``output``, the verification
also lists the top-level fields that are ``missing`` from the candidate,
``unexpected`` in it or ``changed``, with one :class:`FieldDiff` per differing
leaf inside a missing, unexpected or changed field. Ignored fields are never
reported: they were removed from both sides before the comparison.

A field path is a tuple of string keys and ``int`` indexes. :func:`format_path`
renders it as dotted text such as ``steps[2].status``; ``"."`` denotes the
root value. Diffs are sorted by key name and then by index, so they never
depend on input order. When the golden snapshot ``output`` is not a mapping,
the top-level field names stay empty and the difference is reported only in
``mismatches``.

``expected`` and ``actual`` hold the golden and candidate values, ``None`` for
the absent side of a missing or unexpected field. ``expected_text`` and
``actual_text`` hold their compact canonical JSON previews, truncated to
:data:`DIFF_TEXT_LIMIT` characters, and are ``None`` for the absent side.

Errors
------
:class:`CanonicalJsonError` (a :class:`TypeError`) is raised for outputs that
cannot be normalized. :class:`TypeError` is raised for a malformed golden
snapshot container, a non-string field name or a ``digest`` value of the
wrong type; :class:`ValueError` is raised for an invalid digest, an
unsupported ``version`` or ``algorithm``, or a snapshot ``output`` that does
not hash to the snapshot ``digest``.

Terminology
-----------
A golden snapshot may name its origin under ``source``: ``"public repo"``,
``"private repo"`` or ``"Graded"``. The label is informational and
:func:`verify_replay_output` treats every golden snapshot the same way.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_IGNORE_FIELDS",
    "DIFF_TEXT_LIMIT",
    "GOLDEN_ALGORITHM",
    "GOLDEN_VERSION",
    "CanonicalJsonError",
    "FieldDiff",
    "GoldenHashVerification",
    "build_golden_snapshot",
    "canonical_hash",
    "canonical_json",
    "format_path",
    "is_valid_digest",
    "normalize_canonical_json",
    "verify_replay_output",
]

#: Version written into golden snapshots by :func:`build_golden_snapshot`.
GOLDEN_VERSION = 1

#: The only digest algorithm supported by this module.
GOLDEN_ALGORITHM = "sha256"

#: Top-level replay fields ignored unless the caller passes ``ignore_fields``.
DEFAULT_IGNORE_FIELDS = ("duration_ms", "timestamp_utc")

#: Maximum length of each side of a textual :class:`FieldDiff`.
DIFF_TEXT_LIMIT = 80

_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_MISSING = object()
_JSON_PREFIXES = ("{", "[", '"')
_JSON_LITERALS = ("true", "false", "null")


class CanonicalJsonError(TypeError):
    """Raised when a replay output cannot be normalized to canonical JSON."""


@dataclass(frozen=True)
class FieldDiff:
    """One differing leaf between a candidate field and its golden counterpart.

    ``kind`` is ``"missing"`` (absent from the candidate), ``"unexpected"``
    (absent from the golden) or ``"changed"`` (both present, different).
    ``path`` is a tuple of string keys and ``int`` indexes. ``expected`` and
    ``actual`` are the golden and candidate values, ``None`` for the absent
    side; ``expected_text`` and ``actual_text`` are their canonical JSON
    previews, also ``None`` for the absent side.
    """

    path: tuple[str | int, ...]
    kind: str
    expected: Any
    actual: Any
    expected_text: str | None
    actual_text: str | None

    @property
    def path_text(self) -> str:
        """The :attr:`path` as dotted text; ``"."`` denotes the root value."""
        return format_path(self.path)

    def to_dict(self) -> dict[str, Any]:
        """Return the difference as a JSON-compatible dict with a fixed key order."""
        return {
            "path": self.path_text,
            "kind": self.kind,
            "expected": self.expected,
            "actual": self.actual,
            "expected_text": self.expected_text,
            "actual_text": self.actual_text,
        }


@dataclass(frozen=True)
class GoldenHashVerification:
    """Outcome of :func:`verify_replay_output`.

    ``ok`` is ``True`` exactly when the candidate digest equals the golden
    digest. ``missing``, ``unexpected`` and ``changed`` are sorted top-level
    field names, filled from the snapshot ``output`` when it carries a mapping
    and empty otherwise. ``mismatches`` holds one :class:`FieldDiff` per
    differing leaf inside a missing, unexpected or changed field, or per
    differing leaf when the snapshot ``output`` is not a mapping.
    """

    ok: bool
    expected_digest: str
    actual_digest: str
    algorithm: str
    ignore_fields: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    mismatches: tuple[FieldDiff, ...] = ()

    @property
    def digest_matches(self) -> bool:
        """Whether the candidate digest equals the golden digest."""
        return self.actual_digest == self.expected_digest

    @property
    def mismatch_count(self) -> int:
        """The number of mismatched top-level fields."""
        return len(self.missing) + len(self.unexpected) + len(self.changed)

    def to_dict(self) -> dict[str, Any]:
        """Return the verification as a JSON-compatible dict with a fixed key order."""
        return {
            "ok": self.ok,
            "algorithm": self.algorithm,
            "expected_digest": self.expected_digest,
            "actual_digest": self.actual_digest,
            "digest_matches": self.digest_matches,
            "ignore_fields": list(self.ignore_fields),
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "changed": list(self.changed),
            "mismatch_count": self.mismatch_count,
            "mismatches": [mismatch.to_dict() for mismatch in self.mismatches],
        }

    def to_json(self) -> str:
        """Return the verification as indented, key-sorted JSON ending with a newline."""
        return _dumps(self.to_dict(), indent=2) + "\n"


def normalize_canonical_json(value: Any, *, volatile_keys: Iterable[str] = ()) -> Any:
    """Return the canonical JSON data for replay output ``value``.

    Mapping keys are sorted, sequences keep their order and trailing
    whitespace is stripped from every line of text (see the module docstring).
    The names in ``volatile_keys`` are dropped from the top level only.
    Raises :class:`CanonicalJsonError` for values that cannot be represented
    as canonical JSON. The input is never mutated.
    """
    keys = _volatile_key_set(volatile_keys)
    return _normalize(_scrub(value, keys, "/", set()))


def canonical_json(value: Any, *, volatile_keys: Iterable[str] = ()) -> str:
    """Return the canonical JSON text of replay output ``value``.

    The text has sorted keys, ``","`` and ``":"`` separators and UTF-8 text
    without ASCII escaping. Raises :class:`CanonicalJsonError` for values
    :func:`normalize_canonical_json` rejects.
    """
    return _dumps(normalize_canonical_json(value, volatile_keys=volatile_keys))


def canonical_hash(value: Any, *, volatile_keys: Iterable[str] = ()) -> str:
    """Return the lowercase hex SHA-256 of the canonical JSON of ``value``.

    Raises :class:`CanonicalJsonError` for values
    :func:`normalize_canonical_json` rejects.
    """
    return _sha256(canonical_json(value, volatile_keys=volatile_keys))


def is_valid_digest(digest: Any) -> bool:
    """Whether ``digest`` is a 64-character lowercase hex SHA-256 string."""
    return isinstance(digest, str) and _DIGEST_PATTERN.fullmatch(digest) is not None


def format_path(path: Sequence[str | int]) -> str:
    """Render ``path`` as dotted text; ``"."`` denotes the root value.

    String keys are joined with ``"."`` and indexes are shown as ``"[i]"``, so
    ``("steps", 2, "status")`` renders as ``"steps[2].status"`` and a leading
    index renders as ``"[0]"``. Raises :class:`TypeError` for a segment that
    is not a ``str`` or an ``int`` (``bool`` rejected).
    """
    if not path:
        return "."
    parts: list[str] = []
    for segment in path:
        if isinstance(segment, bool):
            raise TypeError(f"path segments must be str or int, got {segment!r}")
        if isinstance(segment, int):
            parts.append(f"[{segment}]")
        elif isinstance(segment, str):
            parts.append(("." if parts else "") + segment)
        else:
            raise TypeError(
                f"path segments must be str or int, got {type(segment).__name__}"
            )
    return "".join(parts)


def build_golden_snapshot(
    output: Any,
    *,
    ignore_fields: Iterable[str] = DEFAULT_IGNORE_FIELDS,
    volatile_keys: Iterable[str] = (),
    digest: str | Callable[[str], str] | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Build a golden snapshot for replay ``output``.

    The snapshot is a dict with ``version`` (:data:`GOLDEN_VERSION`),
    ``algorithm`` (:data:`GOLDEN_ALGORITHM`), the sorted ``ignore_fields``, the
    ``digest``, the normalized ``output`` with the ignored top-level fields
    removed, and ``source`` when given (``"public repo"``, ``"private repo"``
    or ``"Graded"``). The digest is the :func:`canonical_hash` of the
    normalized output.

    ``digest`` may be supplied to pin a known digest, either as a
    64-character hex string or as a callable that receives the computed digest
    and returns the digest to record; a string must match the computed digest.

    Raises :class:`CanonicalJsonError` for outputs that cannot be normalized,
    :class:`TypeError` for a non-string field name or ``source`` and
    :class:`ValueError` for an invalid or contradictory ``digest``.
    """
    ignored = _name_tuple(ignore_fields, "ignore_fields")
    keys = _volatile_key_set(volatile_keys)
    scrubbed = _scrub(output, keys | frozenset(ignored), "/", set())
    normalized = _normalize(scrubbed)
    computed = _sha256(_dumps(normalized))
    if digest is not None:
        if callable(digest):
            supplied = digest(computed)
            if not isinstance(supplied, str):
                raise TypeError(
                    f"digest callable must return a string, got {type(supplied).__name__}"
                )
            final = supplied
        else:
            final = _check_digest(digest, "digest")
        if final != computed:
            raise ValueError(
                f"digest {final!r} does not match the canonical output digest {computed!r}"
            )
    else:
        final = computed
    snapshot: dict[str, Any] = {
        "version": GOLDEN_VERSION,
        "algorithm": GOLDEN_ALGORITHM,
        "ignore_fields": list(ignored),
        "digest": final,
        "output": normalized,
    }
    if source is not None:
        if not isinstance(source, str):
            raise TypeError(f"source must be a string, got {type(source).__name__}")
        snapshot["source"] = source
    return snapshot


def verify_replay_output(
    output: Any,
    golden: Mapping[str, Any],
    *,
    volatile_keys: Iterable[str] = (),
) -> GoldenHashVerification:
    """Verify replay ``output`` against the golden snapshot ``golden``.

    ``golden`` is a mapping with a ``digest`` and optionally ``version``,
    ``algorithm``, ``ignore_fields``, the informational ``source`` label and
    an expected ``output``. ``ignore_fields`` defaults to
    :data:`DEFAULT_IGNORE_FIELDS`.

    The candidate is normalized with the snapshot ``ignore_fields`` and the
    given ``volatile_keys`` removed. Returns a
    :class:`GoldenHashVerification` whose ``ok`` compares the digests; when the
    snapshot carries an ``output`` the result also reports field-level
    differences.

    Raises :class:`CanonicalJsonError` when ``output`` cannot be normalized,
    :class:`TypeError` for a malformed golden snapshot or field names and
    :class:`ValueError` for an invalid digest, an unsupported ``version`` or
    ``algorithm``, or a snapshot ``output`` that does not hash to its digest.
    """
    extra = _volatile_key_set(volatile_keys)
    spec = _parse_golden(golden)
    removed = frozenset(spec["ignore_fields"]) | extra
    normalized = _normalize(_scrub(output, removed, "/", set()))
    actual_digest = _sha256(_dumps(normalized))

    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    mismatches: list[FieldDiff] = []
    expected_output = spec["output"]
    if expected_output is not _MISSING:
        if isinstance(expected_output, dict) and isinstance(normalized, dict):
            missing, unexpected, changed, mismatches = _field_diff(expected_output, normalized)
        elif not _json_equal(expected_output, normalized):
            mismatches = _diff_values((), expected_output, normalized)

    return GoldenHashVerification(
        ok=actual_digest == spec["digest"],
        expected_digest=spec["digest"],
        actual_digest=actual_digest,
        algorithm=spec["algorithm"],
        ignore_fields=spec["ignore_fields"],
        missing=missing,
        unexpected=unexpected,
        changed=changed,
        mismatches=tuple(mismatches),
    )


# --- normalization ---------------------------------------------------------


def _scrub(value: Any, removed: frozenset[str], path: str, active: set[int]) -> Any:
    """Validate ``value`` as JSON data, dropping top-level names in ``removed`` first.

    Containers become ``dict``/``list``. Names in ``removed`` are skipped
    before their value is validated, so a removed field may hold a value of
    any type (including non-JSON objects) without being rejected. Raises
    :class:`CanonicalJsonError` for non-JSON values, non-finite floats,
    non-string mapping keys and cyclic structures.
    """
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in active:
            raise CanonicalJsonError(f"{path}: cyclic structure cannot be normalized")
        active.add(marker)
        try:
            for key in value:
                if not isinstance(key, str):
                    raise CanonicalJsonError(
                        f"{path}: mapping keys must be str, got {type(key).__name__} ({key!r})"
                    )
            return {
                key: _scrub(value[key], frozenset(), f"{path}.{key}", active)
                for key in value
                if key not in removed
            }
        finally:
            active.discard(marker)
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in active:
            raise CanonicalJsonError(f"{path}: cyclic structure cannot be normalized")
        active.add(marker)
        try:
            return [
                _scrub(item, frozenset(), f"{path}[{i}]", active)
                for i, item in enumerate(value)
            ]
        finally:
            active.discard(marker)
    return _check_scalar(value, path)


def _check_scalar(value: Any, path: str) -> Any:
    """Return a JSON scalar unchanged; reject non-JSON values and non-finite floats."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(
                f"{path}: non-finite float {value!r} cannot be represented in canonical JSON"
            )
        return value
    raise CanonicalJsonError(f"{path}: value of type {type(value).__name__} is not JSON-native")


def _normalize(value: Any) -> Any:
    """Normalize scrubbed JSON data: sort keys, drop ``-0.0`` signs, canonicalize text."""
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        return 0 if value == 0.0 else value
    if isinstance(value, str):
        return _normalize_text(value)
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    return {key: _normalize(value[key]) for key in sorted(value)}


def _normalize_text(text: str) -> str:
    """Strip trailing whitespace per line; canonicalize text that parses as JSON.

    A text whose stripped form parses as a JSON object, array or string
    literal is replaced by the canonical JSON of the parsed value. Strings
    nested inside that JSON are canonicalized as text too, one level deep per
    JSON level: each string value is itself parsed when it holds a JSON
    object, array or string literal, and so on until a string is not JSON.
    Text is never expanded into a container value.
    """
    stripped = "\n".join(line.rstrip() for line in text.splitlines())
    candidate = stripped.strip()
    if not candidate:
        return stripped
    if candidate[0] not in _JSON_PREFIXES and candidate not in _JSON_LITERALS:
        return stripped
    try:
        parsed = json.loads(candidate)
    except ValueError:
        return stripped
    if isinstance(parsed, float) and not math.isfinite(parsed):
        return stripped
    return _dumps(_normalize(parsed))


def _dumps(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- golden snapshot parsing ------------------------------------------------


def _parse_golden(golden: Any) -> dict[str, Any]:
    if not isinstance(golden, Mapping):
        raise TypeError(f"golden snapshot must be a mapping, got {type(golden).__name__}")
    if "digest" not in golden:
        raise ValueError("golden snapshot is missing 'digest'")
    digest = _check_digest(golden["digest"], "golden snapshot digest")

    version = golden.get("version", GOLDEN_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"golden snapshot version must be an int, got {version!r}")
    if version != GOLDEN_VERSION:
        raise ValueError(
            f"unsupported golden snapshot version {version!r}; expected {GOLDEN_VERSION}"
        )

    algorithm = golden.get("algorithm", GOLDEN_ALGORITHM)
    if not isinstance(algorithm, str):
        raise TypeError(
            f"golden snapshot algorithm must be a string, got {type(algorithm).__name__}"
        )
    if algorithm != GOLDEN_ALGORITHM:
        raise ValueError(
            f"unsupported golden snapshot algorithm {algorithm!r}; expected {GOLDEN_ALGORITHM!r}"
        )

    source = golden.get("source")
    if source is not None and not isinstance(source, str):
        raise TypeError(
            f"golden snapshot source must be a string, got {type(source).__name__}"
        )

    ignored = _name_tuple(
        golden.get("ignore_fields", DEFAULT_IGNORE_FIELDS), "golden snapshot ignore_fields"
    )
    expected_output = golden.get("output", _MISSING)
    if expected_output is not _MISSING:
        scrubbed = _scrub(expected_output, frozenset(ignored), "golden snapshot output", set())
        expected_output = _normalize(scrubbed)
        computed = _sha256(_dumps(expected_output))
        if computed != digest:
            raise ValueError(
                "golden snapshot output does not match its digest: "
                f"output hashes to {computed!r}, digest is {digest!r}"
            )

    return {
        "digest": digest,
        "algorithm": algorithm,
        "ignore_fields": ignored,
        "output": expected_output,
    }


def _check_digest(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string, got {type(value).__name__}")
    if not is_valid_digest(value):
        raise ValueError(f"{label} must be 64 lowercase hex characters, got {value!r}")
    return value


def _name_tuple(value: Any, label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{label} must be an iterable of strings, got {type(value).__name__}")
    names: list[str] = []
    for name in value:
        if not isinstance(name, str):
            raise TypeError(f"{label} must contain only str, got {type(name).__name__}")
        names.append(name)
    return tuple(sorted(set(names)))


def _volatile_key_set(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    return frozenset(_name_tuple(value, "volatile_keys"))


# --- field-level differences ------------------------------------------------


def _field_diff(
    expected: dict[str, Any], actual: dict[str, Any]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], list[FieldDiff]]:
    """Diff two normalized top-level mappings into name lists and leaf diffs."""
    missing = tuple(sorted(name for name in expected if name not in actual))
    unexpected = tuple(sorted(name for name in actual if name not in expected))
    changed = tuple(
        sorted(
            name
            for name in expected
            if name in actual and not _json_equal(expected[name], actual[name])
        )
    )
    mismatches: list[FieldDiff] = []
    for name in sorted(set(expected) | set(actual)):
        if name in missing:
            mismatches.append(_leaf((name,), "missing", expected[name], None))
        elif name in unexpected:
            mismatches.append(_leaf((name,), "unexpected", None, actual[name]))
        elif name in changed:
            mismatches.extend(_diff_values((name,), expected[name], actual[name]))
    return missing, unexpected, changed, mismatches


def _diff_values(
    path: tuple[str | int, ...], expected: Any, actual: Any
) -> list[FieldDiff]:
    if _json_equal(expected, actual):
        return []
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs: list[FieldDiff] = []
        for name in sorted(set(expected) | set(actual)):
            child = path + (name,)
            if name not in actual:
                diffs.append(_leaf(child, "missing", expected[name], None))
            elif name not in expected:
                diffs.append(_leaf(child, "unexpected", None, actual[name]))
            else:
                diffs.extend(_diff_values(child, expected[name], actual[name]))
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        diffs = []
        for index in range(max(len(expected), len(actual))):
            child = path + (index,)
            if index >= len(actual):
                diffs.append(_leaf(child, "missing", expected[index], None))
            elif index >= len(expected):
                diffs.append(_leaf(child, "unexpected", None, actual[index]))
            else:
                diffs.extend(_diff_values(child, expected[index], actual[index]))
        return diffs
    return [_leaf(path, "changed", expected, actual)]


def _leaf(
    path: tuple[str | int, ...], kind: str, expected: Any, actual: Any
) -> FieldDiff:
    return FieldDiff(
        path=path,
        kind=kind,
        expected=expected,
        actual=actual,
        expected_text=None if kind == "unexpected" else _preview(expected),
        actual_text=None if kind == "missing" else _preview(actual),
    )


def _preview(value: Any) -> str:
    text = _dumps(value)
    if len(text) > DIFF_TEXT_LIMIT:
        return text[: DIFF_TEXT_LIMIT - 3] + "..."
    return text


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two canonical JSON values; integer-valued numbers compare equal."""
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return False
