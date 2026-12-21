"""Diff two versions of a benchmark evaluation suite (stdlib only).

A suite is a mapping holding:

``version``
    Non-empty str label for the suite version, for example the public repo
    release tag or the private repo Graded snapshot it was exported from.
``cases``
    A sequence of test case mappings. Each case has a non-empty str
    ``case_id`` (unique within its suite), optional ``tags`` (a sequence of
    non-empty str used to group coverage) and any other JSON-compatible fields
    (prompt, expected output, grader settings, ...).

:func:`diff_eval_suites` compares a ``before`` suite against an ``after``
suite and reports:

``added``
    Case ids present only in ``after``.
``removed``
    Case ids present only in ``before``.
``mutated``
    Case ids present in both whose content differs, with the sorted names of
    the changed fields and a content fingerprint for each side.
``coverage``
    Per-tag case counts in both versions (untagged cases count under
    ``"(untagged)"``).

Every list in the result is sorted, so identical inputs always produce
identical JSON and Markdown.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["SuiteCoverageDiff", "diff_eval_suites", "format_suite_diff_md"]

UNTAGGED = "(untagged)"
SIGN_OFF = "The Ormas team"

_RESERVED_FIELDS = ("case_id",)


@dataclasses.dataclass(frozen=True)
class SuiteCoverageDiff:
    """Added, removed and mutated test cases between two suite versions."""

    before_version: str
    after_version: str
    added: tuple[str, ...]
    removed: tuple[str, ...]
    mutated: tuple[dict[str, Any], ...]
    unchanged_count: int
    coverage: tuple[dict[str, Any], ...]

    @property
    def has_changes(self) -> bool:
        """True when any case was added, removed or mutated."""
        return bool(self.added or self.removed or self.mutated)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict of the diff."""
        return {
            "before_version": self.before_version,
            "after_version": self.after_version,
            "has_changes": self.has_changes,
            "added": list(self.added),
            "removed": list(self.removed),
            "mutated": [
                {**change, "changed_fields": list(change["changed_fields"])} for change in self.mutated
            ],
            "unchanged_count": self.unchanged_count,
            "coverage": [dict(row) for row in self.coverage],
        }

    def to_json(self) -> str:
        """Return the diff as indented, key-sorted JSON ending with a newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def diff_eval_suites(before: Mapping[str, Any], after: Mapping[str, Any]) -> SuiteCoverageDiff:
    """Compare ``after`` against ``before`` and report case-level changes.

    Raises :class:`TypeError` or :class:`ValueError` for malformed suites.
    """
    before_version, before_cases = _parse_suite(before, "before")
    after_version, after_cases = _parse_suite(after, "after")

    mutated = []
    unchanged = 0
    for case_id in sorted(before_cases.keys() & after_cases.keys()):
        old, new = before_cases[case_id], after_cases[case_id]
        old_print, new_print = _fingerprint(old), _fingerprint(new)
        if old_print == new_print:
            unchanged += 1
            continue
        changed = sorted(
            field for field in old.keys() | new.keys()
            if field not in old or field not in new or _canonical(old[field]) != _canonical(new[field])
        )
        mutated.append({
            "case_id": case_id,
            "changed_fields": tuple(changed),
            "before_fingerprint": old_print,
            "after_fingerprint": new_print,
        })

    return SuiteCoverageDiff(
        before_version=before_version,
        after_version=after_version,
        added=tuple(sorted(after_cases.keys() - before_cases.keys())),
        removed=tuple(sorted(before_cases.keys() - after_cases.keys())),
        mutated=tuple(mutated),
        unchanged_count=unchanged,
        coverage=_coverage(before_cases, after_cases),
    )


def format_suite_diff_md(diff: SuiteCoverageDiff) -> str:
    """Render ``diff`` as a deterministic Markdown report."""
    if not isinstance(diff, SuiteCoverageDiff):
        raise TypeError(f"diff must be a SuiteCoverageDiff, got {type(diff).__name__}")
    lines = [
        "# Evaluation Suite Coverage Diff",
        "",
        f"**Versions:** `{diff.before_version}` -> `{diff.after_version}`",
        "",
        f"- Added: {len(diff.added)}",
        f"- Removed: {len(diff.removed)}",
        f"- Mutated: {len(diff.mutated)}",
        f"- Unchanged: {diff.unchanged_count}",
        "",
        "## Added cases",
        "",
        _names(diff.added),
        "",
        "## Removed cases",
        "",
        _names(diff.removed),
        "",
        "## Mutated cases",
        "",
    ]
    if diff.mutated:
        lines += ["| Case | Changed fields |", "| --- | --- |"]
        lines += [_row(m["case_id"], ", ".join(m["changed_fields"])) for m in diff.mutated]
    else:
        lines.append("None.")

    lines += ["", "## Coverage by tag", ""]
    if diff.coverage:
        lines += ["| Tag | Before | After | Delta |", "| --- | --- | --- | --- |"]
        lines += [
            _row(c["tag"], str(c["before"]), str(c["after"]), f"{c['delta']:+}") for c in diff.coverage
        ]
    else:
        lines.append("No cases.")
    lines += ["", f"_{SIGN_OFF}_"]
    return "\n".join(lines) + "\n"


def _parse_suite(suite: Any, label: str) -> tuple[str, dict[str, dict[str, Any]]]:
    if not isinstance(suite, Mapping):
        raise TypeError(f"{label} suite must be a mapping, got {type(suite).__name__}")
    version = suite.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError(f"{label} suite: version must be a non-empty str")
    raw_cases = suite.get("cases", ())
    if isinstance(raw_cases, (str, bytes)) or not isinstance(raw_cases, Sequence):
        raise TypeError(f"{label} suite: cases must be a sequence of mappings")
    cases: dict[str, dict[str, Any]] = {}
    for index, case in enumerate(raw_cases):
        where = f"{label} case {index}"
        if not isinstance(case, Mapping):
            raise TypeError(f"{where}: must be a mapping")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"{where}: case_id must be a non-empty str")
        if case_id in cases:
            raise ValueError(f"{where}: duplicate case_id {case_id!r}")
        fields: dict[str, Any] = {}
        for field, value in case.items():
            if not isinstance(field, str):
                raise ValueError(f"{where}: field names must be str")
            if field in _RESERVED_FIELDS:
                continue
            try:
                _canonical(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{where}: field {field!r} is not JSON-compatible") from exc
            fields[field] = value
        _validate_tags(fields.get("tags", ()), where)
        cases[case_id] = fields
    return version, cases


def _validate_tags(tags: Any, where: str) -> None:
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
        raise TypeError(f"{where}: tags must be a sequence of str")
    for tag in tags:
        if not isinstance(tag, str) or not tag:
            raise ValueError(f"{where}: tags must be non-empty str")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(fields: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(fields).encode("utf-8")).hexdigest()


def _tag_counts(cases: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for fields in cases.values():
        for tag in sorted(set(fields.get("tags", ()))) or [UNTAGGED]:
            counts[tag] = counts.get(tag, 0) + 1
    return counts


def _coverage(
    before_cases: Mapping[str, Mapping[str, Any]],
    after_cases: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    old, new = _tag_counts(before_cases), _tag_counts(after_cases)
    rows = []
    for tag in sorted(old.keys() | new.keys()):
        before, after = old.get(tag, 0), new.get(tag, 0)
        rows.append({"tag": tag, "before": before, "after": after, "delta": after - before})
    return tuple(rows)


def _row(*cells: str) -> str:
    return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"


def _names(names: Sequence[str]) -> str:
    return ", ".join(f"`{name}`" for name in names) if names else "None."
