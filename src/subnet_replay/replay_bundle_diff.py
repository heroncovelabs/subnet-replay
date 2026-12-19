"""Diff two redacted replay bundles and flag regressions (stdlib only).

A bundle is a mapping holding:

``steps``
    A sequence of step mappings. Each step has a non-empty str ``step`` id
    (unique within its bundle), an int ``status_code``, a finite non-negative
    ``latency_ms`` and optionally a ``verifier`` outcome (a str such as
    ``"pass"`` or ``"fail"``, or ``None`` when the step was not verified).
``artifacts``
    Optional mapping of emitted artifact name to its content hash (non-empty
    str, for example a SHA-256 hex digest).

Bundles are expected to be redacted already; only the fields above are read.
:func:`diff_replay_bundles` compares a candidate bundle against a baseline and
flags these regressions:

``step_missing``
    A baseline step is absent from the candidate.
``status``
    A step whose baseline ``status_code`` was below 400 now has ``>= 400``.
``latency_p95``
    The nearest-rank p95 of all candidate step latencies exceeds the baseline
    p95 by more than ``p95_regression_pct`` percent (a zero baseline regresses
    on any positive candidate p95).
``verifier``
    A step that passed verification (``"pass"``) no longer does.
``artifact_changed`` / ``artifact_missing``
    A baseline artifact hash differs in, or is absent from, the candidate.

Every list in the summary is sorted by step or artifact name, so identical
inputs always produce identical JSON and Markdown.
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["BundleDiffSummary", "diff_replay_bundles", "format_bundle_diff_md"]

VERIFIER_PASS = "pass"

STEP_MISSING = "step_missing"
STATUS = "status"
LATENCY_P95 = "latency_p95"
VERIFIER = "verifier"
ARTIFACT_CHANGED = "artifact_changed"
ARTIFACT_MISSING = "artifact_missing"

# Rounding applied to derived floats so subtraction noise never leaks into output.
_ROUND_DIGITS = 6


@dataclasses.dataclass(frozen=True)
class BundleDiffSummary:
    """Differences between a baseline and a candidate replay bundle."""

    steps_added: tuple[str, ...]
    steps_removed: tuple[str, ...]
    status_changes: tuple[dict[str, Any], ...]
    latency: dict[str, Any]
    verifier_changes: tuple[dict[str, Any], ...]
    artifacts_added: tuple[str, ...]
    artifacts_removed: tuple[str, ...]
    artifacts_changed: tuple[dict[str, Any], ...]
    regressions: tuple[dict[str, Any], ...]

    @property
    def passed(self) -> bool:
        """True when no regression was flagged."""
        return not self.regressions

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict of the summary."""
        return {
            "passed": self.passed,
            "steps_added": list(self.steps_added),
            "steps_removed": list(self.steps_removed),
            "status_changes": [dict(change) for change in self.status_changes],
            "latency": {**self.latency, "steps": [dict(step) for step in self.latency["steps"]]},
            "verifier_changes": [dict(change) for change in self.verifier_changes],
            "artifacts": {
                "added": list(self.artifacts_added),
                "removed": list(self.artifacts_removed),
                "changed": [dict(change) for change in self.artifacts_changed],
            },
            "regressions": [dict(regression) for regression in self.regressions],
        }

    def to_json(self) -> str:
        """Return the summary as indented, key-sorted JSON ending with a newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def diff_replay_bundles(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    p95_regression_pct: float = 20.0,
) -> BundleDiffSummary:
    """Compare ``candidate`` against ``baseline`` and flag regressions.

    Raises :class:`TypeError` or :class:`ValueError` for malformed bundles or
    an invalid ``p95_regression_pct``.
    """
    if isinstance(p95_regression_pct, bool) or not isinstance(p95_regression_pct, (int, float)):
        raise TypeError(f"p95_regression_pct must be a number, got {p95_regression_pct!r}")
    if not math.isfinite(p95_regression_pct) or p95_regression_pct < 0:
        raise ValueError(f"p95_regression_pct must be finite and >= 0, got {p95_regression_pct!r}")

    base_steps, base_artifacts = _parse_bundle(baseline, "baseline")
    cand_steps, cand_artifacts = _parse_bundle(candidate, "candidate")
    shared = sorted(base_steps.keys() & cand_steps.keys())
    regressions: list[dict[str, Any]] = []

    steps_removed = sorted(base_steps.keys() - cand_steps.keys())
    regressions += [{"kind": STEP_MISSING, "name": step} for step in steps_removed]

    status_changes = []
    for step in shared:
        before, after = base_steps[step]["status_code"], cand_steps[step]["status_code"]
        if before != after:
            status_changes.append({"step": step, "baseline": before, "candidate": after})
            if before < 400 <= after:
                regressions.append({"kind": STATUS, "name": step, "baseline": before, "candidate": after})

    latency = _latency_diff(base_steps, cand_steps, shared, float(p95_regression_pct))
    if latency["regressed"]:
        regressions.append({
            "kind": LATENCY_P95,
            "name": "p95_latency_ms",
            "baseline": latency["baseline_p95_ms"],
            "candidate": latency["candidate_p95_ms"],
        })

    verifier_changes = []
    for step in shared:
        before, after = base_steps[step]["verifier"], cand_steps[step]["verifier"]
        if before != after:
            verifier_changes.append({"step": step, "baseline": before, "candidate": after})
            if before == VERIFIER_PASS:
                regressions.append({"kind": VERIFIER, "name": step, "baseline": before, "candidate": after})

    artifacts_removed = sorted(base_artifacts.keys() - cand_artifacts.keys())
    artifacts_changed = []
    for name in sorted(base_artifacts.keys() & cand_artifacts.keys()):
        before, after = base_artifacts[name], cand_artifacts[name]
        if before != after:
            artifacts_changed.append({"artifact": name, "baseline": before, "candidate": after})
            regressions.append({"kind": ARTIFACT_CHANGED, "name": name, "baseline": before, "candidate": after})
    regressions += [{"kind": ARTIFACT_MISSING, "name": name} for name in artifacts_removed]

    return BundleDiffSummary(
        steps_added=tuple(sorted(cand_steps.keys() - base_steps.keys())),
        steps_removed=tuple(steps_removed),
        status_changes=tuple(status_changes),
        latency=latency,
        verifier_changes=tuple(verifier_changes),
        artifacts_added=tuple(sorted(cand_artifacts.keys() - base_artifacts.keys())),
        artifacts_removed=tuple(artifacts_removed),
        artifacts_changed=tuple(artifacts_changed),
        regressions=tuple(regressions),
    )


def format_bundle_diff_md(summary: BundleDiffSummary) -> str:
    """Render ``summary`` as a deterministic Markdown report."""
    if not isinstance(summary, BundleDiffSummary):
        raise TypeError(f"summary must be a BundleDiffSummary, got {type(summary).__name__}")
    latency = summary.latency
    lines = [
        "# Replay Bundle Diff",
        "",
        f"**Verdict:** {'PASS' if summary.passed else 'FAIL'} ({len(summary.regressions)} regression(s))",
        "",
        "## Regressions",
        "",
    ]
    if summary.regressions:
        lines += ["| Kind | Name | Baseline | Candidate |", "| --- | --- | --- | --- |"]
        lines += [
            _row(r["kind"], r["name"], _value(r.get("baseline")), _value(r.get("candidate")))
            for r in summary.regressions
        ]
    else:
        lines.append("None.")

    lines += ["", "## Steps", ""]
    lines.append(f"- Added: {_names(summary.steps_added)}")
    lines.append(f"- Removed: {_names(summary.steps_removed)}")

    lines += ["", "## Status codes", ""]
    lines += _change_table("Step", "step", summary.status_changes)

    lines += ["", "## Latency", ""]
    delta = latency["p95_delta_pct"]
    lines.append(
        f"- p95: {_value(latency['baseline_p95_ms'])} ms -> {_value(latency['candidate_p95_ms'])} ms"
        f" ({'n/a' if delta is None else f'{delta:+}%'}; threshold {latency['threshold_pct']}%)"
    )
    if latency["steps"]:
        lines += ["", "| Step | Baseline ms | Candidate ms | Delta ms |", "| --- | --- | --- | --- |"]
        lines += [
            _row(s["step"], _value(s["baseline_ms"]), _value(s["candidate_ms"]), f"{s['delta_ms']:+}")
            for s in latency["steps"]
        ]

    lines += ["", "## Verifier outcomes", ""]
    lines += _change_table("Step", "step", summary.verifier_changes)

    lines += ["", "## Artifacts", ""]
    lines.append(f"- Added: {_names(summary.artifacts_added)}")
    lines.append(f"- Removed: {_names(summary.artifacts_removed)}")
    lines.append("")
    lines += _change_table("Artifact", "artifact", summary.artifacts_changed)
    return "\n".join(lines) + "\n"


def _parse_bundle(bundle: Any, label: str) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    if not isinstance(bundle, Mapping):
        raise TypeError(f"{label} bundle must be a mapping, got {type(bundle).__name__}")
    raw_steps = bundle.get("steps", ())
    if isinstance(raw_steps, (str, bytes)) or not isinstance(raw_steps, Sequence):
        raise TypeError(f"{label} bundle: steps must be a sequence of mappings")
    steps: dict[str, dict[str, Any]] = {}
    for index, step in enumerate(raw_steps):
        where = f"{label} step {index}"
        if not isinstance(step, Mapping):
            raise TypeError(f"{where}: must be a mapping")
        name = step.get("step")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: step must be a non-empty str")
        if name in steps:
            raise ValueError(f"{where}: duplicate step {name!r}")
        status = step.get("status_code")
        if isinstance(status, bool) or not isinstance(status, int):
            raise ValueError(f"{where}: status_code must be an int")
        latency = step.get("latency_ms")
        if isinstance(latency, bool) or not isinstance(latency, (int, float)):
            raise ValueError(f"{where}: latency_ms must be a number")
        if not math.isfinite(latency) or latency < 0:
            raise ValueError(f"{where}: latency_ms must be finite and non-negative")
        verifier = step.get("verifier")
        if verifier is not None and not isinstance(verifier, str):
            raise ValueError(f"{where}: verifier must be a str or None")
        steps[name] = {"status_code": status, "latency_ms": float(latency), "verifier": verifier}

    raw_artifacts = bundle.get("artifacts", {})
    if not isinstance(raw_artifacts, Mapping):
        raise TypeError(f"{label} bundle: artifacts must be a mapping of name to hash")
    artifacts: dict[str, str] = {}
    for name, digest in raw_artifacts.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} bundle: artifact names must be non-empty str")
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"{label} artifact {name!r}: hash must be a non-empty str")
        artifacts[name] = digest
    return steps, artifacts


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _latency_diff(
    base_steps: Mapping[str, Mapping[str, Any]],
    cand_steps: Mapping[str, Mapping[str, Any]],
    shared: list[str],
    threshold_pct: float,
) -> dict[str, Any]:
    base_p95 = _p95([step["latency_ms"] for step in base_steps.values()])
    cand_p95 = _p95([step["latency_ms"] for step in cand_steps.values()])
    delta_pct = None
    regressed = False
    if base_p95 is not None and cand_p95 is not None:
        if base_p95 > 0:
            delta_pct = round((cand_p95 - base_p95) / base_p95 * 100, _ROUND_DIGITS)
        regressed = cand_p95 > base_p95 * (1 + threshold_pct / 100)
    steps = []
    for step in shared:
        before, after = base_steps[step]["latency_ms"], cand_steps[step]["latency_ms"]
        steps.append({
            "step": step,
            "baseline_ms": before,
            "candidate_ms": after,
            "delta_ms": round(after - before, _ROUND_DIGITS),
        })
    return {
        "baseline_p95_ms": base_p95,
        "candidate_p95_ms": cand_p95,
        "p95_delta_pct": delta_pct,
        "threshold_pct": threshold_pct,
        "regressed": regressed,
        "steps": steps,
    }


def _change_table(heading: str, key: str, changes: Sequence[Mapping[str, Any]]) -> list[str]:
    if not changes:
        return ["No changes."]
    lines = [f"| {heading} | Baseline | Candidate |", "| --- | --- | --- |"]
    lines += [_row(c[key], _value(c["baseline"]), _value(c["candidate"])) for c in changes]
    return lines


def _row(*cells: str) -> str:
    return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"


def _value(value: Any) -> str:
    return "-" if value is None else str(value)


def _names(names: Sequence[str]) -> str:
    return ", ".join(f"`{name}`" for name in names) if names else "none"
