"""Verifier check duration outlier scan using median absolute deviation (MAD).

Stdlib only. Each run is a mapping or an object with attributes:

``command``
    Non-empty regression command name, e.g. ``pytest -q tests/test_smoke.py``.
``duration_s``
    Finite, non-negative duration in seconds.

Runs are grouped per command. For each command the median and MAD of its
durations are computed and the modified z-score ``0.6745 * (x - median) / MAD``
is derived for every run. Only slow runs (score above ``threshold``) are
flagged; fast runs are never outliers. When the MAD is zero, any duration
above the median is flagged as slow with an infinite score. Commands with
fewer than ``min_samples`` runs are reported but never flagged.

Output is deterministic: commands are sorted and runs keep input order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "CommandScan",
    "OutlierRun",
    "OutlierScanReport",
    "median",
    "render_scan_markdown",
    "scan_runtime_outliers",
]

MAD_SCALE = 0.6745
DEFAULT_THRESHOLD = 3.5
DEFAULT_MIN_SAMPLES = 5


@dataclass(frozen=True)
class OutlierRun:
    """A slow run flagged for a command."""

    index: int
    duration_s: float
    score: float


@dataclass(frozen=True)
class CommandScan:
    """Duration statistics and flagged runs of one command."""

    command: str
    samples: int
    median_s: float
    mad_s: float
    outliers: tuple[OutlierRun, ...]
    evaluated: bool


@dataclass(frozen=True)
class OutlierScanReport:
    """Scan result over all commands."""

    threshold: float
    min_samples: int
    commands: tuple[CommandScan, ...]

    @property
    def total_runs(self) -> int:
        """Return the number of scanned runs."""
        return sum(item.samples for item in self.commands)

    @property
    def outlier_count(self) -> int:
        """Return the number of flagged runs."""
        return sum(len(item.outliers) for item in self.commands)


def median(values: Iterable[float]) -> float:
    """Return the median of ``values``; raises :class:`ValueError` if empty."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("median requires at least one value")
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def scan_runtime_outliers(
    runs: Iterable[Any],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> OutlierScanReport:
    """Flag slow runs per command using the modified z-score.

    Raises :class:`TypeError` or :class:`ValueError` for malformed runs or
    invalid ``threshold`` / ``min_samples``.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"threshold must be a number, got {threshold!r}")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError(f"min_samples must be an integer, got {min_samples!r}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be at least 1, got {min_samples!r}")

    grouped: dict[str, list[float]] = {}
    for index, run in enumerate(runs):
        command, duration = _parse(run, index)
        grouped.setdefault(command, []).append(duration)

    scans = []
    for command in sorted(grouped):
        durations = grouped[command]
        center = median(durations)
        mad = median(abs(value - center) for value in durations)
        evaluated = len(durations) >= min_samples
        outliers: list[OutlierRun] = []
        if evaluated:
            for index, value in enumerate(durations):
                score = _score(value, center, mad)
                if score > threshold:
                    outliers.append(OutlierRun(index, value, score))
        scans.append(CommandScan(command, len(durations), center, mad, tuple(outliers), evaluated))
    return OutlierScanReport(float(threshold), min_samples, tuple(scans))


def render_scan_markdown(report: OutlierScanReport) -> str:
    """Render an :class:`OutlierScanReport` as Markdown."""
    lines = [
        "# Verifier runtime outlier scan",
        "",
        f"- Runs: {report.total_runs}",
        f"- Slow outliers: {report.outlier_count}",
        f"- Threshold: {report.threshold:g}",
        f"- Minimum samples: {report.min_samples}",
        "",
        "## Commands",
        "",
    ]
    if not report.commands:
        lines.append("_None._")
    else:
        lines.append("| Command | Samples | Median (s) | MAD (s) | Slow outliers |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in report.commands:
            status = str(len(item.outliers)) if item.evaluated else "n/a (too few samples)"
            lines.append(
                f"| {_escape(item.command)} | {item.samples} | {item.median_s:.3f} | {item.mad_s:.3f} | {status} |"
            )
    lines += ["", "## Flagged runs", ""]
    flagged = [(item.command, run) for item in report.commands for run in item.outliers]
    if not flagged:
        lines.append("_None._")
    else:
        lines.append("| Command | Run | Duration (s) | Score |")
        lines.append("| --- | --- | --- | --- |")
        for command, run in flagged:
            score = "inf" if math.isinf(run.score) else f"{run.score:.2f}"
            lines.append(f"| {_escape(command)} | {run.index} | {run.duration_s:.3f} | {score} |")
    return "\n".join(lines) + "\n"


def _score(value: float, center: float, mad: float) -> float:
    delta = value - center
    if mad == 0:
        return math.inf if delta > 0 else 0.0
    return MAD_SCALE * delta / mad


def _parse(run: Any, index: int) -> tuple[str, float]:
    command = _field(run, "command", index)
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f"run {index} command must be a non-empty string, got {command!r}")
    duration = _field(run, "duration_s", index)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise TypeError(f"run {index} duration_s must be a number, got {duration!r}")
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"run {index} duration_s must be finite and non-negative, got {duration!r}")
    return command.strip(), float(duration)


def _field(run: Any, name: str, index: int) -> Any:
    if isinstance(run, Mapping):
        if name not in run:
            raise ValueError(f"run {index} is missing {name!r}")
        return run[name]
    if not hasattr(run, name):
        raise ValueError(f"run {index} is missing {name!r}")
    return getattr(run, name)


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
