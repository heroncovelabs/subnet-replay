"""Single-command support bundle pipeline (stdlib only).

:func:`build_support_bundle` turns raw trace records into a shareable support
bundle by chaining the existing stages:

1. **redaction** - every record goes through :class:`~subnet_replay.redactor.TraceRedactor`
   first, and only the redacted records reach later stages or the disk;
2. **inspection** - :func:`~subnet_replay.otlp.summarize_workflow` validates
   the records and summarizes calls, latency, cost and errors per subnet;
3. **HTML timeline** - :func:`~subnet_replay.html_timeline.render_trace_timeline_html`;
4. **OTLP export** - :func:`~subnet_replay.otlp.export_otlp_json`;
5. **CSV export** - :func:`~subnet_replay.csv_exporter.export_records_csv`.

Every artifact is rendered in memory before anything is written, so a failing
stage leaves no partial bundle behind. The bundle is written into a clean
directory (missing or empty; an existing non-empty directory is refused) along
with a ``manifest.json`` holding the SHA-256 of each artifact. The same inputs
always produce byte-identical bundles.

Command line usage::

    python -m subnet_replay.e2e_bundle_pipeline TRACE.jsonl OUTPUT_DIR [--workflow-id ID]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .csv_exporter import export_records_csv
from .html_timeline import render_trace_timeline_html
from .jsonl_io import load_trace_jsonl
from .otlp import export_otlp_json, summarize_workflow
from .redactor import TraceRedactor

__all__ = [
    "CSV_FILE",
    "INSPECT_FILE",
    "MANIFEST_FILE",
    "OTLP_FILE",
    "TIMELINE_FILE",
    "TRACE_FILE",
    "BundlePipelineError",
    "BundleResult",
    "build_support_bundle",
    "main",
    "run_bundle_pipeline",
]

TRACE_FILE = "trace.redacted.jsonl"
INSPECT_FILE = "inspect.json"
TIMELINE_FILE = "timeline.html"
OTLP_FILE = "otlp.json"
CSV_FILE = "records.csv"
MANIFEST_FILE = "manifest.json"

DEFAULT_WORKFLOW_ID = "support-bundle"
DEFAULT_TITLE = "Subnet Replay Support Bundle"

EXIT_OK = 0
EXIT_ERROR = 1


class BundlePipelineError(ValueError):
    """A pipeline stage rejected its input; the message names the stage."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"{stage}: {message}")
        self.stage = stage


@dataclasses.dataclass(frozen=True)
class BundleResult:
    """Where the bundle was written and the SHA-256 of each artifact."""

    output_dir: Path
    record_count: int
    files: dict[str, str]


def build_support_bundle(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | os.PathLike[str],
    *,
    workflow_id: str = DEFAULT_WORKFLOW_ID,
    title: str = DEFAULT_TITLE,
    salt: str = "",
    redact_hotkeys: bool = False,
) -> BundleResult:
    """Redact ``records`` and write every bundle artifact into ``output_dir``.

    ``salt`` and ``redact_hotkeys`` configure the redactor. Raises
    :class:`BundlePipelineError` when a stage rejects the records and
    :class:`FileExistsError` when ``output_dir`` is not a clean directory.
    """
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise ValueError("workflow_id must be a non-empty string")
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"records must be an iterable of mappings, got {type(records).__name__}")
    target = Path(output_dir)
    _require_clean_dir(target)

    redactor = TraceRedactor(salt=salt, redact_hotkeys=redact_hotkeys)
    redacted = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise BundlePipelineError("redaction", f"record {index}: expected a mapping, got {type(record).__name__}")
        redacted.append(_run_stage("redaction", redactor.redact, record))

    artifacts = {
        TRACE_FILE: "".join(_dumps_compact(record) + "\n" for record in redacted),
        INSPECT_FILE: _dumps_pretty(_run_stage("inspection", _inspect, redacted)),
        TIMELINE_FILE: _run_stage("timeline", render_trace_timeline_html, redacted, title=title),
        OTLP_FILE: _run_stage("otlp", export_otlp_json, workflow_id, redacted) + "\n",
        CSV_FILE: _run_stage("csv", export_records_csv, redacted),
    }
    encoded = {name: text.encode("utf-8") for name, text in artifacts.items()}
    files = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(encoded.items())}
    manifest = {"workflow_id": workflow_id, "record_count": len(redacted), "files": files}
    encoded[MANIFEST_FILE] = _dumps_pretty(manifest).encode("utf-8")

    target.mkdir(parents=True, exist_ok=True)
    for name, data in encoded.items():
        (target / name).write_bytes(data)
    return BundleResult(output_dir=target, record_count=len(redacted), files=files)


def run_bundle_pipeline(
    trace_path: str | os.PathLike[str], output_dir: str | os.PathLike[str], **options: Any
) -> BundleResult:
    """Load a JSONL trace file and build its support bundle (see :func:`build_support_bundle`)."""
    try:
        records = load_trace_jsonl(trace_path)
    except ValueError as exc:
        raise BundlePipelineError("load", str(exc)) from None
    return build_support_bundle(records, output_dir, **options)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="subnet-replay-bundle",
        description="Build a redacted support bundle (inspection, HTML timeline, OTLP, CSV) from a JSONL trace.",
    )
    parser.add_argument("trace", help="input trace file (JSONL)")
    parser.add_argument("output_dir", help="bundle directory; must be missing or empty")
    parser.add_argument("--workflow-id", default=DEFAULT_WORKFLOW_ID, help="OTLP workflow id")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="HTML timeline title")
    parser.add_argument("--salt", default="", help="private salt for redaction pseudonyms")
    parser.add_argument("--redact-hotkeys", action="store_true", help="also pseudonymize SS58 hotkeys")
    args = parser.parse_args(argv)
    try:
        result = run_bundle_pipeline(
            args.trace,
            args.output_dir,
            workflow_id=args.workflow_id,
            title=args.title,
            salt=args.salt,
            redact_hotkeys=args.redact_hotkeys,
        )
    except (OSError, UnicodeDecodeError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(f"wrote {result.record_count} record(s) to {result.output_dir}")
    for name in [*result.files, MANIFEST_FILE]:
        print(f"  {name}")
    return EXIT_OK


def _require_clean_dir(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir():
        raise FileExistsError(f"output path {str(path)!r} exists and is not a directory")
    if any(path.iterdir()):
        raise FileExistsError(f"output directory {str(path)!r} is not empty")


def _run_stage(stage: str, func: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return func(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise BundlePipelineError(stage, str(exc)) from None


def _inspect(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_workflow(records)
    payload = dataclasses.asdict(summary)
    # JSON object keys must be strings, so list subnets in ascending uid order instead.
    payload["by_subnet"] = list(payload["by_subnet"].values())
    return payload


def _dumps_compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _dumps_pretty(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    sys.exit(main())
