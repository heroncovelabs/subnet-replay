# subnet-replay

Deterministic multi-subnet Bittensor trace recorder, offline CI replayer, trace-vs-replay diff engine, policy assertions, and OpenTelemetry (`OTLP/JSON`) exporter.

Pure Python standard library (`>=3.10`), zero runtime dependencies, zero network calls during replay.

Maintained by **The Ormas team** (MIT license). You do not need to stake, hold tokens, or purchase credits to use these tools.

## Modules

- `subnet_replay.trace` — Canonical `TraceRecord` schema & deterministic step keys (`canonical_step_key`)
- `subnet_replay.replayer` — Offline trace replayer & credential redactor (`OfflineTraceReplayer`, `redact_headers_and_body`)
- `subnet_replay.diff` — Trace-vs-replay diff engine classifying output mismatches, schema drift, and latency regressions (`diff_trace_runs`, `summarize_diff`)
- `subnet_replay.assertions` — Replay policy evaluator for p95 latency, error rate, required fields, and determinism (`evaluate_replay_assertions`)
- `subnet_replay.otlp` — OpenTelemetry JSON trace exporter & workflow summaries (`export_otlp_json`, `summarize_workflow`)
- `subnet_replay.cli` — CLI entrypoint (`inspect`, `replay`, `export-otlp`)

## Quick Start

```bash
pytest -q
python -m subnet_replay.cli --help
```
