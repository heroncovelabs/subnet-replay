import json
import subprocess
import sys
from pathlib import Path

import pytest

from subnet_replay.swarm_eval import cli
from subnet_replay.swarm_eval.cli import main


def row(event_id, *, job="j1", miner="m1", ts=0.0, dur=10.0, status="accepted",
        cost=0.1, known=True, lease=None):
    return {
        "event_id": event_id,
        "job_id": job,
        "miner_id": miner,
        "phase": "deliver",
        "timestamp_s": ts,
        "duration_s": dur,
        "status": status,
        "cost_usd": cost,
        "cost_known": known,
        "lease_ttl_s": lease,
    }


def write_jsonl(tmp_path, rows, name="trace.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


CLEAN_ROWS = [row("e1", ts=1.0)]
CRITICAL_ROWS = [row("e1", ts=1.0, lease=10.0)]  # stale_lease_ttl is critical
SPIKE_ROWS = [row("e1", ts=1.0, dur=400.0)]      # latency_spike is medium
LATE_ROWS = [row("e1", ts=10.0), row("e2", job="j2", ts=1.0)]  # e2 arrives late


# --- exit codes -----------------------------------------------------------

def test_clean_trace_passes_with_exit_0(tmp_path, capsys):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    assert main(["--input", str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gate_passed"] is True


def test_critical_anomaly_fails_gate_with_exit_2(tmp_path, capsys):
    path = write_jsonl(tmp_path, CRITICAL_ROWS)
    assert main(["--input", str(path)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["gate_passed"] is False
    assert out["failure_reasons"] == ["critical_anomalies=1"]


def test_missing_input_file_returns_1(tmp_path, capsys):
    assert main(["--input", str(tmp_path / "nope.jsonl")]) == 1
    assert "cannot read input" in capsys.readouterr().err


def test_directory_as_input_returns_1(tmp_path):
    assert main(["--input", str(tmp_path)]) == 1


def test_undecodable_input_returns_1(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b"\xff\xfe\x00garbage")
    assert main(["--input", str(path)]) == 1


def test_missing_required_input_flag_returns_1(capsys):
    assert main([]) == 1
    assert "--input" in capsys.readouterr().err


def test_unknown_flag_returns_1(tmp_path):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    assert main(["--input", str(path), "--bogus"]) == 1


def test_help_returns_0(capsys):
    assert main(["--help"]) == 0
    assert "--input" in capsys.readouterr().out


def test_unwritable_output_returns_1(tmp_path, capsys):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    bad_out = tmp_path / "missing_dir" / "out.json"
    assert main(["--input", str(path), "--output", str(bad_out)]) == 1
    assert "cannot write output" in capsys.readouterr().err


def test_gate_fail_still_writes_output_and_returns_2(tmp_path, capsys):
    path = write_jsonl(tmp_path, CRITICAL_ROWS)
    out_path = tmp_path / "report.json"
    assert main(["--input", str(path), "--output", str(out_path)]) == 2
    assert json.loads(out_path.read_text(encoding="utf-8"))["gate_passed"] is False
    assert capsys.readouterr().out == ""


def test_invalid_argv_type_raises_type_error():
    with pytest.raises(TypeError):
        main("--input x")
    with pytest.raises(TypeError):
        main(["--input", 3])
    with pytest.raises(TypeError):
        main(["--input", None])


# --- formats and output ---------------------------------------------------

def test_default_format_is_json(tmp_path, capsys):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    main(["--input", str(path)])
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert list(payload) == sorted(payload)  # canonical sort_keys output
    assert payload["counts"]["total_jobs"] == 1


def test_json_format_ends_with_newline(tmp_path, capsys):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    main(["--input", str(path), "--format", "json"])
    assert capsys.readouterr().out.endswith("}\n")


def test_markdown_format_renders_status(tmp_path, capsys):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    assert main(["--input", str(path), "--format", "markdown"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Swarm Eval Report")
    assert "**Status:** PASS" in out


def test_markdown_format_shows_fail_status(tmp_path, capsys):
    path = write_jsonl(tmp_path, CRITICAL_ROWS)
    assert main(["--input", str(path), "--format", "markdown"]) == 2
    assert "**Status:** FAIL" in capsys.readouterr().out


def test_unknown_format_returns_1(tmp_path):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    assert main(["--input", str(path), "--format", "xml"]) == 1


def test_output_file_receives_json_report(tmp_path, capsys):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    out_path = tmp_path / "report.json"
    assert main(["--input", str(path), "--output", str(out_path)]) == 0
    assert capsys.readouterr().out == ""
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["gate_passed"] is True


def test_output_file_receives_markdown_report(tmp_path):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    out_path = tmp_path / "report.md"
    assert main(["--input", str(path), "--format", "markdown",
                 "--output", str(out_path)]) == 0
    assert out_path.read_text(encoding="utf-8").startswith("# Swarm Eval Report")


# --- strict mode and thresholds -------------------------------------------

def test_non_strict_passes_with_latency_spike(tmp_path):
    path = write_jsonl(tmp_path, SPIKE_ROWS)
    assert main(["--input", str(path)]) == 0


def test_strict_fails_with_latency_spike(tmp_path, capsys):
    path = write_jsonl(tmp_path, SPIKE_ROWS)
    assert main(["--input", str(path), "--strict"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["failure_reasons"] == ["anomalies=1"]


def test_strict_fails_on_quarantined_line(tmp_path, capsys):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(CLEAN_ROWS[0]) + "\n{not json\n", encoding="utf-8")
    assert main(["--input", str(path)]) == 0
    assert main(["--input", str(path), "--strict"]) == 2
    capsys.readouterr()


def test_strict_reports_quarantine_reason(tmp_path, capsys):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(CLEAN_ROWS[0]) + "\n{not json\n", encoding="utf-8")
    main(["--input", str(path), "--strict"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["failure_reasons"] == ["quarantined_lines=1"]
    assert payload["counts"]["quarantined_lines"] == 1


def test_strict_fails_on_late_event(tmp_path, capsys):
    path = write_jsonl(tmp_path, LATE_ROWS)
    assert main(["--input", str(path), "--strict"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert "late_events=1" in payload["failure_reasons"]


def test_allowed_lateness_absorbs_late_event(tmp_path):
    path = write_jsonl(tmp_path, LATE_ROWS)
    assert main(["--input", str(path), "--strict", "--allowed-lateness", "100"]) == 0


def test_negative_allowed_lateness_returns_1(tmp_path):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    assert main(["--input", str(path), "--allowed-lateness", "-1"]) == 1


def test_latency_spike_threshold_override(tmp_path):
    path = write_jsonl(tmp_path, SPIKE_ROWS)
    assert main(["--input", str(path), "--strict", "--latency-spike", "500"]) == 0
    assert main(["--input", str(path), "--strict", "--latency-spike", "100"]) == 2


def test_min_lease_ttl_threshold_override(tmp_path):
    path = write_jsonl(tmp_path, [row("e1", ts=1.0, lease=200.0)])
    assert main(["--input", str(path)]) == 0
    assert main(["--input", str(path), "--min-lease-ttl", "300"]) == 2


def test_streak_threshold_override(tmp_path):
    rows = [row(f"e{i}", job=f"j{i}", ts=float(i), status="no_delivery", cost=0.0)
            for i in range(1, 4)]
    path = write_jsonl(tmp_path, rows)
    assert main(["--input", str(path), "--strict"]) == 2  # streak of 3 == default
    assert main(["--input", str(path), "--strict", "--streak-threshold", "4"]) == 0


@pytest.mark.parametrize("flag, value", [
    ("--allowed-lateness", "nan"),
    ("--allowed-lateness", "inf"),
    ("--allowed-lateness", "abc"),
    ("--latency-spike", "0"),
    ("--latency-spike", "-5"),
    ("--latency-spike", "1e400"),
    ("--min-lease-ttl", "0"),
    ("--min-lease-ttl", "nan"),
    ("--streak-threshold", "0"),
    ("--streak-threshold", "2.5"),
    ("--streak-threshold", "abc"),
])
def test_invalid_threshold_values_return_1(tmp_path, flag, value):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    assert main(["--input", str(path), flag, value]) == 1


def test_default_thresholds_match_pipeline_config(monkeypatch, tmp_path):
    seen = {}

    def spy(text, config):
        seen["config"] = config
        return _real_report()

    monkeypatch.setattr(cli, "run_swarm_eval", spy)
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    main(["--input", str(path)])
    cfg = seen["config"]
    assert cfg.allowed_lateness_s == 0.0
    assert cfg.latency_spike_s == 300.0
    assert cfg.min_lease_ttl_s == 120.0
    assert cfg.no_delivery_streak_threshold == 3
    assert cfg.strict is False


def test_threshold_flags_are_passed_to_config(monkeypatch, tmp_path):
    seen = {}

    def fake_run(text, config):
        seen["config"] = config
        return _real_report()

    monkeypatch.setattr(cli, "run_swarm_eval", fake_run)
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    main(["--input", str(path), "--allowed-lateness", "5", "--latency-spike", "60",
          "--min-lease-ttl", "30", "--streak-threshold", "7", "--strict"])
    cfg = seen["config"]
    assert cfg.allowed_lateness_s == 5.0
    assert cfg.latency_spike_s == 60.0
    assert cfg.min_lease_ttl_s == 30.0
    assert cfg.no_delivery_streak_threshold == 7
    assert cfg.strict is True


def _real_report():
    from subnet_replay.swarm_eval.pipeline import run_swarm_eval as real
    return real(json.dumps(CLEAN_ROWS[0]))


# --- module entry point ---------------------------------------------------

def test_python_m_entry_point_runs_cleanly(tmp_path):
    path = write_jsonl(tmp_path, CLEAN_ROWS)
    src = str(Path(cli.__file__).resolve().parents[2])
    proc = subprocess.run(
        [sys.executable, "-m", "subnet_replay.swarm_eval.cli", "--input", str(path)],
        capture_output=True, text=True, env={"PYTHONPATH": src, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["gate_passed"] is True
    assert proc.stderr == ""


def test_python_m_entry_point_gate_fail_exit_code(tmp_path):
    path = write_jsonl(tmp_path, CRITICAL_ROWS)
    src = str(Path(cli.__file__).resolve().parents[2])
    proc = subprocess.run(
        [sys.executable, "-m", "subnet_replay.swarm_eval.cli", "--input", str(path)],
        capture_output=True, text=True, env={"PYTHONPATH": src, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=60,
    )
    assert proc.returncode == 2, proc.stderr
