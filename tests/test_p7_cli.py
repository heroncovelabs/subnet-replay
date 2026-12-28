import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from subnet_replay.swarm_eval.cli import EXIT_GATE_FAILED, EXIT_IO_ERROR, EXIT_PASSED, main


def _row(event_id, timestamp_s, *, status="accepted", miner_id="m1", **extra):
    row = {
        "event_id": event_id,
        "job_id": f"job-{event_id}",
        "miner_id": miner_id,
        "phase": "solve",
        "timestamp_s": timestamp_s,
        "duration_s": 10.0,
        "status": status,
        "cost_usd": 0.25,
    }
    row.update(extra)
    return row


def _write(tmp_path, *rows):
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows), encoding="utf-8")
    return str(path)


def _run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_exit_code_constants():
    assert (EXIT_PASSED, EXIT_IO_ERROR, EXIT_GATE_FAILED) == (0, 1, 2)


def test_clean_trace_passes_with_json_by_default(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0), _row("b", 2.0, status="failed", cost_usd=0.5))
    code, out, err = _run(capsys, "--input", path)
    assert code == 0
    assert err == ""
    data = json.loads(out)
    assert data["gate_passed"] is True
    assert data["counts"] == {"events": 2, "quarantined_lines": 0, "late_events": 0, "anomalies": 0}
    assert data["costs"]["total_jobs"] == 2
    assert data["costs"]["paid_micros"] == 250_000
    assert data["anomalies"] == []
    assert data["quarantined"] == []
    assert data["failure_reasons"] == []


def test_critical_anomaly_fails_gate_with_exit_2(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0, lease_ttl_s=30.0), _row("b", 2.0))
    code, out, _ = _run(capsys, "--input", path)
    assert code == 2
    data = json.loads(out)
    assert data["gate_passed"] is False
    assert data["failure_reasons"] == ["critical_anomalies=1"]
    assert [item["rule"] for item in data["anomalies"]] == ["stale_lease_ttl"]


def test_strict_flag_fails_on_non_critical_issues(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 5.0, duration_s=900.0), "{not json", _row("b", 1.0))
    code, out, _ = _run(capsys, "--input", path)
    assert code == 0
    data = json.loads(out)
    assert data["counts"] == {"events": 2, "quarantined_lines": 1, "late_events": 1, "anomalies": 1}
    assert data["quarantined"][0][0] == 2

    code, out, _ = _run(capsys, "--input", path, "--strict")
    assert code == 2
    assert json.loads(out)["failure_reasons"] == ["quarantined_lines=1", "late_events=1", "anomalies=1"]


def test_allowed_lateness_override(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 5.0), _row("b", 4.0))
    assert _run(capsys, "--input", path, "--strict")[0] == 2
    code, out, _ = _run(capsys, "--input", path, "--strict", "--allowed-lateness", "1.0")
    assert code == 0
    assert json.loads(out)["counts"]["late_events"] == 0


def test_latency_spike_and_lease_ttl_overrides(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0, duration_s=50.0, lease_ttl_s=130.0))
    assert _run(capsys, "--input", path)[0] == 0
    code, out, _ = _run(capsys, "--input", path, "--latency-spike", "40", "--min-lease-ttl", "140")
    assert code == 2
    rules = sorted(item["rule"] for item in json.loads(out)["anomalies"])
    assert rules == ["latency_spike", "stale_lease_ttl"]


def test_streak_threshold_override(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0, status="no_delivery"), _row("b", 2.0, status="no_delivery"))
    code, out, _ = _run(capsys, "--input", path, "--strict")
    assert code == 0
    assert json.loads(out)["anomalies"] == []
    code, out, _ = _run(capsys, "--input", path, "--strict", "--streak-threshold", "2")
    assert code == 2
    assert json.loads(out)["counts"]["anomalies"] == 1


def test_markdown_format(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0, lease_ttl_s=30.0))
    code, out, _ = _run(capsys, "--input", path, "--format", "markdown")
    assert code == 2
    assert out.startswith("# Swarm Eval Report")
    assert "**Status:** FAILED" in out
    assert "`stale_lease_ttl`" in out
    assert "- critical_anomalies=1" in out


def test_output_file_receives_report_and_stdout_is_empty(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0))
    target = tmp_path / "report.json"
    code, out, _ = _run(capsys, "--input", path, "--output", str(target))
    assert code == 0
    assert out == ""
    assert json.loads(target.read_text(encoding="utf-8"))["gate_passed"] is True


def test_output_matches_stdout_rendering(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0), "{bad")
    target = tmp_path / "report.md"
    _, stdout_report, _ = _run(capsys, "--input", path, "--format", "markdown")
    assert _run(capsys, "--input", path, "--format", "markdown", "--output", str(target))[0] == 0
    assert target.read_text(encoding="utf-8") == stdout_report


def test_empty_input_passes(tmp_path, capsys):
    path = _write(tmp_path)
    code, out, _ = _run(capsys, "--input", path, "--strict")
    assert code == 0
    assert json.loads(out)["counts"]["events"] == 0


def test_missing_input_returns_1(tmp_path, capsys):
    code, out, err = _run(capsys, "--input", str(tmp_path / "missing.jsonl"))
    assert code == 1
    assert out == ""
    assert "cannot read input" in err


def test_directory_input_returns_1(tmp_path, capsys):
    code, out, err = _run(capsys, "--input", str(tmp_path))
    assert code == 1
    assert out == ""
    assert "error" in err


def test_non_utf8_input_returns_1(tmp_path, capsys):
    path = tmp_path / "trace.jsonl"
    path.write_bytes(b"\xff\xfe\x00bad")
    code, out, err = _run(capsys, "--input", str(path))
    assert code == 1
    assert out == ""
    assert "cannot read input" in err


def test_unwritable_output_returns_1(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0))
    code, out, err = _run(capsys, "--input", path, "--output", str(tmp_path / "no-such-dir" / "out.json"))
    assert code == 1
    assert out == ""
    assert "cannot write output" in err


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--input", "x", "--format", "html"],
        ["--input", "x", "--streak-threshold", "1.5"],
        ["--input", "x", "--latency-spike", "fast"],
    ],
)
def test_usage_errors_exit_via_argparse(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_invalid_threshold_value_is_a_usage_error(tmp_path, capsys):
    path = _write(tmp_path, _row("a", 1.0))
    with pytest.raises(SystemExit) as excinfo:
        main(["--input", path, "--streak-threshold", "0"])
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_module_is_runnable(tmp_path):
    path = _write(tmp_path, _row("a", 1.0, lease_ttl_s=30.0))
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    result = subprocess.run(
        [sys.executable, "-m", "subnet_replay.swarm_eval.cli", "--input", path],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 2
    assert result.stderr == ""
    assert json.loads(result.stdout)["gate_passed"] is False
