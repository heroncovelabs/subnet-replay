import dataclasses

import pytest

from subnet_replay.golden import build_golden_snapshot, verify_against_golden


def rec(key, **extra):
    base = {"step_key": key, "status_code": 200, "operation": "quote"}
    base.update(extra)
    return base


def test_build_has_sorted_steps_and_version():
    g = build_golden_snapshot([rec("b"), rec("a")])
    assert list(g["steps"]) == ["a", "b"]
    assert g["version"] == 1
    assert g["ignore_fields"] == ["duration_ms", "timestamp_utc"]
    assert all(len(d) == 64 for d in g["steps"].values())


def test_build_is_deterministic_and_order_independent():
    a = build_golden_snapshot([rec("a"), rec("b")])
    b = build_golden_snapshot([rec("b"), rec("a")])
    assert a == b


def test_key_order_inside_record_does_not_change_digest():
    r1 = {"step_key": "k", "x": 1, "y": 2}
    r2 = {"y": 2, "x": 1, "step_key": "k"}
    assert build_golden_snapshot([r1]) == build_golden_snapshot([r2])


def test_ignored_fields_are_stripped():
    r1 = rec("a", timestamp_utc="2024-01-01", duration_ms=5)
    r2 = rec("a", timestamp_utc="2030-12-31", duration_ms=999)
    assert build_golden_snapshot([r1]) == build_golden_snapshot([r2])


def test_custom_ignore_fields():
    r1 = rec("a", noise=1)
    r2 = rec("a", noise=2)
    assert build_golden_snapshot([r1], ignore_fields=("noise",))["steps"] == \
        build_golden_snapshot([r2], ignore_fields=("noise",))["steps"]
    assert build_golden_snapshot([r1], ignore_fields=())["steps"] != \
        build_golden_snapshot([r2], ignore_fields=())["steps"]


def test_non_ignored_change_changes_digest():
    g1 = build_golden_snapshot([rec("a", status_code=200)])
    g2 = build_golden_snapshot([rec("a", status_code=500)])
    assert g1["steps"] != g2["steps"]


def test_verify_identical_is_ok():
    records = [rec("a"), rec("b")]
    result = verify_against_golden(records, build_golden_snapshot(records))
    assert result == {"added": [], "removed": [], "changed": [], "ok": True}


def test_verify_reports_added_removed_changed():
    golden = build_golden_snapshot([rec("a"), rec("b"), rec("c")])
    current = [rec("a", status_code=503), rec("c"), rec("d"), rec("e")]
    result = verify_against_golden(current, golden)
    assert result == {
        "added": ["d", "e"],
        "removed": ["b"],
        "changed": ["a"],
        "ok": False,
    }


def test_verify_ignores_volatile_fields():
    golden = build_golden_snapshot([rec("a", timestamp_utc="t1")])
    result = verify_against_golden([rec("a", timestamp_utc="t2", duration_ms=7)], golden)
    assert result["ok"] is True


def test_verify_uses_golden_ignore_fields():
    golden = build_golden_snapshot([rec("a", noise=1)], ignore_fields=("noise",))
    assert verify_against_golden([rec("a", noise=2)], golden)["ok"] is True


def test_verify_empty_inputs():
    assert verify_against_golden([], build_golden_snapshot([]))["ok"] is True
    result = verify_against_golden([], build_golden_snapshot([rec("a")]))
    assert result["removed"] == ["a"] and not result["ok"]
    result = verify_against_golden([rec("a")], build_golden_snapshot([]))
    assert result["added"] == ["a"] and not result["ok"]


def test_verify_result_is_deterministic():
    golden = build_golden_snapshot([rec("z"), rec("m")])
    current = [rec("q"), rec("a")]
    assert verify_against_golden(current, golden) == verify_against_golden(list(reversed(current)), golden)


def test_dataclass_records_are_supported():
    @dataclasses.dataclass
    class Step:
        step_key: str
        status_code: int

    g = build_golden_snapshot([Step("a", 200)])
    assert "a" in g["steps"]
    assert verify_against_golden([{"step_key": "a", "status_code": 200}], g)["ok"] is True


def test_duplicate_step_key_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        build_golden_snapshot([rec("a"), rec("a")])


def test_missing_step_key_rejected():
    with pytest.raises(ValueError, match="step_key"):
        build_golden_snapshot([{"status_code": 200}])


def test_empty_step_key_rejected():
    with pytest.raises(ValueError):
        build_golden_snapshot([rec("")])


def test_unsupported_record_type_rejected():
    with pytest.raises(TypeError):
        build_golden_snapshot(["not a record"])


def test_invalid_golden_rejected():
    with pytest.raises(ValueError):
        verify_against_golden([], {"no": "steps"})
