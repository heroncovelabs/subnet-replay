import pytest

from subnet_replay.pg_vs_sqlite_snapshot_diff import FieldDiff, RowDiff, diff_snapshots

KEYS = {"jobs": ("id",), "pairs": ("a", "b")}


def snap(rows):
    return {"jobs": rows}


def test_identical_passes():
    s = snap([{"id": 1, "v": "x"}, {"id": 2, "v": "y"}])
    d = diff_snapshots(s, snap(list(reversed(s["jobs"]))), KEYS)
    assert d.identical and d.gate_passed
    assert "PASS" in d.summary()


def test_table_differences_sorted():
    d = diff_snapshots({"b": [], "a": []}, {"c": [], "d": []}, KEYS)
    assert d.tables_missing_in_postgres == ("a", "b")
    assert d.tables_missing_in_sqlite == ("c", "d")
    assert not d.gate_passed and "FAIL" in d.summary()


def test_row_differences():
    d = diff_snapshots(snap([{"id": 1}, {"id": 3}]), snap([{"id": 2}, {"id": 3}]), KEYS)
    assert d.row_diffs == (
        RowDiff("jobs", (1,), "missing_in_postgres"),
        RowDiff("jobs", (2,), "missing_in_sqlite"),
    )


def test_field_differences():
    d = diff_snapshots(
        snap([{"id": 1, "v": "x", "w": 1}]), snap([{"id": 1, "v": "z", "u": 2}]), KEYS
    )
    assert d.field_diffs == (
        FieldDiff("jobs", (1,), "u", None, 2),
        FieldDiff("jobs", (1,), "v", "x", "z"),
        FieldDiff("jobs", (1,), "w", 1, None),
    )


def test_type_sensitive():
    d = diff_snapshots(snap([{"id": 1, "v": 1}]), snap([{"id": 1, "v": True}]), KEYS)
    assert len(d.field_diffs) == 1


def test_composite_keys_and_mixed_sorting():
    a = {"pairs": [{"a": 1, "b": "x", "v": 1}]}
    b = {"pairs": [{"a": 1, "b": "x", "v": 2}, {"a": "s", "b": "y"}]}
    d = diff_snapshots(a, b, KEYS)
    assert d.row_diffs == (RowDiff("pairs", ("s", "y"), "missing_in_sqlite"),)
    assert d.field_diffs[0].key == (1, "x")


def test_deterministic():
    a = snap([{"id": i, "v": i} for i in range(5)])
    b = snap([{"id": i, "v": i + 1} for i in range(5)])
    assert diff_snapshots(a, b, KEYS) == diff_snapshots(a, b, KEYS)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        diff_snapshots(snap([{"id": 1}, {"id": 1}]), snap([]), KEYS)
    with pytest.raises(ValueError):
        diff_snapshots(snap([{"x": 1}]), snap([]), KEYS)
    with pytest.raises(ValueError):
        diff_snapshots(snap([]), snap([]), {})
    with pytest.raises(ValueError):
        diff_snapshots(snap([1]), snap([]), KEYS)
    with pytest.raises(ValueError):
        diff_snapshots([], {}, KEYS)
    with pytest.raises(ValueError):
        diff_snapshots({}, {}, [])
