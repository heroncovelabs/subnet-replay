"""Deterministic SQLite-vs-PostgreSQL lifecycle snapshot comparator.

A snapshot maps table name -> list of row dicts. Each table is keyed by the
column names given in ``keys`` (table -> tuple of key columns). The diff reports
exact table, row and field level differences for migration gating: the
Graded gate passes only when the public repo and private repo snapshots agree.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

Snapshot = Mapping[str, Sequence[Mapping[str, Any]]]
Keys = Mapping[str, Sequence[str]]


@dataclass(frozen=True)
class FieldDiff:
    table: str
    key: tuple
    column: str
    sqlite_value: Any
    postgres_value: Any


@dataclass(frozen=True)
class RowDiff:
    table: str
    key: tuple
    kind: str  # "missing_in_postgres" | "missing_in_sqlite"


@dataclass(frozen=True)
class SnapshotDiff:
    tables_missing_in_postgres: tuple[str, ...]
    tables_missing_in_sqlite: tuple[str, ...]
    row_diffs: tuple[RowDiff, ...]
    field_diffs: tuple[FieldDiff, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.tables_missing_in_postgres
            or self.tables_missing_in_sqlite
            or self.row_diffs
            or self.field_diffs
        )

    @property
    def gate_passed(self) -> bool:
        return self.identical

    def summary(self) -> str:
        status = "PASS" if self.gate_passed else "FAIL"
        tables = len(self.tables_missing_in_postgres) + len(self.tables_missing_in_sqlite)
        return (
            f"Graded migration gate: {status} "
            f"(tables={tables}, rows={len(self.row_diffs)}, fields={len(self.field_diffs)})"
        )


def _sort_key(key: tuple) -> tuple:
    return tuple((type(v).__name__, repr(v)) for v in key)


def _index(
    table: str, rows: Sequence[Mapping[str, Any]], cols: Sequence[str], side: str
) -> dict[tuple, Mapping[str, Any]]:
    out: dict[tuple, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{side} table {table!r}: row must be a mapping")
        missing = [c for c in cols if c not in row]
        if missing:
            raise ValueError(f"{side} table {table!r}: row missing key column(s) {missing}")
        key = tuple(row[c] for c in cols)
        if key in out:
            raise ValueError(f"{side} table {table!r}: duplicate key {key!r}")
        out[key] = row
    return out


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def diff_snapshots(sqlite: Snapshot, postgres: Snapshot, keys: Keys) -> SnapshotDiff:
    """Compare two snapshots exactly. Values differ if their type or value differs."""
    if not isinstance(sqlite, Mapping) or not isinstance(postgres, Mapping):
        raise ValueError("snapshots must be mappings of table name to rows")
    if not isinstance(keys, Mapping):
        raise ValueError("keys must be a mapping of table name to key columns")
    names = sorted(set(sqlite) | set(postgres))
    for name in names:
        if name in sqlite and name in postgres:
            cols = keys.get(name)
            if not cols or isinstance(cols, str):
                raise ValueError(f"table {name!r}: key columns required")

    miss_pg: list[str] = []
    miss_sq: list[str] = []
    rows_out: list[RowDiff] = []
    fields_out: list[FieldDiff] = []
    for name in names:
        if name not in postgres:
            miss_pg.append(name)
            continue
        if name not in sqlite:
            miss_sq.append(name)
            continue
        cols = tuple(keys[name])
        left = _index(name, sqlite[name], cols, "sqlite")
        right = _index(name, postgres[name], cols, "postgres")
        for key in sorted(set(left) | set(right), key=_sort_key):
            if key not in right:
                rows_out.append(RowDiff(name, key, "missing_in_postgres"))
            elif key not in left:
                rows_out.append(RowDiff(name, key, "missing_in_sqlite"))
            else:
                a, b = left[key], right[key]
                for col in sorted(set(a) | set(b)):
                    va, vb = a.get(col), b.get(col)
                    if (col in a) != (col in b) or not _same(va, vb):
                        fields_out.append(FieldDiff(name, key, col, va, vb))
    return SnapshotDiff(tuple(miss_pg), tuple(miss_sq), tuple(rows_out), tuple(fields_out))
