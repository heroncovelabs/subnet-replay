"""Infer a schema from recorded subnet RPC payloads and diff schemas.

Pure standard library. A schema is a plain dict::

    {
        "payload_count": int,
        "fields": {
            "<dotted.path>": {
                "types": [sorted type names, may include "null"],
                "nullable": bool,
                "required": bool,   # present (non-missing) in every payload
                "seen": int,        # number of payloads where path is present
            },
        },
    }

List elements are addressed with a ``[]`` suffix (``"items[].uid"``).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

__all__ = ["infer_payload_schema", "diff_inferred_schemas"]

_LIST_SUFFIX = "[]"


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (list, tuple)):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _walk(value: Any, path: str, out: Dict[str, Dict[str, Any]]) -> None:
    """Record the type of ``value`` at ``path`` into ``out`` (one payload)."""
    entry = out.setdefault(path, {"types": set(), "seen": 0})
    entry["types"].add(_type_name(value))
    if isinstance(value, dict):
        for key in value:
            child = f"{path}.{key}" if path else str(key)
            _walk(value[key], child, out)
    elif isinstance(value, (list, tuple)):
        elem_path = path + _LIST_SUFFIX
        for item in value:
            _walk(item, elem_path, out)


def infer_payload_schema(payloads: Iterable[Any]) -> Dict[str, Any]:
    """Infer field types, nullability and required sets across payloads.

    Non-dict top-level payloads are ignored. Field paths are dotted; list
    element paths carry a ``[]`` suffix.
    """
    docs = [p for p in payloads if isinstance(p, dict)]
    total = len(docs)
    merged: Dict[str, Dict[str, Any]] = {}
    for doc in docs:
        per_payload: Dict[str, Dict[str, Any]] = {}
        _walk(doc, "", per_payload)
        per_payload.pop("", None)
        for path, info in per_payload.items():
            entry = merged.setdefault(path, {"types": set(), "seen": 0})
            entry["types"].update(info["types"])
            entry["seen"] += 1

    fields: Dict[str, Dict[str, Any]] = {}
    for path in sorted(merged):
        info = merged[path]
        types = sorted(info["types"])
        fields[path] = {
            "types": types,
            "nullable": "null" in info["types"],
            "required": info["seen"] == total and total > 0,
            "seen": info["seen"],
        }
    return {"payload_count": total, "fields": fields}


def _required_paths(schema: Dict[str, Any]) -> set:
    return {p for p, f in schema.get("fields", {}).items() if f.get("required")}


def diff_inferred_schemas(before_schema: Dict[str, Any], after_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two inferred schemas and flag breaking changes.

    Breaking changes (consumers may fail):
      * ``removed``: a field disappeared
      * ``type_changed``: the set of observed types changed
      * ``nullable_added``: a field may now be null
      * ``required_removed``: a previously required field is now optional
    Additions are reported under ``added`` and are not breaking.
    """
    b_fields = before_schema.get("fields", {})
    a_fields = after_schema.get("fields", {})
    b_paths = set(b_fields)
    a_paths = set(a_fields)

    added: List[str] = sorted(a_paths - b_paths)
    removed: List[str] = sorted(b_paths - a_paths)

    type_changed: Dict[str, Dict[str, List[str]]] = {}
    nullable_added: List[str] = []
    required_removed: List[str] = []
    for path in sorted(b_paths & a_paths):
        bf, af = b_fields[path], a_fields[path]
        if sorted(bf.get("types", [])) != sorted(af.get("types", [])):
            type_changed[path] = {
                "before": sorted(bf.get("types", [])),
                "after": sorted(af.get("types", [])),
            }
        if af.get("nullable") and not bf.get("nullable"):
            nullable_added.append(path)
        if bf.get("required") and not af.get("required"):
            required_removed.append(path)

    breaking: List[str] = []
    breaking.extend(f"removed:{p}" for p in removed)
    breaking.extend(f"type_changed:{p}" for p in sorted(type_changed))
    breaking.extend(f"nullable_added:{p}" for p in nullable_added)
    breaking.extend(f"required_removed:{p}" for p in required_removed)

    return {
        "added": added,
        "removed": removed,
        "type_changed": type_changed,
        "nullable_added": nullable_added,
        "required_removed": required_removed,
        "breaking": breaking,
        "is_breaking": bool(breaking),
    }
