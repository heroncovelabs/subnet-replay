from subnet_replay.schema_infer import diff_inferred_schemas, infer_payload_schema


def test_empty_input_gives_empty_schema():
    s = infer_payload_schema([])
    assert s == {"payload_count": 0, "fields": {}}


def test_basic_types_and_required():
    payloads = [
        {"uid": 76, "name": "alpha", "score": 1.5, "active": True},
        {"uid": 77, "name": "beta", "score": 2.0, "active": False},
    ]
    s = infer_payload_schema(payloads)
    assert s["payload_count"] == 2
    f = s["fields"]
    assert f["uid"]["types"] == ["int"]
    assert f["name"]["types"] == ["str"]
    assert f["score"]["types"] == ["float"]
    assert f["active"]["types"] == ["bool"]
    assert all(v["required"] for v in f.values())
    assert all(not v["nullable"] for v in f.values())


def test_bool_is_not_int():
    s = infer_payload_schema([{"x": True}, {"x": 1}])
    assert s["fields"]["x"]["types"] == ["bool", "int"]


def test_missing_field_is_not_required():
    payloads = [{"a": 1, "b": 2}, {"a": 3}]
    f = infer_payload_schema(payloads)["fields"]
    assert f["a"]["required"] is True
    assert f["a"]["seen"] == 2
    assert f["b"]["required"] is False
    assert f["b"]["seen"] == 1


def test_null_marks_nullable():
    payloads = [{"w": None}, {"w": "x"}]
    f = infer_payload_schema(payloads)["fields"]
    assert f["w"]["nullable"] is True
    assert f["w"]["types"] == ["null", "str"]
    assert f["w"]["required"] is True


def test_nested_dicts_use_dotted_paths():
    payloads = [{"meta": {"block": 10, "hash": "h"}}]
    f = infer_payload_schema(payloads)["fields"]
    assert f["meta"]["types"] == ["dict"]
    assert f["meta.block"]["types"] == ["int"]
    assert f["meta.hash"]["types"] == ["str"]


def test_list_elements_use_brackets():
    payloads = [{"items": [{"uid": 1}, {"uid": 2}]}, {"items": []}]
    f = infer_payload_schema(payloads)["fields"]
    assert f["items"]["types"] == ["list"]
    assert f["items[].uid"]["types"] == ["int"]
    assert f["items[].uid"]["seen"] == 1
    assert f["items[].uid"]["required"] is False


def test_scalar_list_elements():
    f = infer_payload_schema([{"tags": ["a", None]}])["fields"]
    assert f["tags[]"]["types"] == ["null", "str"]
    assert f["tags[]"]["nullable"] is True


def test_non_dict_payloads_ignored():
    s = infer_payload_schema([1, "x", None, {"a": 1}])
    assert s["payload_count"] == 1
    assert list(s["fields"]) == ["a"]


def test_fields_sorted_and_deterministic():
    payloads = [{"b": 1, "a": {"z": 1, "y": 2}}]
    s1 = infer_payload_schema(payloads)
    s2 = infer_payload_schema(list(reversed(payloads)))
    assert list(s1["fields"]) == ["a", "a.y", "a.z", "b"]
    assert s1 == s2


def test_identical_schemas_have_no_diff():
    s = infer_payload_schema([{"a": 1, "b": "x"}])
    d = diff_inferred_schemas(s, s)
    assert d["breaking"] == []
    assert d["is_breaking"] is False
    assert d["added"] == [] and d["removed"] == []
    assert d["type_changed"] == {}


def test_added_field_is_not_breaking():
    before = infer_payload_schema([{"a": 1}])
    after = infer_payload_schema([{"a": 1, "b": 2}])
    d = diff_inferred_schemas(before, after)
    assert d["added"] == ["b"]
    assert d["is_breaking"] is False


def test_removed_field_is_breaking():
    before = infer_payload_schema([{"a": 1, "b": 2}])
    after = infer_payload_schema([{"a": 1}])
    d = diff_inferred_schemas(before, after)
    assert d["removed"] == ["b"]
    assert "removed:b" in d["breaking"]
    assert d["is_breaking"] is True


def test_type_change_is_breaking():
    before = infer_payload_schema([{"a": 1}])
    after = infer_payload_schema([{"a": "1"}])
    d = diff_inferred_schemas(before, after)
    assert d["type_changed"] == {"a": {"before": ["int"], "after": ["str"]}}
    assert "type_changed:a" in d["breaking"]


def test_nullable_added_is_breaking():
    before = infer_payload_schema([{"a": 1}])
    after = infer_payload_schema([{"a": None}, {"a": 1}])
    d = diff_inferred_schemas(before, after)
    assert d["nullable_added"] == ["a"]
    assert "nullable_added:a" in d["breaking"]


def test_required_removed_is_breaking():
    before = infer_payload_schema([{"a": 1}, {"a": 2}])
    after = infer_payload_schema([{"a": 1}, {}])
    d = diff_inferred_schemas(before, after)
    assert d["required_removed"] == ["a"]
    assert "required_removed:a" in d["breaking"]
    assert d["is_breaking"] is True


def test_diff_handles_empty_schemas():
    empty = infer_payload_schema([])
    d = diff_inferred_schemas(empty, empty)
    assert d["breaking"] == [] and d["added"] == []
