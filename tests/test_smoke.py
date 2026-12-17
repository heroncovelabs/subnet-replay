from subnet_replay import TraceRecord, canonical_step_key


def test_canonical_step_key_is_order_independent():
    k1 = canonical_step_key(76, "quote", {"a": 1, "b": 2})
    k2 = canonical_step_key(76, "quote", {"b": 2, "a": 1})
    assert k1 == k2 and len(k1) == 64
    rec = TraceRecord(76, "quote", k1, 200, 42.5, 0.0)
    assert rec.subnet_uid == 76
