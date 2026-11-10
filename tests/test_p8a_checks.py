"""G8.1 to G8.3 through the command module (the same code the lock procedure runs), the G8.4 draw and driver, the record merge."""
import json

import numpy as np
import pytest

from audit import p8_checks as ck


def test_synthetic_gates_pass():
    for g in (ck.gate_g81(), ck.gate_g82(), ck.gate_g83()):
        assert g["ok"], g
    assert ck.gate_g83()["abs_diff"] <= 1e-6
    g82 = ck.gate_g82()
    assert g82["z_label_in_top_direction"] > 3 and abs(g82["z_label_orthogonal_to_top_3"]) < 2


def test_pick_flights_is_the_documented_draw():
    ids = list(range(1000, 1300))[::-1]  # order of the input must not matter (sorted inside)
    a = ck.pick_flights(ids)
    b = ck.pick_flights(sorted(ids))
    assert a == b and len(a) == 20 and len(set(a)) == 20 and set(a) <= set(ids)
    want = [int(i) for i in np.random.default_rng(0).choice(np.array(sorted(ids)), size=20, replace=False)]
    assert a == want
    with pytest.raises(ValueError):
        ck.pick_flights(list(range(5)))  # fewer than 20 flights


def test_run_ig_flights_applies_the_plan_inequality():
    def item_of(mi):
        return {"x": np.zeros((4, 3)), "y_binary": mi % 2}

    def make(sum_attr, delta):
        def ig_one(item, steps):
            return {"attr": {"operational": np.ones((1, 1)), "monitoring": np.ones((1, 1)), "mixed": np.zeros((1, 1))},
                    "logit_x": delta, "logit_base": 0.0, "delta": delta, "sum_attr": sum_attr, "rel_error": abs(sum_attr - delta) / abs(delta)}
        return ig_one

    rows, ok = ck.run_ig_flights(item_of, [1, 2], make(1.04, 1.0), 32, 0.05)
    assert ok and rows[0]["m"] == pytest.approx(0.5) and rows[0]["abs_error"] == pytest.approx(0.04)
    rows, ok = ck.run_ig_flights(item_of, [1, 2], make(1.06, 1.0), 32, 0.05)
    assert not ok and not rows[0]["ok"]


def test_merge_record_keeps_other_gates_and_sets_ok(tmp_path):
    p = tmp_path / "docs" / "results" / "P8A_checks.json"
    cur = ck.merge_record(p, [{"id": "G8.1", "ok": True}, {"id": "G8.2", "ok": True}])
    assert cur["ok"] and cur["gates_present"] == ["G8.1", "G8.2"]
    cur = ck.merge_record(p, [{"id": "G8.4", "ok": False}])
    assert not cur["ok"] and cur["gates_present"] == ["G8.1", "G8.2", "G8.4"]
    cur = ck.merge_record(p, [{"id": "G8.4", "ok": True}])
    assert cur["ok"]
    assert json.loads(p.read_text())["schema"] == ck.SCHEMA
    p.write_text(json.dumps({"schema": "other/1", "gates": {}}))
    with pytest.raises(ValueError):
        ck.merge_record(p, [{"id": "G8.1", "ok": True}])
