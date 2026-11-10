"""P8.12, P8.13, G8.6, FB8.1. The calibration script."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from audit import p8_constants as pc
from audit import status as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate as cal  # noqa: E402

C = pc.constants()


def inst(i, expected, **kw):
    d = dict(id=i, included=True, expected=expected, z=0.5, r_eff=30.0, loudness=3.0, mp_drop=0.0, n_before=500, m=0.8)
    d.update(kw)
    return d


def write(tmp_path, instances):
    p = tmp_path / "inst.json"
    p.write_text(json.dumps({"schema": "p8_instances/1", "instances": instances}))
    return p


def test_the_grid_has_324_combinations_in_the_plan_order():
    g = list(cal.grid(C))
    assert len(g) == 3 * 3 * 3 * 3 * 4 == 324
    assert g[0] == dict(Z_STAR=1.64, REFF_STAR=5, LOUD_STAR=1.0, DELTA_STAR=0.02, TAU_STAR=0.4)
    assert g[1]["TAU_STAR"] == 0.5 and g[1]["Z_STAR"] == 1.64  # TAU varies fastest
    assert g[-1] == dict(Z_STAR=2.58, REFF_STAR=20, LOUD_STAR=1.6, DELTA_STAR=0.10, TAU_STAR=0.7)


def test_score_plus_one_minus_one_zero():
    th = dict(Z_STAR=1.96, REFF_STAR=10, LOUD_STAR=1.3, DELTA_STAR=0.05, TAU_STAR=0.5)
    ok = inst("a", "VALIDATED")  # m 0.8 -> VALIDATED
    wrong = inst("b", "CONTEXT-DRIVEN")  # same numbers -> VALIDATED, expected the other one
    unsure = inst("c", "VALIDATED", r_eff=3.0)  # precondition fails -> INCONCLUSIVE
    assert cal.score_of([ok], th, C)[:4] == (1, 0, 1, 0)
    assert cal.score_of([wrong], th, C)[:4] == (-1, 0, 0, 1)
    assert cal.score_of([unsure], th, C)[:4] == (0, 1, 0, 0)
    assert cal.score_of([ok, wrong, unsure], th, C)[:4] == (0, 1, 1, 1)


def test_selection_takes_the_maximum_score(tmp_path):
    # F5 (shortcut): z large -> CONTEXT-DRIVEN needs Z* <= 3. F7 (genuine): z small, m high -> VALIDATED.
    ins = [inst("F5a", "CONTEXT-DRIVEN", z=3.0, m=0.6), inst("F7a", "VALIDATED", z=0.5, m=0.8)]
    th, table, calibrated, inc = cal.calibrate(ins, C)
    assert calibrated and len(table) == 324 and max(r["score"] for r in table) == 2
    assert cal.score_of(inc, th, C)[0] == 2


def test_tie_goes_to_more_inconclusive_then_to_the_first_in_grid_order():
    # Instance 1 is right for every combination (+1). Instance 2 is +1 (CONTEXT-DRIVEN by m) at TAU 0.7 and
    # INCONCLUSIVE (0) at TAU 0.6 (|0.55 - 0.6| < 0.05)... designed below by hand.
    a = inst("a", "VALIDATED")  # m 0.8 never within 0.05 of a TAU in the grid, >= every TAU -> +1 always
    b = inst("b", "CONTEXT-DRIVEN", m=0.58)  # TAU 0.4/0.5: VALIDATED (-1) ... 0.6: |0.02| INCONCLUSIVE (0) ... 0.7: CONTEXT-DRIVEN (+1)
    th, table, _, _ = cal.calibrate([a, b], C)
    assert th["TAU_STAR"] == 0.7 and table[0]["score"] == 0  # TAU 0.4 scores 1 + (-1) = 0; TAU 0.7 scores 2
    # tie rule: two instances, both +1 for TAU 0.7 only. Make b indifferent: expected VALIDATED with m 0.58 -> TAU 0.4/0.5 give +1,
    # TAU 0.6 gives 0 (INCONCLUSIVE), TAU 0.7 gives -1. Max score 2 at TAU 0.4 and 0.5 (no INCONCLUSIVE), first in grid order = 0.4.
    b2 = inst("b2", "VALIDATED", m=0.58)
    th2, _, _, _ = cal.calibrate([a, b2], C)
    assert th2["TAU_STAR"] == 0.4
    # more INCONCLUSIVE wins a tie of score: c is +1 only when it is judged (z small), and INCONCLUSIVE (0) when R_eff <= REFF*.
    # With r_eff = 12: REFF 5 and 10 judge it (+1), REFF 20 makes it INCONCLUSIVE (0). Score is higher at REFF 5/10: no tie here.
    # Build a tie: c is 0 either way by design (expected VALIDATED, it is CONTEXT-DRIVEN at every combination via z = 9, except
    # when REFF* = 20 makes it INCONCLUSIVE, which scores 0 and beats -1).
    c = inst("c", "VALIDATED", z=9.0, r_eff=12.0)
    th3, _, _, _ = cal.calibrate([a, c], C)
    assert th3["REFF_STAR"] == 20  # INCONCLUSIVE (0) beats the wrong verdict (-1)
    # a tie of score with different INCONCLUSIVE counts: instance d is +1 at REFF 5/10 and 0 at REFF 20; instance e is the reverse.
    d = inst("d", "VALIDATED", r_eff=12.0)  # judged at REFF 5, 10 (+1); INCONCLUSIVE at REFF 20 (0)
    e = inst("e", "VALIDATED", z=9.0, r_eff=12.0)  # CONTEXT-DRIVEN (-1) at REFF 5, 10; INCONCLUSIVE (0) at REFF 20
    th4, table4, _, _ = cal.calibrate([d, e], C)
    # REFF 5/10: +1 - 1 = 0 with 0 INCONCLUSIVE; REFF 20: 0 + 0 = 0 with 2 INCONCLUSIVE. Tie of score, more INCONCLUSIVE wins.
    assert th4["REFF_STAR"] == 20


def test_fb81_fewer_than_two_included_instances(tmp_path):
    ins = [inst("a", "VALIDATED"), inst("b", "CONTEXT-DRIVEN", included=False)]
    th, table, calibrated, inc = cal.calibrate(ins, C)
    assert not calibrated and table == [] and th == C["DEFAULT_THRESHOLDS"] and len(inc) == 1
    p = write(tmp_path, ins)
    out, rec = tmp_path / "t.yaml", tmp_path / "r.json"
    assert cal.main(["--instances", str(p), "--out", str(out), "--record", str(rec)]) == 0
    y = out.read_text()
    assert "calibrated: false" in y and "claim3: NOT SUPPORTED" in y


def test_g86_check_passes_after_a_write_and_fails_after_an_edit(tmp_path):
    p = write(tmp_path, [inst("F5a", "CONTEXT-DRIVEN", z=3.0), inst("F7a", "VALIDATED")])
    out, rec = tmp_path / "t.yaml", tmp_path / "r.json"
    args = ["--instances", str(p), "--out", str(out), "--record", str(rec)]
    assert cal.main(args) == 0
    assert cal.main(args + ["--check"]) == 0
    out.write_text(out.read_text().replace("Z_STAR:", "Z_STAR: 9 #"))
    assert cal.main(args + ["--check"]) == 1


def test_output_is_deterministic_and_loads(tmp_path):
    p = write(tmp_path, [inst("F5a", "CONTEXT-DRIVEN", z=3.0), inst("F7a", "VALIDATED")])
    o1, o2 = tmp_path / "a.yaml", tmp_path / "b.yaml"
    r1, r2 = tmp_path / "a.json", tmp_path / "b.json"
    cal.main(["--instances", str(p), "--out", str(o1), "--record", str(r1)])
    cal.main(["--instances", str(p), "--out", str(o2), "--record", str(r2)])
    assert o1.read_bytes() == o2.read_bytes() and r1.read_bytes() == r2.read_bytes()
    d = pc.load_thresholds(o1)
    assert d["calibrated"] is True and set(pc.THRESHOLD_KEYS) <= set(d)


def test_a_bad_expected_verdict_stops():
    with pytest.raises(ValueError):
        cal.calibrate([inst("a", "INCONCLUSIVE"), inst("b", "VALIDATED")], C)


def test_wrong_schema_stops(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "nope", "instances": []}))
    assert cal.main(["--instances", str(p), "--out", str(tmp_path / "o.yaml"), "--record", str(tmp_path / "r.json")]) == 2
