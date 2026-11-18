"""R8.1 (DEC-63). audit/p8_r81.py: the record of the two calibrations."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from audit import p8_constants as pc
from audit import p8_r81 as r81
from audit import status as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate as cal  # noqa: E402

C = pc.constants()
GRIDS = ROOT / "configs" / "p8_grids_widened.yaml"


def inst(i, expected, **kw):
    d = dict(id=i, included=True, expected=expected, z=3.0, r_eff=30.0, loudness=3.0, mp_drop=0.0, n_before=500, m=0.8, drop=0.3, reliant=True)
    d.update(kw)
    return d


# three shortcuts and two genuine instances, one excluded
INSTANCES = [
    inst("F5a", st.CONTEXT_DRIVEN, z=9.0),                        # z fails -> CONTEXT-DRIVEN (hit)
    inst("F5b", st.CONTEXT_DRIVEN, z=0.5, m=0.55),                 # passes the class audit, m low -> CONTEXT-DRIVEN (hit)
    inst("F6", st.CONTEXT_DRIVEN, z=0.5, r_eff=3.0),               # precondition fails -> INCONCLUSIVE (abstained)
    inst("F7a", st.VALIDATED, z=0.5, m=0.9),                       # VALIDATED (right)
    inst("F7b", st.VALIDATED, z=9.0),                              # CONTEXT-DRIVEN (false alarm)
    dict(id="F5c", included=False, expected=st.CONTEXT_DRIVEN, reliant=False, drop=0.01, z=None, r_eff=None, loudness=None, mp_drop=None, n_before=None, m=None,
         reason="not reliant: drop 0.0100 < REMOVAL_DROP_MIN 0.05 (P8.10 step 5)"),
]


@pytest.fixture()
def root(tmp_path):
    (tmp_path / "docs" / "results").mkdir(parents=True)
    ip = tmp_path / r81.INSTANCES
    ip.write_text(json.dumps({"schema": "p8_instances/1", "instances": INSTANCES}))
    _, ra = cal.build(ip, C)
    c2, info = cal.load_grids(GRIDS, C)
    _, rw = cal.build(ip, c2, info)
    (tmp_path / r81.ASWRITTEN).write_text(json.dumps(ra))
    (tmp_path / r81.WIDENED).write_text(json.dumps(rw))
    return tmp_path


def test_the_record_has_both_calibrations_and_counts_the_verdicts(root):
    rec = r81.build(root)
    assert rec["schema"] == "p8_r81/1" and rec["n_instances"] == 6 and rec["instances_sha256"] == hashlib.sha256((root / r81.INSTANCES).read_bytes()).hexdigest()
    for k, n in (("as_written", 324), ("widened", 5616)):
        b = rec[k]
        assert b["n_combinations"] == n and [r["id"] for r in b["instances"]] == ["F5a", "F5b", "F6", "F7a", "F7b"]
        assert b["excluded"] == [{"id": "F5c", "expected": st.CONTEXT_DRIVEN, "drop": 0.01, "reason": INSTANCES[-1]["reason"]}]
        conf = b["confusion"]
        assert sum(sum(v.values()) for v in conf.values()) == 5
        assert b["shortcut"]["n"] == 3 and b["genuine"]["n"] == 2
        assert b["recall_shortcut"] == b["shortcut"]["hit"] / 3 and b["false_alarm_rate_genuine"] == b["genuine"]["false_alarm"] / 2
        assert conf[st.CONTEXT_DRIVEN][st.CONTEXT_DRIVEN] == b["shortcut"]["hit"] and conf[st.VALIDATED][st.CONTEXT_DRIVEN] == b["genuine"]["false_alarm"]
    assert "grids" not in rec["as_written"] and rec["widened"]["grids"]["label"] == "widened-DEC-63"


def test_recall_and_false_alarm_use_the_selected_thresholds(root):
    # with the selected thresholds of the table above the verdicts are fixed by hand
    rec = r81.build(root)
    b = rec["widened"]
    sel = b["selected"]
    want = {i["id"]: r81.verdict_of(i, sel, C)["status"] for i in INSTANCES if i["included"]}
    assert {r["id"]: r["verdict"] for r in b["instances"]} == want
    s, g = b["shortcut"], b["genuine"]
    assert s["hit"] + s["abstained"] + s["called_validated"] == 3 and g["false_alarm"] + g["abstained"] + g["called_validated"] == 2


def test_inconclusive_is_neither_a_hit_nor_a_false_alarm(root):
    ins = [inst("F5a", st.CONTEXT_DRIVEN, r_eff=2.0), inst("F7a", st.VALIDATED, r_eff=2.0)]  # both abstain
    b = r81.summarize("t", {"calibrated": True, "selected": dict(Z_STAR=1.96, REFF_STAR=10, LOUD_STAR=1.3, DELTA_STAR=0.05, TAU_STAR=0.5), "score": 0, "n_inconclusive": 2,
                            "n_combinations": 1, "table": []}, ins, C)
    assert b["shortcut"] == {"n": 1, "hit": 0, "abstained": 1, "called_validated": 0} and b["recall_shortcut"] == 0.0
    assert b["genuine"] == {"n": 1, "false_alarm": 0, "abstained": 1, "called_validated": 0} and b["false_alarm_rate_genuine"] == 0.0


def test_a_shortcut_called_validated_is_counted(root):
    ins = [inst("F5a", st.CONTEXT_DRIVEN, z=0.1, m=0.9)]
    b = r81.summarize("t", {"calibrated": True, "selected": dict(Z_STAR=1.96, REFF_STAR=10, LOUD_STAR=1.3, DELTA_STAR=0.05, TAU_STAR=0.5), "score": -1, "n_inconclusive": 0,
                            "n_combinations": 1, "table": []}, ins, C)
    assert b["shortcut"] == {"n": 1, "hit": 0, "abstained": 0, "called_validated": 1} and b["genuine"]["n"] == 0 and b["false_alarm_rate_genuine"] is None


def test_the_tie_range_is_taken_from_the_table(root):
    rec = r81.build(root)
    t = rec["widened"]["arbitrariness"]
    tab = json.loads((root / r81.WIDENED).read_text())["table"]
    sel = rec["widened"]["selected"]
    key = next((r["score"], r["n_inconclusive"]) for r in tab if all(r[k] == sel[k] for k in pc.THRESHOLD_KEYS))
    tied = [r for r in tab if (r["score"], r["n_inconclusive"]) == key]
    assert t["n_tied"] == len(tied) >= 1
    for k in pc.THRESHOLD_KEYS:
        assert t["range"][k] == [min(r[k] for r in tied), max(r[k] for r in tied)]
        assert t["range"][k][0] <= sel[k] <= t["range"][k][1]


def test_records_made_from_other_instances_are_refused(root):
    d = json.loads((root / r81.INSTANCES).read_text())
    d["instances"][0]["m"] = 0.1
    (root / r81.INSTANCES).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="made from other instances"):
        r81.build(root)


def test_the_two_records_must_be_the_right_way_round(root):
    a, w = (root / r81.ASWRITTEN), (root / r81.WIDENED)
    t = a.read_text()
    a.write_text(w.read_text())
    w.write_text(t)
    with pytest.raises(ValueError, match="as-written record must have the grids of the PLAN"):
        r81.build(root)


def test_a_missing_file_is_a_stop(root, capsys):
    (root / r81.WIDENED).unlink()
    assert r81.main(["--root", str(root)]) == 2 and "STOP:" in capsys.readouterr().out


def test_main_writes_json_and_markdown(root, capsys):
    assert r81.main(["--root", str(root)]) == 0
    rec = json.loads((root / r81.OUT_JSON).read_text())
    md = (root / r81.OUT_MD).read_text()
    assert rec["schema"] == "p8_r81/1" and md.startswith("# R8.1.") and "Confusion matrix" in md and "Recall on the shortcut instances" in md and "False-alarm rate" in md
    assert "missed (called VALIDATED)" in md and "correctly called VALIDATED" in md
    assert "widened grids (DEC-63), the thresholds of the lock" in md and "Excluded: F5c (drop 0.01" in md and "No number here is a gate (D13)" in md
    assert "recall on shortcut instances" in capsys.readouterr().out
