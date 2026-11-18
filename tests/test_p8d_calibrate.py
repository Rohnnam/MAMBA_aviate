"""P8.12, P8.13, G8.6 (DEC-63). scripts/calibrate.py --grids and the widened grids file. Inputs are the statistics of the console table of P8C (rounded as printed)."""
import json
import sys
from pathlib import Path

import pytest
import yaml

from audit import p8_constants as pc
from audit import status as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate as cal  # noqa: E402

C = pc.constants()
GRIDS = ROOT / "configs" / "p8_grids_widened.yaml"

# id, z, R_eff, loudness, mp_drop, n_before, m, expected   (the console table of P8C, 2026-11-18)
TABLE = [("F5a", 146.13, 12.70, 0.07, -0.0245, 1166, 0.748, st.CONTEXT_DRIVEN), ("F5b", 462.40, 15.40, 0.05, 0.0017, 1166, 0.667, st.CONTEXT_DRIVEN),
         ("F5c", 751.51, 12.44, 0.02, 0.0075, 1166, 0.600, st.CONTEXT_DRIVEN), ("F6", 713.70, 15.35, 0.14, 0.1335, 570, 0.612, st.CONTEXT_DRIVEN),
         ("F7a", 1251.43, 12.47, 0.04, -0.0077, 1166, 0.760, st.VALIDATED), ("F7b", 791.61, 18.41, 0.04, -0.0104, 1166, 0.742, st.VALIDATED),
         ("F7c", 1320.45, 12.10, 0.009, 0.0009, 1166, 0.868, st.VALIDATED)]


def instances_file(tmp_path, table=TABLE):
    ins = [dict(id=i, included=True, expected=e, z=z, r_eff=r, loudness=lo, mp_drop=d, n_before=n, m=m) for i, z, r, lo, d, n, m, e in table]
    p = tmp_path / "inst.json"
    p.write_text(json.dumps({"schema": "p8_instances/1", "instances": ins}))
    return p


def grids_file(tmp_path, **kw):
    d = {"schema": "p8_grids/1", "label": "t", "Z_GRID": [1.64, 1.96, 2.58, 5, 10], "LOUD_GRID": [0.01, 1.0, 1.3, 1.6]}
    d.update(kw)
    d = {k: v for k, v in d.items() if v is not None}
    p = tmp_path / "grids.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


# ---------------------------------------------------------------------------------------------- the grids file of the package
def test_the_widened_grids_follow_their_rule_and_keep_every_plan_value():
    d = yaml.safe_load(GRIDS.read_text())
    assert d["schema"] == "p8_grids/1" and d["label"] == "widened-DEC-63" and d["decision"] == "DEC-63"
    assert d["Z_GRID"] == [1.64, 1.96, 2.58] + [5 * 2 ** j for j in range(10)] and d["Z_GRID"][-1] == 2560
    assert d["LOUD_GRID"] == [0.5 * 2.0 ** -j for j in range(8, -1, -1)] + [1.0, 1.3, 1.6] and d["LOUD_GRID"][0] == 0.001953125
    assert set(d) == {"schema", "label", "decision", "rule", "Z_GRID", "LOUD_GRID"}  # the other three grids are the grids of the PLAN
    for k in ("Z_GRID", "LOUD_GRID"):
        assert all(v in d[k] for v in C[k]) and d[k] == sorted(d[k]) and len(set(d[k])) == len(d[k])
    assert 2560 > 1320.45 and d["LOUD_GRID"][2] < 0.009  # covers the largest z and the smallest loudness ratio of the 7 instances
    c2, info = cal.load_grids(GRIDS, C)
    assert len(list(cal.grid(c2))) == 13 * 3 * 12 * 3 * 4 == 5616
    assert c2["REFF_GRID"] == C["REFF_GRID"] and c2["DELTA_GRID"] == C["DELTA_GRID"] and c2["TAU_GRID"] == C["TAU_GRID"]
    assert info["label"] == "widened-DEC-63" and info["file"] == "p8_grids_widened.yaml" and len(info["sha256"]) == 64


def test_the_plan_constants_are_not_touched():
    assert C["Z_GRID"] == [1.64, 1.96, 2.58] and C["LOUD_GRID"] == [1.0, 1.3, 1.6]
    cal.load_grids(GRIDS, C)
    assert C["Z_GRID"] == [1.64, 1.96, 2.58]  # load_grids returns a copy


# ---------------------------------------------------------------------------------------------- what a grids file may be
@pytest.mark.parametrize("kw, msg", [
    (dict(Z_GRID=[1.96, 2.58, 5]), "must contain every value of the PLAN grid; missing \\[1.64\\]"),
    (dict(Z_GRID=[1.64, 2.58, 1.96, 5]), "strictly ascending"),
    (dict(Z_GRID=[1.64, 1.96, 1.96, 2.58]), "strictly ascending"),
    (dict(LOUD_GRID=[]), "list of numbers"),
    (dict(LOUD_GRID=[0.01, "x", 1.0, 1.3, 1.6]), "list of numbers"),
    (dict(label=None), "label is missing"),
    (dict(schema="p8_grids/2"), "not a p8_grids/1 file"),
    (dict(TAU_GRID=[0.4, 0.5, 0.6, 0.7], BOGUS=[1]), "unknown keys"),
])
def test_a_grids_file_must_be_a_widening(tmp_path, kw, msg):
    with pytest.raises(ValueError, match=msg):
        cal.load_grids(grids_file(tmp_path, **kw), C)


def test_a_file_without_a_grid_is_refused(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text(yaml.safe_dump({"schema": "p8_grids/1", "label": "x"}))
    with pytest.raises(ValueError, match="no grid in the file"):
        cal.load_grids(p, C)


def test_another_grid_may_be_widened_too_when_it_keeps_the_plan_values(tmp_path):
    c2, _ = cal.load_grids(grids_file(tmp_path, TAU_GRID=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8]), C)
    assert c2["TAU_GRID"][0] == 0.3 and len(list(cal.grid(c2))) == 5 * 3 * 4 * 3 * 6


# ---------------------------------------------------------------------------------------------- without --grids nothing changes
def test_without_a_grids_file_the_output_is_that_of_the_plan(tmp_path):
    p = instances_file(tmp_path)
    text, rec = cal.build(p, C)
    assert "grids" not in rec and "grids:" not in text and "grids_sha256" not in text and rec["n_combinations"] == 324
    text2, rec2 = cal.build(p, C, None)
    assert text == text2 and rec == rec2


def test_as_written_every_instance_is_inconclusive_and_every_combination_scores_zero(tmp_path):
    _, rec = cal.build(instances_file(tmp_path), C)
    assert {r["score"] for r in rec["table"]} == {0} and {r["n_inconclusive"] for r in rec["table"]} == {7}
    assert rec["selected"] == dict(Z_STAR=1.64, REFF_STAR=5, LOUD_STAR=1.0, DELTA_STAR=0.02, TAU_STAR=0.4) and rec["score"] == 0 and rec["n_inconclusive"] == 7


def test_widened_the_table_values_give_a_score_with_no_wrong_verdict(tmp_path):
    c2, info = cal.load_grids(GRIDS, C)
    text, rec = cal.build(instances_file(tmp_path), c2, info)
    assert rec["n_combinations"] == 5616 and rec["grids"]["label"] == "widened-DEC-63"
    assert rec["selected"] == dict(Z_STAR=2560, REFF_STAR=5, LOUD_STAR=0.001953125, DELTA_STAR=0.02, TAU_STAR=0.7)  # first in grid order of the 18 best
    assert (rec["score"], rec["n_inconclusive"]) == (4, 3) and max(r["n_wrong"] for r in rec["table"] if r["score"] == 4) == 0
    assert "grids: widened-DEC-63" in text and f"grids_sha256: {info['sha256']}" in text
    ths = yaml.safe_load(text)
    assert ths["Z_STAR"] == 2560 and ths["grids"].startswith("widened-DEC-63") and ths["grids_sha256"] == info["sha256"]
    assert pc.load_thresholds is not None


def test_thresholds_file_can_be_read_by_the_loader(tmp_path):
    c2, info = cal.load_grids(GRIDS, C)
    text, _ = cal.build(instances_file(tmp_path), c2, info)
    f = tmp_path / "t.yaml"
    f.write_text(text)
    d = pc.load_thresholds(f)
    assert d["Z_STAR"] == 2560 and d["LOUD_STAR"] == 0.001953125 and d["calibrated"] is True


# ---------------------------------------------------------------------------------------------- the command line and G8.6
def test_cli_writes_and_checks_both_calibrations(tmp_path, capsys):
    inst = instances_file(tmp_path)
    out_a, rec_a = tmp_path / "a.yaml", tmp_path / "a.json"
    out_w, rec_w = tmp_path / "w.yaml", tmp_path / "w.json"
    assert cal.main(["--instances", str(inst), "--out", str(out_a), "--record", str(rec_a)]) == 0
    assert cal.main(["--instances", str(inst), "--grids", str(GRIDS), "--out", str(out_w), "--record", str(rec_w)]) == 0
    printed = capsys.readouterr().out
    assert "grids: the PLAN grids  (324 combinations)" in printed and "grids: widened-DEC-63  (5616 combinations)" in printed
    assert cal.main(["--instances", str(inst), "--out", str(out_a), "--record", str(rec_a), "--check"]) == 0
    assert cal.main(["--instances", str(inst), "--grids", str(GRIDS), "--out", str(out_w), "--record", str(rec_w), "--check"]) == 0
    assert "G8.6 PASS" in capsys.readouterr().out
    # the widened files do not pass the check made on the grids of the PLAN, and the other way round
    assert cal.main(["--instances", str(inst), "--out", str(out_w), "--record", str(rec_w), "--check"]) == 1
    assert cal.main(["--instances", str(inst), "--grids", str(GRIDS), "--out", str(out_a), "--record", str(rec_a), "--check"]) == 1


def test_g86_fails_when_the_file_on_disk_was_edited_or_the_instances_changed(tmp_path):
    inst = instances_file(tmp_path)
    out_w, rec_w = tmp_path / "w.yaml", tmp_path / "w.json"
    args = ["--instances", str(inst), "--grids", str(GRIDS), "--out", str(out_w), "--record", str(rec_w)]
    assert cal.main(args) == 0 and cal.main(args + ["--check"]) == 0
    out_w.write_text(out_w.read_text().replace("TAU_STAR: 0.7", "TAU_STAR: 0.6"))
    assert cal.main(args + ["--check"]) == 1
    assert cal.main(args) == 0 and cal.main(args + ["--check"]) == 0
    d = json.loads(inst.read_text())
    d["instances"][0]["m"] = 0.5
    inst.write_text(json.dumps(d))
    assert cal.main(args + ["--check"]) == 1  # the instances file is another one now (its sha256 is in both outputs)


def test_a_bad_grids_file_is_an_error_not_a_crash(tmp_path, capsys):
    inst = instances_file(tmp_path)
    bad = grids_file(tmp_path, Z_GRID=[1.96, 5])
    assert cal.main(["--instances", str(inst), "--grids", str(bad), "--out", str(tmp_path / "o.yaml"), "--record", str(tmp_path / "o.json")]) == 2
    assert "STOP:" in capsys.readouterr().out and not (tmp_path / "o.yaml").exists()


def test_the_grid_file_is_part_of_the_hash_so_a_changed_file_changes_the_output(tmp_path):
    inst = instances_file(tmp_path)
    c1, i1 = cal.load_grids(grids_file(tmp_path), C)
    c2, i2 = cal.load_grids(grids_file(tmp_path, Z_GRID=[1.64, 1.96, 2.58, 5, 10, 20]), C)
    assert i1["sha256"] != i2["sha256"] and cal.build(inst, c1, i1)[0] != cal.build(inst, c2, i2)[0]
