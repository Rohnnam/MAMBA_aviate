"""P8.16, P8.17 (DEC-65): the clean audit on made-up flights. Every statistic is the locked one; these tests check the wiring, the rules of DEC-65 and the records."""
import json

import numpy as np
import pytest

from audit import p8_constants as pc
from audit import p8_instances as pi
from audit import p8_metrics as pm
from audit import p8e_core as core
from audit import status as st

import p8c_rig as rig
from p8e_rig import C, D, SIG_DUR, SIG_OAT, TH, make_folds

@pytest.fixture(scope="module")
def made():
    return make_folds()


# ------------------------------------------------------------------------------------------------ inputs
def test_make_fold_checks_the_arrays():
    folds, table = make_folds(n_folds=1)
    f = folds[0]
    args = (f["fold"], f["ids"], f["y"], f["y_class"], f["prob"], f["R"], f["m"], f["rel"], table, f["dtw"])
    core.make_fold(*args)
    bad_class = f["y_class"].copy()
    bad_class[-1] = 3  # an after-flight with a class
    with pytest.raises(ValueError, match="y_class"):
        core.make_fold(args[0], args[1], args[2], bad_class, *args[4:])
    with pytest.raises(ValueError, match="both labels"):
        core.make_fold(args[0], args[1], np.ones_like(f["y"]), f["y_class"], *args[4:])
    with pytest.raises(ValueError, match="prob"):
        core.make_fold(*args[:4], f["prob"] * 3, *args[5:])
    with pytest.raises(ValueError, match="shape"):
        core.make_fold(*args[:6], f["m"][:-1], *args[7:])
    ids_dup = f["ids"].copy()
    ids_dup[1] = ids_dup[0]
    with pytest.raises(ValueError, match="unique"):
        core.make_fold(args[0], ids_dup, *args[2:])


def test_dtw_problems_names_missing_flights(made):
    folds, table = made
    fd = folds[0]
    assert core.dtw_problems(fd) == []
    broken = dict(fd)
    broken["dtw"] = {**fd["dtw"], "before_ids": fd["dtw"]["before_ids"][1:], "after_ids": fd["dtw"]["after_ids"][2:]}
    msgs = core.dtw_problems(broken)
    assert any("before-flights" in m for m in msgs) and any("after-flights" in m for m in msgs)


# ------------------------------------------------------------------------------------------------ one audit
def test_binary_audit_is_class_statistics_plus_table_p8a(made):
    folds, table = made
    fd = folds[0]
    e = core.audit_subset(fd, np.ones(fd["ids"].size, bool), C, TH, SIG_OAT, SIG_DUR, "binary task")
    assert e["audited"] and e["stats"] is not None and e["n_rows"] == fd["ids"].size
    # the same numbers from the locked function directly
    s, a = pi.class_statistics(fd["R"], fd["y"], fd["prob"], fd["ids"], table, fd["dtw"], C, SIG_OAT, SIG_DUR)
    for k in ("z", "r_eff", "loudness", "mp_drop", "n_before"):
        assert e["stats"][k] == s[k]
    bef = a[fd["y"][a] == 1]
    msum = pi.summarize_m(fd["m"][bef], fd["rel"][bef], C["IG_COMPLETENESS_TOL"])
    assert e["m"]["median"] == msum["median"]
    v = st.table_p8a(s["z"], s["mp_drop"], s["r_eff"], s["loudness"], s["n_before"], msum["median"], TH, C["MIN_CLASS_FLIGHTS"], C["ATTR_BAND"])
    assert (e["class_audit"], e["step"], e["status"]) == (v["class_audit"], v["step"], v["status"])


def test_a_class_is_audited_against_all_after_flights(made):
    folds, _ = made
    fd = folds[1]
    rec, _ = core.audit_fold(fd, C, TH, SIG_OAT, SIG_DUR, log=lambda s: None)
    by = {e["class"]: e for e in rec["classes"]}
    assert set(by) == {1, 2, 3}
    n_after = int((fd["y"] == 0).sum())
    for cl in (1, 2):
        e = by[cl]
        assert e["audited"] and e["n_set"] == int((fd["y_class"] == cl).sum()) + n_after and e["n_before"] == int((fd["y_class"] == cl).sum())
    # class 1 has 30, class 2 has 25 and class 3 has 5 of the 60 before-flights (np.resize repeats the pattern); counts follow the data
    assert sum(e["n_before_raw"] for e in rec["classes"]) == rec["n_before"]


def test_a_small_class_is_not_run_and_is_inconclusive_at_step_1(made):
    folds, _ = made
    fd = folds[0]
    # class 3: fewer than MIN_CLASS_FLIGHTS (10) before-flights
    e = core.audit_subset(fd, (fd["y_class"] == 3) | (fd["y"] == 0), C, TH, SIG_OAT, SIG_DUR, "class 3")
    assert not e["audited"] and e["class_audit"] == st.INCONCLUSIVE and e["step"] == 1 and e["status"] == st.INCONCLUSIVE
    assert e["stats"] is None and e["m"] is None and e["n_before_raw"] == int((fd["y_class"] == 3).sum()) and "MIN_CLASS_FLIGHTS" in e["reason"]
    # the verdict is the table's own: step 1 whatever the other numbers
    assert st.table_p8a(1.0, 0.0, 10.0, 1.0, e["n_before"], 0.9, TH, C["MIN_CLASS_FLIGHTS"], C["ATTR_BAND"])["class_audit"] == st.INCONCLUSIVE


def test_audit_rows_leave_out_flights_without_a_profile():
    folds, table = make_folds(n_folds=1, no_profile=(10001, 10002))
    fd = folds[0]
    e = core.audit_subset(fd, np.ones(fd["ids"].size, bool), C, TH, SIG_OAT, SIG_DUR, "binary task")
    assert e["n_rows"] == fd["ids"].size - 2 and e["n_before"] == 59 and e["n_after"] == 59 and e["stats"]["n_left_out"] == 2


def test_the_audit_is_deterministic(made):
    folds, _ = made
    a = core.audit_subset(folds[2], np.ones(folds[2]["ids"].size, bool), C, TH, SIG_OAT, SIG_DUR, "binary task")
    b = core.audit_subset(folds[2], np.ones(folds[2]["ids"].size, bool), C, TH, SIG_OAT, SIG_DUR, "binary task")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ------------------------------------------------------------------------------------------------ the status of each flight
def test_flight_status_follows_steps_4_to_6_after_a_passed_class_audit():
    m = np.array([0.9, 0.75, 0.7, 0.69, 0.651, 0.65, 0.5, np.nan])
    s = core.flight_statuses(m, st.PASS, TH, 0.05)
    assert list(s) == [st.VALIDATED, st.VALIDATED, st.INCONCLUSIVE, st.INCONCLUSIVE, st.INCONCLUSIVE, st.CONTEXT_DRIVEN, st.CONTEXT_DRIVEN, st.INCONCLUSIVE]


def test_flight_status_after_a_failed_or_inconclusive_class_audit_does_not_read_m():
    m = np.array([0.9, 0.1, np.nan])
    assert set(core.flight_statuses(m, st.FAIL, TH, 0.05)) == {st.CONTEXT_DRIVEN}
    assert set(core.flight_statuses(m, st.INCONCLUSIVE, TH, 0.05)) == {st.INCONCLUSIVE}


def test_status_counts_cover_every_flight_in_each_grouping(made):
    folds, _ = made
    rec, rows = core.run_clean_audit(folds, C, TH, SIG_OAT, SIG_DUR, log=lambda s: None)
    n = sum(f["ids"].size for f in folds)
    sc = rec["status_counts"]
    assert sc["all"]["n"] == n and sum(sc["all"][k] for k in core.STATUSES) == n
    for group in (sc["by_fold"], sc["by_label"], sc["by_flag"]):
        assert sum(c["n"] for c in group.values()) == n
        assert all(sum(c[k] for k in core.STATUSES) == c["n"] for c in group.values())
    assert set(sc["by_fold"]) == {"0", "1", "2", "3"} and set(sc["by_label"]) == {"before", "after"} and set(sc["by_flag"]) == {"flagged", "not_flagged"}
    assert sc["by_flag"]["flagged"]["n"] == int((rows["prob"] >= 0.5).sum())
    assert len(rows["status"]) == n == len(rows["master_index"]) == len(rows["m"])


# ------------------------------------------------------------------------------------------------ the pooled summary
def test_matched_positions_gives_the_pairs_of_matched_pair_stats(made):
    folds, table = made
    fd = folds[0]
    a, op_a = pi.audit_set(fd["ids"], fd["y"], table)
    pos, info = core.matched_positions(fd["ids"][a], fd["y"][a], op_a, fd["dtw"], SIG_OAT, SIG_DUR, C["MATCH_KEEP_QUANTILE"])
    ref = pi.matched_pair_stats(fd["ids"][a], fd["y"][a], fd["prob"][a], op_a, fd["dtw"], SIG_OAT, SIG_DUR, C["MATCH_KEEP_QUANTILE"])
    assert pos.size == ref["n_matched_flights"] and info["n_pairs"] == ref["n_pairs"] and info["threshold"] == ref["threshold"]
    assert pm.matched_pair_drop(fd["y"][a], fd["prob"][a], pos) == ref["drop"]


def test_pooled_audit_of_one_fold_is_the_binary_audit_of_that_fold(made):
    folds, _ = made
    one = [folds[0]]
    p = core.pooled_audit(one, C, TH, SIG_OAT, SIG_DUR)
    b = core.audit_subset(folds[0], np.ones(folds[0]["ids"].size, bool), C, TH, SIG_OAT, SIG_DUR, "binary task")
    for k in ("z", "r_eff", "loudness", "mp_drop", "n_before"):
        assert p["stats"][k] == pytest.approx(b["stats"][k], rel=1e-12, abs=1e-12)
    assert p["m"]["median"] == b["m"]["median"] and (p["class_audit"], p["status"]) == (b["class_audit"], b["status"])


def test_pooled_audit_is_labelled_and_unions_the_matched_sets(made):
    folds, _ = made
    p = core.pooled_audit(folds, C, TH, SIG_OAT, SIG_DUR)
    assert p["label"] == "pooled over four fold models" and p["n_folds"] == 4 and "no rule reads it" in p["note"]
    assert p["stats"]["n_rows"] == sum(f["ids"].size for f in folds) and set(p["stats"]["n_pairs_by_fold"]) == {0, 1, 2, 3}
    assert p["stats"]["n_pairs"] == sum(p["stats"]["n_pairs_by_fold"].values())


# ------------------------------------------------------------------------------------------------ the record
def test_the_clean_audit_record_has_what_dec65_lists(made):
    folds, _ = made
    rec, rows = core.run_clean_audit(folds, C, TH, SIG_OAT, SIG_DUR, log=lambda s: None)
    assert rec["schema"] == "p8_clean/1" and rec["decision"] == "DEC-65"
    assert [r["fold"] for r in rec["folds"]] == [0, 1, 2, 3]
    for r in rec["folds"]:
        assert r["binary_task"]["label"] == "binary task" and "auroc" in r and "ba" in r and r["status_counts"]["n"] == r["n"]
        assert [e["class"] for e in r["classes"]] == sorted(e["class"] for e in r["classes"])
    assert rec["binary_task_folds"]["n"] == 4 and sum(rec["binary_task_folds"][k] for k in core.STATUSES) == 4
    assert set(rec["by_class"]) == {"1", "2", "3"}
    v3 = rec["by_class"]["3"]
    assert v3["n_folds_present"] == 4 and v3["n_folds_audited"] == 0 and v3["verdicts"][st.INCONCLUSIVE] == 4  # no merging across folds: four INCONCLUSIVE folds
    assert rec["identity_probe"]["available"] is False and "predefined" in rec["identity_probe"]["reason"]
    json.loads(json.dumps(rec))  # serializable
    assert set(rows) == {"master_index", "fold", "y", "y_class", "prob", "m", "status"}


def test_every_flight_status_comes_from_its_folds_binary_audit(made):
    folds, _ = made
    rec, rows = core.run_clean_audit(folds, C, TH, SIG_OAT, SIG_DUR, log=lambda s: None)
    for r in rec["folds"]:
        sel = rows["fold"] == r["fold"]
        ca = r["binary_task"]["class_audit"]
        got = rows["status"][sel]
        if ca == st.FAIL:
            assert set(got) == {st.CONTEXT_DRIVEN}
        elif ca == st.INCONCLUSIVE:
            assert set(got) == {st.INCONCLUSIVE}
        else:
            assert list(got) == list(core.flight_statuses(rows["m"][sel], st.PASS, TH, C["ATTR_BAND"]))


def test_thresholds_that_force_each_class_audit_result(made):
    folds, _ = made
    fd = folds[0]
    sel = np.ones(fd["ids"].size, bool)
    fail = core.audit_subset(fd, sel, C, {**TH, "Z_STAR": 1e12, "DELTA_STAR": -1.0}, SIG_OAT, SIG_DUR, "binary task")      # any matched-pair drop is above -1
    assert (fail["class_audit"], fail["step"], fail["status"]) == (st.FAIL, 2, st.CONTEXT_DRIVEN)
    inc = core.audit_subset(fd, sel, C, {**TH, "REFF_STAR": 1e9}, SIG_OAT, SIG_DUR, "binary task")        # R_eff is below 1e9
    assert (inc["class_audit"], inc["step"], inc["status"]) == (st.INCONCLUSIVE, 1, st.INCONCLUSIVE)
    ok = core.audit_subset(fd, sel, C, {**TH, "Z_STAR": 1e12, "DELTA_STAR": 1e9, "TAU_STAR": 0.0}, SIG_OAT, SIG_DUR, "binary task")  # nothing fails; m >= 0 is far from the band 0.05 only above 0.05
    assert ok["class_audit"] == st.PASS and ok["status"] == st.VALIDATED
