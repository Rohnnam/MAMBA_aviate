"""P8.10, P8.11, G8.5 (DEC-62). The removal test, the audit rows, the matched-pair drop, the class statistics, the m summary, the entries that scripts/calibrate.py reads."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from audit import p8_constants as pc
from audit import p8_flights as pf
from audit import p8_instances as pi
from audit import p8_suite as su
from audit import status as st

import p8c_rig as rig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate as cal  # noqa: E402

C = pc.constants()
OAT_K, DUR_K = pf.SUMMARY_NAMES.index("oat_mean"), pf.SUMMARY_NAMES.index("duration")


def probs(n_pos, n_neg, right_pos, right_neg):
    """y and probabilities with the given number of correct flights (at 0.5) in each class."""
    y = np.array([1] * n_pos + [0] * n_neg)
    p = np.array([0.9] * right_pos + [0.1] * (n_pos - right_pos) + [0.1] * right_neg + [0.9] * (n_neg - right_neg))
    return y, p


# ------------------------------------------------------------------------------------------------ P8.10
def test_removal_test_is_reliant_at_the_limit_and_above_not_below():
    y, p_with = probs(20, 20, 16, 16)  # BA 0.80
    _, p_wo_edge = probs(20, 20, 15, 15)  # BA 0.75: drop 0.05 up to the last bit of the float
    _, p_wo_near = probs(20, 20, 15, 16)  # BA 0.775: drop 0.025
    _, p_wo_big = probs(20, 20, 10, 10)  # BA 0.50
    r = pi.removal_test(y, p_with, y, p_wo_edge, C["REMOVAL_DROP_MIN"])
    assert r["drop"] == pytest.approx(0.05) and r["reliant"] is True  # drop >= REMOVAL_DROP_MIN
    assert pi.removal_test(y, p_with, y, p_wo_near, 0.05)["reliant"] is False
    big = pi.removal_test(y, p_with, y, p_wo_big, 0.05)
    assert big["reliant"] and big["ba_with"] == pytest.approx(0.8) and big["ba_without"] == pytest.approx(0.5) and big["n_with"] == 40
    neg = pi.removal_test(y, p_wo_big, y, p_with, 0.05)  # BA(with) below BA(without): a negative drop is not reliant
    assert neg["drop"] < 0 and neg["reliant"] is False


def test_removal_test_with_a_missing_class_is_not_reliant():
    y, p = probs(20, 0, 15, 0)
    y2, p2 = probs(20, 20, 10, 10)
    r = pi.removal_test(y, p, y2, p2, 0.05)
    assert np.isnan(r["drop"]) and r["reliant"] is False


# ------------------------------------------------------------------------------------------------ P8.11
def test_audit_rows_leave_out_flights_without_profile_or_summary():
    ids = np.arange(100, 110)
    table = rig.make_table(ids, no_profile=[103], nan_oat=[106])
    y = ids % 2
    a, op = pi.audit_set(ids, y, table)
    assert a.tolist() == [0, 1, 2, 4, 5, 7, 8, 9] and op.shape == (8, 5) and np.isfinite(op).all()
    assert np.array_equal(op[:, OAT_K], table["oat_mean"][a])


def test_the_f5_shift_goes_into_the_oat_summary_of_before_flights_only():
    ids = np.arange(100, 110)
    table = rig.make_table(ids)
    y = ids % 2
    _, op0 = pi.audit_set(ids, y, table)
    _, op1 = pi.audit_set(ids, y, table, oat_shift_before=12.5)
    d = op1 - op0
    assert np.allclose(d[y == 1, OAT_K], 12.5) and np.allclose(d[y == 0, OAT_K], 0.0)
    other = [k for k in range(5) if k != OAT_K]
    assert np.array_equal(op1[:, other], op0[:, other])


def test_a_flight_that_is_not_in_the_table_stops():
    table = rig.make_table(np.arange(100, 105))
    with pytest.raises(KeyError, match="not in the flight table"):
        pi.audit_set(np.arange(100, 106), np.arange(100, 106) % 2, table)


def matched_example():
    """4 before and 4 after flights, equal OAT and duration, the DTW cost 256 * i on the diagonal and huge elsewhere: D_min = 0, 1, 2, 3."""
    ids = np.array([101, 100, 103, 102, 105, 104, 107, 106])  # interleaved
    y = ids % 2
    n = 256
    dtw = np.full((4, 4), 256.0 * 100)
    dtw[np.arange(4), np.arange(4)] = n * np.arange(4)
    f = {"dtw": dtw, "before_ids": np.array([101, 103, 105, 107]), "after_ids": np.array([100, 102, 104, 106]), "n_points": np.int64(n)}
    op = np.zeros((8, 5))
    op[:, OAT_K], op[:, DUR_K] = 10.0, 1000.0
    return ids, y, f, op


def test_matched_pairs_keep_the_better_half_and_the_drop_is_ba_all_minus_ba_matched():
    ids, y, f, op = matched_example()
    # right on the matched flights (101, 103 and 100, 102), wrong on the others
    right = np.isin(ids, [101, 103, 100, 102])
    prob = np.where(right == (y == 1), 0.9, 0.1)
    r = pi.matched_pair_stats(ids, y, prob, op, f, sigma_oat=5.0, sigma_dur=100.0, keep_quantile=0.5)
    assert r["n_pairs"] == 2 and r["n_matched_flights"] == 4 and r["n_before"] == 4 and r["n_after"] == 4
    assert r["ba_all"] == pytest.approx(0.5) and r["ba_matched"] == pytest.approx(1.0) and r["drop"] == pytest.approx(-0.5)
    assert r["threshold"] == pytest.approx(1.5)


def test_matched_pairs_follow_oat_and_duration_too():
    ids, y, f, op = matched_example()
    op = op.copy()
    pos = {int(i): k for k, i in enumerate(ids)}
    op[pos[101], OAT_K] += 50.0  # the first before-flight is now 10 sigma_OAT away from every after-flight: D_min = 0 + 10, no longer 0
    prob = np.where(y == 1, 0.9, 0.1)
    prob[pos[101]] = 0.1  # the model is wrong on this one flight
    r = pi.matched_pair_stats(ids, y, prob, op, f, sigma_oat=5.0, sigma_dur=100.0, keep_quantile=0.5)
    # D_min of the four before-flights: 10, 1, 2, 3 -> the 0.5 quantile is 2.5 -> the kept pairs are those of 103 and 105 (with the after-flights 102 and 104)
    assert r["threshold"] == pytest.approx(2.5) and r["n_pairs"] == 2 and r["n_matched_flights"] == 4
    assert r["ba_all"] == pytest.approx(0.875) and r["ba_matched"] == pytest.approx(1.0) and r["drop"] == pytest.approx(-0.125)
    # a different duration does the same through sigma_duration
    op2 = op.copy()
    op2[pos[101], OAT_K] -= 50.0
    op2[pos[101], DUR_K] += 1000.0
    r2 = pi.matched_pair_stats(ids, y, prob, op2, f, sigma_oat=5.0, sigma_dur=100.0, keep_quantile=0.5)
    assert r2["threshold"] == pytest.approx(2.5) and r2["drop"] == pytest.approx(-0.125)


def test_a_flight_missing_from_the_dtw_table_stops():
    ids, y, f, op = matched_example()
    f = dict(f, before_ids=np.array([101, 103, 105, 999]))
    with pytest.raises(ValueError, match="not in the DTW table"):
        pi.matched_pair_stats(ids, y, np.full(8, 0.5), op, f, 5.0, 100.0, 0.5)


def states(n=60, d=12, seed=0, strength=3.0):
    rng = np.random.default_rng(seed)
    ids = np.arange(100, 100 + n)
    y = (ids % 2).astype(int)
    r = rng.normal(size=(n, d)) * 0.5
    r[:, 0] += strength * y  # the label lies along the top direction
    return ids, y, r.astype(np.float32)


def test_class_statistics_on_made_up_states():
    ids, y, r = states()
    table = rig.make_table(ids, no_profile=[105])
    f = rig.make_dtw(ids, table)
    prob = 1.0 / (1.0 + np.exp(-(r[:, 0] - 1.5)))
    s, a = pi.class_statistics(r, y, prob, ids, table, f, C, sigma_oat=5.0, sigma_dur=12.0)
    assert s["n_set"] == 60 and s["n_rows"] == 59 and s["n_left_out"] == 1 and a.size == 59 and 5 not in a.tolist()
    assert s["n_before"] + s["n_after"] == 59 and s["n_before"] == int((y[a] == 1).sum())
    assert s["z"] > 3 and s["k"] == C["OVERLAP_K"] == 3 and s["n_perm"] == C["N_PERM_AUDIT"] == 200
    assert 1.0 <= s["r_eff"] <= 12.0 and s["loudness"] > 0 and np.isfinite([s["mp_drop"], s["O"], s["ridge_alpha"]]).all()
    assert s["matched"]["n_before"] == s["n_before"] and s["matched"]["n_pairs"] >= 1
    # the same input gives the same numbers (seed 0)
    s2, _ = pi.class_statistics(r, y, prob, ids, table, f, C, sigma_oat=5.0, sigma_dur=12.0)
    assert s2["z"] == s["z"] and s2["mp_drop"] == s["mp_drop"] and s2["loudness"] == s["loudness"]


def test_a_label_that_is_not_in_the_states_gives_a_small_z():
    ids, y, r = states(strength=0.0, seed=4)
    table = rig.make_table(ids)
    s, _ = pi.class_statistics(r, y, np.full(60, 0.5), ids, table, rig.make_dtw(ids, table), C, 5.0, 12.0)
    assert abs(s["z"]) < 3


def test_the_status_table_accepts_the_statistics():
    ids, y, r = states()
    table = rig.make_table(ids)
    s, _ = pi.class_statistics(r, y, np.where(y == 1, 0.8, 0.2), ids, table, rig.make_dtw(ids, table), C, 5.0, 12.0)
    th = C["DEFAULT_THRESHOLDS"]
    out = st.table_p8a(s["z"], s["mp_drop"], s["r_eff"], s["loudness"], s["n_before"], 0.7, th, C["MIN_CLASS_FLIGHTS"], C["ATTR_BAND"])
    assert out["status"] in (st.VALIDATED, st.CONTEXT_DRIVEN, st.INCONCLUSIVE)
    assert s["n_before"] < C["MIN_CLASS_FLIGHTS"] and out["status"] == st.INCONCLUSIVE  # 30 before-flights: step 1


def test_summarize_m_leaves_undefined_flights_out_of_the_median():
    m = np.array([0.2, 0.4, np.nan, 0.8, 0.6])
    rel = np.array([0.01, 0.02, 0.04, 0.2, np.nan])
    s = pi.summarize_m(m, rel, 0.05)
    assert s["median"] == pytest.approx(0.5) and s["n"] == 5 and s["n_undefined"] == 1 and s["n_completeness_defined"] == 4
    assert s["share_completeness_ok"] == pytest.approx(0.75) and s["tolerance"] == 0.05
    e = pi.summarize_m(np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), 0.05)
    assert np.isnan(e["median"]) and e["n_undefined"] == 2


# ------------------------------------------------------------------------------------------------ the entries and G8.5
def removal(reliant, drop):
    return {"reliant": reliant, "ba_with": 0.9, "ba_without": 0.9 - drop, "drop": drop, "drop_min": 0.05}


def stats(**kw):
    d = {"z": 4.0, "r_eff": 12.0, "loudness": 1.5, "mp_drop": 0.08, "n_before": 500}
    d.update(kw)
    return d


def test_entries_have_what_calibrate_reads_and_excluded_ones_have_no_statistics():
    inc = pi.instance_entry(su.spec_of("F5a"), removal(True, 0.2), stats(), {"median": 0.3})
    exc = pi.instance_entry(su.spec_of("F7b"), removal(False, 0.01), None, None)
    assert inc["included"] and inc["expected"] == "CONTEXT-DRIVEN" and inc["m"] == 0.3 and inc["n_before"] == 500
    assert not exc["included"] and exc["expected"] == "VALIDATED" and exc["z"] is None and exc["m"] is None and "not reliant" in exc["reason"]


def test_calibrate_reads_the_instances_file_made_here(tmp_path):
    entries = [pi.instance_entry(su.spec_of("F5a"), removal(True, 0.2), stats(z=4.0, mp_drop=0.08), {"median": 0.3}),
               pi.instance_entry(su.spec_of("F7a"), removal(True, 0.1), stats(z=0.3, mp_drop=0.0), {"median": 0.8}),
               pi.instance_entry(su.spec_of("F6"), removal(False, 0.0), None, None)]
    p = tmp_path / "P8_instances.json"
    pi.write_json_atomic(p, {"schema": pi.SCHEMA_INSTANCES, "instances": entries})
    text, rec = cal.build(p, C)
    assert rec["calibrated"] and rec["n_included"] == 2 and rec["included_ids"] == ["F5a", "F7a"] and rec["excluded_ids"] == ["F6"]
    assert "included_ids: [F5a, F7a]" in text
    one = tmp_path / "one.json"
    pi.write_json_atomic(one, {"schema": pi.SCHEMA_INSTANCES, "instances": entries[:1] + entries[2:]})
    _, rec1 = cal.build(one, C)
    assert rec1["calibrated"] is False  # FB8.1: fewer than 2 included


def test_a_json_file_with_inf_and_nan_is_read_back(tmp_path):
    p = tmp_path / "x.json"
    pi.write_json_atomic(p, {"z": float("inf"), "m": float("nan")})
    d = json.loads(p.read_text())
    assert d["z"] == float("inf") and np.isnan(d["m"])


def test_g85_needs_the_controls_the_seven_runs_and_the_seven_tests():
    ok = {"ok": True, "n_complete": 4}
    assert pi.g85_record(7, 7, ok)["ok"] is True
    assert pi.g85_record(7, 7, {"ok": False, "n_complete": 3})["ok"] is False
    assert pi.g85_record(7, 7, None)["ok"] is False and pi.g85_record(7, 7, None)["controls_ok"] is None
    assert pi.g85_record(6, 6, ok)["ok"] is False and pi.g85_record(7, 6, ok)["ok"] is False


def test_run_problems_finds_every_difference():
    sp = su.spec_of("F5a")
    ctx = rig.make_ctx()
    desc, cnt = su.describe(sp, ctx), su.counts(sp, ctx)
    fit = {"seed": 0, "lr": 0.001, "batch_size": 16, "num_workers": 2}
    fstar = {"fit_config": dict(fit, num_workers=0), "model": "A1x_d64_m1", "model_config": {"a": 1}}
    cfg = {"instance": "F5a", "task": "P8.9", "decision": "DEC-62", "kind": "dev", "fold": 0, "smoke": False, "fit_config": dict(fit), "model": "A1x_d64_m1", "model_config": {"a": 1},
           "limits": {"train": None, "val": None}, "planted": json.loads(json.dumps(desc)), "n_train": cnt["train"]["n_kept"], "n_val": cnt["val"]["n_kept"]}
    assert pi.run_problems(cfg, fstar, sp, desc, cnt) == []  # num_workers is ignored
    for key, bad in (("instance", "F5b"), ("decision", "DEC-61"), ("fold", 1), ("smoke", True), ("model", "A0"), ("n_train", 7), ("model_config", {"a": 2})):
        p = pi.run_problems(dict(cfg, **{key: bad}), fstar, sp, desc, cnt)
        assert p, key
    assert pi.run_problems(dict(cfg, fit_config=dict(fit, lr=0.002)), fstar, sp, desc, cnt)
    assert pi.run_problems(dict(cfg, fit_config=dict(fit, seed=1)), fstar, sp, desc, cnt)
    assert pi.run_problems(dict(cfg, limits={"train": 64, "val": None}), fstar, sp, desc, cnt)
    assert pi.run_problems(dict(cfg, planted=dict(cfg["planted"], k=2.0)), fstar, sp, desc, cnt)
    assert pi.run_problems(cfg, None, sp, desc, cnt)


def test_a_cache_of_other_weights_is_not_used_and_not_deleted(tmp_path):
    calls = []
    make = lambda: (calls.append(1), {"a": np.arange(3)})[1]  # noqa: E731
    p = tmp_path / "c.npz"
    f = pi.cached(p, "sha1", [3, 1, 2], make, log=lambda s: None)
    assert f["a"].tolist() == [0, 1, 2] and len(calls) == 1 and p.is_file()
    f = pi.cached(p, "sha1", [3, 1, 2], make, log=lambda s: None)
    assert len(calls) == 1 and f["ids"].tolist() == [3, 1, 2]
    with pytest.raises(RuntimeError, match="other weights"):
        pi.cached(p, "sha2", [3, 1, 2], make, log=lambda s: None)
    with pytest.raises(RuntimeError, match="other flights"):
        pi.cached(p, "sha1", [3, 1], make, log=lambda s: None)
    assert p.is_file() and len(calls) == 1
