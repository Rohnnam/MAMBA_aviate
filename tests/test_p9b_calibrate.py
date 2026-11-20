"""P9B: grounding/calibrate.py on made-up run files in the real layouts (no real data, no torch)."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from grounding import calibrate as cal
from grounding import conformal as cf
from grounding import issue_scores as isc

N = 600


def sig(z):
    return 1 / (1 + np.exp(-z))


def make_fold(k, rng, n=N):
    z = rng.normal(0, 2, n)
    p1 = sig(z)
    yb = (rng.random(n) < p1).astype(np.int64)
    il = rng.normal(0, 2, (n, 19))
    ps = cf.softmax(il)
    yc = np.where(yb == 1, np.minimum((np.cumsum(ps, 1) < rng.random(n)[:, None]).sum(1), 18) + 1, 0).astype(np.int64)
    mi = (np.arange(n) + 10000 * k).astype(np.int64)
    p8 = {"R": rng.normal(0, 1, (n, 64)).astype(np.float32), "logit": z.astype(np.float32), "prob": p1.astype(np.float32), "y_binary": yb, "y_class": yc,
          "master_index": mi, "fold": np.int64(k)}
    p9 = {"issue_logits": il.astype(np.float32), "R": p8["R"], "logit": p8["logit"], "y_binary": yb, "y_class": yc, "master_index": mi, "fold": np.int64(k)}
    return p8, p9


def make_ncmapss(rng):
    unit = np.repeat([2, 5, 10, 16, 11, 14, 15], 60)
    split = np.repeat([0, 0, 1, 1, 2, 2, 2], 60)
    cycle = np.tile(np.arange(60), 7)
    y = np.tile(np.linspace(80, 20, 60), 7)
    return {"unit": unit, "cycle": cycle, "split": split, "y": y, "rul": (y + rng.normal(0, 4, y.size)).astype(np.float32)}


def make_root(tmp_path, alpha=0.1, seed=1, with_manifest=True):
    rng = np.random.default_rng(seed)
    root = Path(tmp_path)
    (root / isc.OOF_DIR).mkdir(parents=True)
    (root / isc.OUT_DIR).mkdir(parents=True)
    (root / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir()
    (root / "configs" / "plan_constants.yaml").write_text(yaml.safe_dump({"service": {"CONFORMAL_ALPHA": alpha}}), encoding="utf-8")
    lines = []
    for k in range(4):
        p8, p9 = make_fold(k, rng)
        np.savez(root / isc.OOF_DIR / f"F_dev{k}.npz", **p8)
        np.savez(root / isc.OUT_DIR / f"F_dev{k}.npz", **p9)
        lines.append(f"{isc.sha256_file(root / isc.OUT_DIR / f'F_dev{k}.npz')}  {isc.OUT_DIR}/F_dev{k}.npz")
    if with_manifest:
        (root / isc.MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / cal.NC_REPS_DIR).mkdir(parents=True)
    np.savez(root / cal.NC_REPS_DIR / f"{cal.NC_MODEL}.npz", **make_ncmapss(rng))
    (root / cal.NC_MANIFEST).write_text(f"{isc.sha256_file(root / cal.NC_REPS_DIR / (cal.NC_MODEL + '.npz'))}  {cal.NC_REPS_DIR}/{cal.NC_MODEL}.npz\n", encoding="utf-8")
    return root


def test_read_alpha_and_refuses_other_values(tmp_path):
    root = make_root(tmp_path)
    assert cal.read_alpha(root) == 0.1
    (root / "configs" / "plan_constants.yaml").write_text(yaml.safe_dump({"service": {"CONFORMAL_ALPHA": 0.05}}), encoding="utf-8")
    with pytest.raises(ValueError):
        cal.read_alpha(root)


def test_build_matches_a_direct_computation(tmp_path):
    root = make_root(tmp_path)
    c, r = cal.build(root)
    ng = cal.load_ngafid(root)
    q = cf.qhat(np.where(ng["y_binary"] == 1, 1 - ng["prob"].astype(np.float64), ng["prob"].astype(np.float64)), 0.1)
    assert c["ngafid"]["lac_binary"]["qhat"] == q
    # guard of the made-up data: the pooled value is not the value of any single fold (a defect that used one fold would show)
    singles = [cf.lac_calibrate_binary(ng["prob"][ng["fold"] == k], ng["y_binary"][ng["fold"] == k], 0.1) for k in range(4)]
    assert q not in singles
    assert c["ngafid"]["lac_binary"]["n_cal"] == 4 * N and c["ngafid"]["lac_binary"]["rank_k"] == cf.rank_index(4 * N, 0.1)
    assert c["ngafid"]["lac_binary"]["class_1_in_set_if_p1_at_least"] == 1 - q and c["ngafid"]["lac_binary"]["class_0_in_set_if_p1_at_most"] == q
    # the thresholds are the set function: class 1 is in the set exactly when p1 >= 1 - q, class 0 exactly when p1 <= q
    p1 = np.array([0.0, q / 2, 0.5, 1 - q / 2, 1.0, q + 0.01, 1 - q - 0.01])
    s = cf.lac_sets(cf.binary_probs(p1), q)
    assert s[:, 1].tolist() == (p1 >= 1 - q).tolist() and s[:, 0].tolist() == (p1 <= q).tolist()
    m = ng["y_binary"] == 1
    p = cf.softmax(ng["issue_logits"][m])
    y = ng["y_class"][m] - 1
    u = cf.u_from_keys(ng["master_index"][m], 0)
    assert c["ngafid"]["aps_issue"]["qhat"] == cf.qhat(cf.aps_scores(p, y, u), 0.1)
    assert c["ngafid"]["aps_issue"]["n_cal"] == int(m.sum()) and c["ngafid"]["aps_issue"]["randomized"] is True
    assert c["schema"] == cal.SCHEMA_CAL and c["alpha"] == 0.1 and c["target_coverage"] == 0.9 and c["u_seed"] == 0
    assert len(c["inputs_sha256"]) == 9
    assert r["schema"] == cal.SCHEMA_REC and "R9.1" in r["records"]
    json.dumps(c, allow_nan=False)
    json.dumps(r, allow_nan=False)


def test_leave_one_fold_out_is_a_real_leave_one_out(tmp_path):
    root = make_root(tmp_path)
    ng = cal.load_ngafid(root)
    loo = cal.loo_ngafid(ng, 0.1)
    assert [f["fold"] for f in loo["lac_binary"]["per_fold"]] == [0, 1, 2, 3]
    f2 = loo["lac_binary"]["per_fold"][2]
    tr, te = ng["fold"] != 2, ng["fold"] == 2
    q = cf.lac_calibrate_binary(ng["prob"][tr], ng["y_binary"][tr], 0.1)
    assert f2["qhat"] == q and f2["n"] == int(te.sum())
    assert f2["qhat"] != cal.calibrate_ngafid(ng, 0.1)["lac_binary"]["qhat"]          # not the pooled value
    assert loo["lac_binary"]["pooled"]["n"] == 4 * N
    p, y, keys, f = cal.issue_arrays(ng)
    u = cf.u_from_keys(keys, 0)
    for j in range(4):
        q2 = cf.qhat(cf.aps_scores(p[f != j], y[f != j], u[f != j]), 0.1)
        assert loo["aps_issue"]["per_fold"][j]["qhat"] == q2 and loo["aps_issue"]["per_fold"][j]["n"] == int((f == j).sum())
        assert q2 != cal.calibrate_ngafid(ng, 0.1)["aps_issue"]["qhat"]
    # coverage of the made-up world is near the target (made-up data are exchangeable here)
    assert abs(loo["lac_binary"]["pooled"]["coverage"] - 0.9) < 0.04
    assert abs(loo["aps_issue"]["pooled"]["coverage"] - 0.9) < 0.05
    pc = loo["aps_issue"]["per_class"]
    assert [c["class"] for c in pc] == list(range(1, 20)) and sum(c["n"] for c in pc) == loo["aps_issue"]["pooled"]["n"]
    assert "both_rate" in loo["lac_binary"]["pooled"]


def test_ncmapss_calibrates_on_val_and_measures_on_eval(tmp_path):
    root = make_root(tmp_path)
    d = cal.load_ncmapss(root)
    c, r = cal.ncmapss_records(d, 0.1)
    val, ev = d["split"] == 1, d["split"] == 2
    q = cf.qhat(np.abs(d["y"][val] - d["rul"][val].astype(np.float64)), 0.1)
    assert c["qhat"] == q and c["n_cal"] == 120 and c["val_units"] == [10, 16] and c["rank_k"] == cf.rank_index(120, 0.1)
    assert r["eval_units"] == [11, 14, 15] and r["n_eval"] == 180 and r["mean_interval_width"] == 2 * q
    inside = np.abs(d["y"][ev] - d["rul"][ev].astype(np.float64)) <= q
    assert r["coverage_eval"] == float(inside.mean())
    assert abs(sum(u["coverage"] * u["n"] for u in r["per_unit"]) / 180 - r["coverage_eval"]) < 1e-12
    # R15: changing the EVAL predictions does not change qhat; changing the VAL predictions does
    d2 = dict(d)
    d2["rul"] = d["rul"].copy()
    d2["rul"][ev] += 50
    assert cal.ncmapss_records(d2, 0.1)[0]["qhat"] == q
    d3 = dict(d)
    d3["rul"] = d["rul"].copy()
    d3["rul"][val] += 50
    assert cal.ncmapss_records(d3, 0.1)[0]["qhat"] != q


def test_ncmapss_refuses_bad_files(tmp_path):
    root = make_root(tmp_path)
    d = cal.load_ncmapss(root)
    bad = dict(d)
    bad["rul"] = d["rul"].copy()
    bad["rul"][np.flatnonzero(d["split"] == 2)[0]] = np.nan
    with pytest.raises(ValueError):
        cal.ncmapss_records(bad, 0.1)
    bad = dict(d)
    bad["split"] = np.where(d["split"] == 1, 0, d["split"])
    with pytest.raises(ValueError):
        cal.ncmapss_records(bad, 0.1)
    bad = dict(d)
    bad["unit"] = np.where(d["split"] == 2, 10, d["unit"])               # unit 10 has both VAL and EVAL cycles
    with pytest.raises(ValueError):
        cal.ncmapss_records(bad, 0.1)


def test_hash_checks_stop_the_job(tmp_path):
    root = make_root(tmp_path)
    cal.build(root)
    p = root / cal.NC_REPS_DIR / f"{cal.NC_MODEL}.npz"
    with open(p, "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="SHA-256"):
        cal.build(root)
    root2 = make_root(tmp_path / "b")
    q = root2 / isc.OUT_DIR / "F_dev1.npz"
    with open(q, "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="SHA-256"):
        cal.load_ngafid(root2)
    root3 = make_root(tmp_path / "c", with_manifest=False)
    with pytest.raises(FileNotFoundError):
        cal.load_ngafid(root3)


def test_a_p9_file_that_does_not_match_the_p8_file_stops_the_job(tmp_path):
    root = make_root(tmp_path)
    p = root / isc.OUT_DIR / "F_dev3.npz"
    z = dict(np.load(p))
    z["master_index"] = z["master_index"][::-1].copy()
    np.savez(p, **z)
    lines = [f"{isc.sha256_file(root / isc.OUT_DIR / f'F_dev{k}.npz')}  {isc.OUT_DIR}/F_dev{k}.npz" for k in range(4)]
    (root / isc.MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="reproduce"):
        cal.load_ngafid(root)


def test_a_before_flight_with_a_bad_class_stops_the_job(tmp_path):
    root = make_root(tmp_path)
    ng = cal.load_ngafid(root)
    i = np.flatnonzero(ng["y_binary"] == 1)[0]
    ng["y_class"][i] = 0
    with pytest.raises(ValueError):
        cal.issue_arrays(ng)


def test_main_writes_the_two_files_and_is_deterministic(tmp_path, monkeypatch, capsys):
    import sys
    import types

    root = make_root(tmp_path)
    fake = types.ModuleType("utils.runlog")
    fake.REPO_ROOT = root
    monkeypatch.setitem(sys.modules, "utils", types.ModuleType("utils"))
    monkeypatch.setitem(sys.modules, "utils.runlog", fake)
    assert cal.main(["--root", str(root)]) == 0
    a = (root / cal.CAL_PATH).read_bytes()
    b = (root / cal.REC_PATH).read_bytes()
    assert cal.main(["--root", str(root)]) == 0
    assert a == (root / cal.CAL_PATH).read_bytes() and b == (root / cal.REC_PATH).read_bytes()
    out = capsys.readouterr().out
    assert "LAC binary" in out and "APS issue" in out and "RUL" in out
    assert not list((root / "grounding").glob("*.tmp"))
    c = json.loads(a)
    assert "empirical_coverage_dev_leave_one_fold_out" in c["ngafid"] and "HOLDOUT" in c["ngafid"]["empirical_coverage_dev_leave_one_fold_out"]["note"]


def test_the_hash_list_written_by_issue_scores_is_the_one_calibrate_reads(tmp_path):
    """End to end over the file layout: issue_scores.run (resume path, no model call) writes the list; calibrate.build reads it."""
    root = make_root(tmp_path, with_manifest=False)

    def no_model():
        raise AssertionError("the files exist; no forward pass may be made")

    rec = isc.run(isc.FOLDS, root, root / isc.OUT_DIR, root / isc.RECORD, root / isc.MANIFEST, no_model, log=lambda s: None)
    assert rec["ok"]
    c, r = cal.build(root)
    assert c["ngafid"]["lac_binary"]["n_cal"] == 4 * N
