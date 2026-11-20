"""P9.7, P9.8: calibrate the three conformal procedures, write the frozen quantiles and the coverage records. NumPy only (no torch, no GPU).  (DEC-69.)

    python -m grounding.calibrate

Inputs (all read-only):
    runs/P8_oof/F_dev<k>.npz      F* seed 0 out-of-fold: prob (fp32), y_binary, master_index   (P8.1)
    runs/P9_issue/F_dev<k>.npz    the 19 issue logits of the same flights                       (python -m grounding.issue_scores), hashes in docs/results/P9_issue_scores.sha256
    runs/P6_reps/FstarN_ds02_s0.npz  F*-N seed 0: unit, cycle, split, y, rul (fp32); its SHA-256 must equal the line of docs/results/P6_representations.sha256
    configs/plan_constants.yaml   service.CONFORMAL_ALPHA (the PLAN value 0.1; any other value stops the script)
Outputs:
    grounding/calibration.json    the quantiles that the service uses (frozen at lock-P9)
    docs/results/P9_conformal.json   RECORDS: leave-one-fold-out coverage on DEV (NGAFID), N-CMAPSS coverage and mean interval width on the EVAL units (R9.1)

NGAFID calibration pools the four DEV folds (the four F* fold models; 9,156 flights for the binary flag, the before-flights for the issue class).
N-CMAPSS calibration uses the VAL cycles (split code 1); the EVAL cycles (split code 2) only measure coverage (R15). The HOLDOUT is not read (R14).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from grounding import conformal as cf
from grounding import issue_scores as isc

SCHEMA_CAL = "p9_calibration/1"
SCHEMA_REC = "p9_conformal/1"
PLAN_ALPHA = 0.1
SEED = 0
FOLDS = (0, 1, 2, 3)
N_CLASSES = 19
CAL_PATH = "grounding/calibration.json"
REC_PATH = "docs/results/P9_conformal.json"
NC_MODEL = "FstarN_ds02_s0"
NC_REPS_DIR = "runs/P6_reps"
NC_MANIFEST = "docs/results/P6_representations.sha256"
SPLIT_VAL, SPLIT_EVAL = 1, 2        # data.ncmapss.SPLIT_CODE


def read_alpha(root):
    d = yaml.safe_load(Path(root, "configs", "plan_constants.yaml").read_text(encoding="utf-8"))
    a = float(d["service"]["CONFORMAL_ALPHA"])
    if a != PLAN_ALPHA:
        raise ValueError(f"configs/plan_constants.yaml has CONFORMAL_ALPHA {a}, the PLAN says {PLAN_ALPHA}")
    return a


def sha256_of(path):
    return isc.sha256_file(path)


def read_hash_list(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = h
    return out


# ------------------------------------------------------------------------------------------------------------ NGAFID
def load_ngafid(root):
    """Pooled arrays of the four DEV folds. Checks that the P9 file and the P8 file describe the same flights, and the hashes of the P9 files."""
    root = Path(root)
    man = read_hash_list(root / isc.MANIFEST)
    prob, yb, yc, mi, fold, il = [], [], [], [], [], []
    for k in FOLDS:
        p8 = dict(np.load(root / isc.OOF_DIR / f"F_dev{k}.npz"))
        rel = f"{isc.OUT_DIR}/F_dev{k}.npz"
        if rel not in man:
            raise RuntimeError(f"{isc.MANIFEST} has no line for {rel}. Run python -m grounding.issue_scores for all four folds.")
        if sha256_of(root / rel) != man[rel]:
            raise RuntimeError(f"{rel}: the SHA-256 differs from {isc.MANIFEST}")
        p9 = dict(np.load(root / rel))
        rep = isc.reproduction(p8, p9)
        if not rep["ok"]:
            raise RuntimeError(f"fold {k}: the P9 file does not reproduce the P8 file: {rep}")
        prob.append(np.asarray(p8["prob"], dtype=np.float64))
        yb.append(np.asarray(p8["y_binary"]).astype(int))
        yc.append(np.asarray(p8["y_class"]).astype(int))
        mi.append(np.asarray(p8["master_index"]).astype(np.int64))
        fold.append(np.full(prob[-1].shape, k, dtype=int))
        il.append(np.asarray(p9["issue_logits"], dtype=np.float64))
    return {"prob": np.concatenate(prob), "y_binary": np.concatenate(yb), "y_class": np.concatenate(yc), "master_index": np.concatenate(mi),
            "fold": np.concatenate(fold), "issue_logits": np.concatenate(il)}


def issue_arrays(d):
    """Before-flights only: (probabilities (m, 19), 0-based class, master index, fold)."""
    m = d["y_binary"] == 1
    y = d["y_class"][m] - 1
    if y.size == 0 or y.min() < 0 or y.max() >= N_CLASSES:
        raise ValueError("a before-flight has an issue class outside 1 to 19")
    return cf.softmax(d["issue_logits"][m]), y, d["master_index"][m], d["fold"][m]


def calibrate_ngafid(d, alpha, seed=SEED):
    """The pooled quantiles."""
    q_lac = cf.lac_calibrate_binary(d["prob"], d["y_binary"], alpha)
    p, y, keys, _ = issue_arrays(d)
    q_aps = cf.aps_calibrate(p, y, alpha, keys, seed)
    return {
        "lac_binary": {"qhat": q_lac, "n_cal": int(d["prob"].size), "rank_k": cf.rank_index(int(d["prob"].size), alpha), "class_1_in_set_if_p1_at_least": 1.0 - q_lac, "class_0_in_set_if_p1_at_most": q_lac},
        "aps_issue": {"qhat": q_aps, "n_cal": int(y.size), "rank_k": cf.rank_index(int(y.size), alpha), "randomized": True, "u_seed": seed},
    }


def loo_ngafid(d, alpha, seed=SEED):
    """Leave-one-fold-out coverage on DEV (RECORD): calibrate on three folds, make sets for the fourth. Per fold and pooled."""
    p_all, y_all, keys_all, f_all = issue_arrays(d)
    u_all = cf.u_from_keys(keys_all, seed)
    out = {"lac_binary": {"per_fold": [], "pooled": None}, "aps_issue": {"per_fold": [], "pooled": None, "per_class": None}}
    cov_l, set_l, y_l = [], [], []
    cov_a, set_a, y_a = [], [], []
    for j in FOLDS:
        tr, te = d["fold"] != j, d["fold"] == j
        q = cf.lac_calibrate_binary(d["prob"][tr], d["y_binary"][tr], alpha)
        s = cf.lac_sets(cf.binary_probs(d["prob"][te]), q)
        r = cf.set_summary(s, d["y_binary"][te])
        r.update({"fold": j, "qhat": q, "both_rate": float((s.sum(axis=1) == 2).mean())})
        out["lac_binary"]["per_fold"].append(r)
        set_l.append(s)
        y_l.append(d["y_binary"][te])
        tr2, te2 = f_all != j, f_all == j
        p_tr = (p_all[tr2], y_all[tr2], u_all[tr2])
        q2 = cf.qhat(cf.aps_scores(*p_tr), alpha)
        s2 = cf.aps_sets(p_all[te2], q2, u_all[te2])
        r2 = cf.set_summary(s2, y_all[te2])
        r2.update({"fold": j, "qhat": q2})
        out["aps_issue"]["per_fold"].append(r2)
        set_a.append(s2)
        y_a.append(y_all[te2])
    sl, yl = np.concatenate(set_l), np.concatenate(y_l)
    out["lac_binary"]["pooled"] = cf.set_summary(sl, yl)
    out["lac_binary"]["pooled"]["both_rate"] = float((sl.sum(axis=1) == 2).mean())
    sa, ya = np.concatenate(set_a), np.concatenate(y_a)
    out["aps_issue"]["pooled"] = cf.set_summary(sa, ya)
    cov = cf.set_covered(sa, ya)
    out["aps_issue"]["per_class"] = [{"class": c + 1, "n": int((ya == c).sum()), "coverage": (float(cov[ya == c].mean()) if (ya == c).any() else None)} for c in range(N_CLASSES)]
    return out


# ------------------------------------------------------------------------------------------------------------ N-CMAPSS
def load_ncmapss(root):
    root = Path(root)
    path = root / NC_REPS_DIR / f"{NC_MODEL}.npz"
    man = read_hash_list(root / NC_MANIFEST)
    rel = f"{NC_REPS_DIR}/{NC_MODEL}.npz"
    want = man.get(rel) or man.get(path.name)
    if want is None:
        raise RuntimeError(f"{NC_MANIFEST} has no line for {path.name}")
    got = sha256_of(path)
    if got != want:
        raise RuntimeError(f"{path}: SHA-256 {got} differs from {NC_MANIFEST}")
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in ("unit", "cycle", "split", "y", "rul")}
    d["sha256"] = got
    return d


def ncmapss_records(d, alpha):
    """Calibrate on the VAL cycles, measure on the EVAL cycles. Returns (calibration part, record part)."""
    val, ev = d["split"] == SPLIT_VAL, d["split"] == SPLIT_EVAL
    if not val.any() or not ev.any():
        raise ValueError("the N-CMAPSS file has no VAL or no EVAL cycles")
    pred = np.asarray(d["rul"], dtype=np.float64)
    y = np.asarray(d["y"], dtype=np.float64)
    if not (np.isfinite(pred[val | ev]).all() and np.isfinite(y[val | ev]).all()):
        raise ValueError("the N-CMAPSS file has a non-finite prediction or target on VAL or EVAL cycles")
    if set(np.unique(d["unit"][val])) & set(np.unique(d["unit"][ev])):
        raise ValueError("a unit has cycles in both VAL and EVAL")
    q = cf.rul_calibrate(pred[val], y[val], alpha)
    cal = {"qhat": q, "n_cal": int(val.sum()), "rank_k": cf.rank_index(int(val.sum()), alpha), "val_units": sorted(int(u) for u in np.unique(d["unit"][val]))}
    inside = np.abs(y[ev] - pred[ev]) <= q
    per_unit = [{"unit": int(u), "n": int((d["unit"][ev] == u).sum()), "coverage": float(inside[d["unit"][ev] == u].mean()), "mean_width": 2.0 * q} for u in sorted(np.unique(d["unit"][ev]))]
    rec = {
        "n_eval": int(ev.sum()), "eval_units": [r["unit"] for r in per_unit], "coverage_eval": float(inside.mean()), "mean_interval_width": 2.0 * q, "per_unit": per_unit,
        "rmse_val": float(np.sqrt(np.mean((y[val] - pred[val]) ** 2))), "rmse_eval": float(np.sqrt(np.mean((y[ev] - pred[ev]) ** 2))),
        "target_coverage": 1.0 - alpha, "note": "exchangeability across the cycles of a unit does not hold; the VAL part has few units; the per-unit coverage is the honest number",
    }
    return cal, rec


# ------------------------------------------------------------------------------------------------------------ driver
def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build(root, seed=SEED):
    root = Path(root)
    alpha = read_alpha(root)
    ng = load_ngafid(root)
    nc = load_ncmapss(root)
    cal_ng = calibrate_ngafid(ng, alpha, seed)
    loo = loo_ngafid(ng, alpha, seed)
    cal_nc, rec_nc = ncmapss_records(nc, alpha)
    inputs = {f"{isc.OUT_DIR}/F_dev{k}.npz": sha256_of(root / isc.OUT_DIR / f"F_dev{k}.npz") for k in FOLDS}
    inputs.update({f"{isc.OOF_DIR}/F_dev{k}.npz": sha256_of(root / isc.OOF_DIR / f"F_dev{k}.npz") for k in FOLDS})
    inputs[f"{NC_REPS_DIR}/{NC_MODEL}.npz"] = nc["sha256"]
    calibration = {
        "schema": SCHEMA_CAL, "alpha": alpha, "target_coverage": 1.0 - alpha, "u_seed": seed, "u_rule": "u = first 53 bits of sha256('<seed>:<key>') / 2**53, key = master index",
        "ngafid": {**cal_ng, "calibration_data": "F* seed 0 out-of-fold, fp32, the four DEV folds pooled; issue class: before-flights only",
                   "empirical_coverage_dev_leave_one_fold_out": {"lac_binary": loo["lac_binary"]["pooled"]["coverage"], "aps_issue": loo["aps_issue"]["pooled"]["coverage"],
                                                                 "note": "DEV, not HOLDOUT. HOLDOUT coverage is measured in P11.1."}},
        "ncmapss_rul": {**cal_nc, "calibration_data": "F*-N seed 0, fp32, VAL cycles; absolute residual; interval = prediction +- qhat"},
        "inputs_sha256": inputs,
    }
    record = {
        "schema": SCHEMA_REC, "tasks": ["P9.7", "P9.8"], "records": ["R9.1"], "alpha": alpha, "u_seed": seed,
        "ngafid_leave_one_fold_out_dev": loo, "ncmapss_eval_R9_1": rec_nc,
        "reading": "RECORD values, not gates. NGAFID coverage on HOLDOUT is measured in P11.1. The OOF scores come from models whose best epoch was chosen on the same VAL part (P3 caveat), so they are slightly optimistic.",
    }
    return calibration, record


def main(argv=None):
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(REPO_ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    cal, rec = build(root)
    write_json_atomic(root / CAL_PATH, cal)
    write_json_atomic(root / REC_PATH, rec)
    ng, nc = cal["ngafid"], cal["ncmapss_rul"]
    print(f"alpha {cal['alpha']}")
    print(f"LAC binary: qhat {ng['lac_binary']['qhat']:.6f} (n {ng['lac_binary']['n_cal']}); leave-one-fold-out coverage {rec['ngafid_leave_one_fold_out_dev']['lac_binary']['pooled']['coverage']:.4f}")
    print(f"APS issue : qhat {ng['aps_issue']['qhat']:.6f} (n {ng['aps_issue']['n_cal']}); leave-one-fold-out coverage {rec['ngafid_leave_one_fold_out_dev']['aps_issue']['pooled']['coverage']:.4f}, mean set size {rec['ngafid_leave_one_fold_out_dev']['aps_issue']['pooled']['mean_size']:.2f}")
    r = rec["ncmapss_eval_R9_1"]
    print(f"RUL       : qhat {nc['qhat']:.3f} (n {nc['n_cal']}); EVAL coverage {r['coverage_eval']:.4f}, mean interval width {r['mean_interval_width']:.2f}; per unit " + ", ".join(f"{u['unit']}: {u['coverage']:.3f}" for u in r["per_unit"]))
    print(f"written: {root / CAL_PATH}, {root / REC_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
