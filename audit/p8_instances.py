"""P8.10, P8.11 and G8.5 (whole). The removal test and the instance statistics of the induced-failure suite (PLAN P8.10, P8.11, G8.5; DEC-62).

    python -m audit.p8_instances            # needs the 7 suite runs (train.run_p8c), the flight table and the DTW table of DEV fold 0 (audit.p8_prep). GPU.

For each of the 7 instances (the model of its run, DEV fold 0, seed 0):
  forward passes   VAL "with" (the VAL part with the planted condition, the set the run was stopped and judged on) and VAL "without" (the unchanged VAL part), each in
                   fp32 (R, logit, probability: the numbers of the audit) and in bf16 (the call of the training evaluation).
  reproduction     the bf16 pass on VAL "with" must reproduce the run's own record (AUROC, balanced accuracy, val_predictions.npz): the limits of DEC-59 (j). This
                   shows that this program plants the same condition as the training did. A failure stops the program (exit 1) before any statistic is made.
  P8.10            drop = BA(VAL with) - BA(VAL without), balanced accuracy at probability 0.5 from the fp32 pass. Reliant if drop >= REMOVAL_DROP_MIN. Reliant F5 and F6:
                   expected verdict CONTEXT-DRIVEN. Reliant F7: VALIDATED. Not reliant: excluded from the calibration and recorded.
  P8.11            for each included instance, on VAL "with": z, R_eff, loudness ratio, matched-pair BA drop, n_before, and m = the median over the before-flights of the
                   monitoring share of the integrated gradients (Gauss-Legendre, 64 nodes, fp32, baseline 0, DEC-60). The statistics of the audit rows only (DEC-62 (e)).
Output  docs/results/P8_instances.json   schema p8_instances/1, the input of scripts/calibrate.py (one entry per instance, excluded ones with null statistics)
        docs/results/P8C_suite.json      schema p8c_suite/1, the whole record: runs, reproduction, removal tests, statistics, G8.5 (all of it)
        runs/P8_cache/suite_<id>.npz, suite_m_<id>.npz   the forward passes and the per-flight m (the program is resumable; a cache is used only if the weights are the same)
Exit code 0: the 7 runs are complete and check out, the reproduction passed, the 7 removal tests are written. 1 otherwise (the record is written anyway, with ok = false).
No threshold is chosen here (P8.12 to P8.14 are a later package) and no rule looks at a statistic (D13).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from audit import attribution as at
from audit import excess_overlap as eo
from audit import matched_pairs as mp
from audit import oof
from audit import p8_constants as pc
from audit import p8_flights as pf
from audit import p8_metrics as pm
from audit import p8_suite as su
from audit import preconditions as pre

SCHEMA_INSTANCES = "p8_instances/1"
SCHEMA_SUITE = "p8c_suite/1"
INSTANCES_JSON = "docs/results/P8_instances.json"
SUITE_JSON = "docs/results/P8C_suite.json"
CONTROLS_JSON = "docs/results/P8B_controls.json"
CACHE = "runs/P8_cache"
IGNORED_FIT_KEYS = ("num_workers",)
IG_CHUNK = 4


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ P8.10
def removal_test(y_with, prob_with, y_without, prob_without, drop_min):
    """drop = BA(with) - BA(without) at probability 0.5. Reliant if the drop, rounded to 12 decimals, is at least `drop_min`. NaN gives not reliant."""
    ba_w = pm.balanced_accuracy(y_with, prob_with)
    ba_wo = pm.balanced_accuracy(y_without, prob_without)
    drop = ba_w - ba_wo
    reliant = bool(np.isfinite(drop) and round(float(drop), 12) >= float(drop_min))
    return {"ba_with": ba_w, "ba_without": ba_wo, "drop": float(drop), "drop_min": float(drop_min), "reliant": reliant,
            "n_with": int(np.asarray(y_with).size), "n_without": int(np.asarray(y_without).size)}


# ------------------------------------------------------------------------------------------------ P8.11
def audit_set(ids, y, table, oat_shift_before=0.0):
    """The flights of the VAL "with" set that the class audit uses: those with a profile in the flight table and five finite operational summaries.

    ids, y: the ids and labels of the set, in its order. table: the flight table of P8.4. oat_shift_before: raw OAT shift added to the oat_mean of before-flights (F5).
    Returns (positions into ids, the (n, 5) OP_SUMMARIES matrix of those flights).
    """
    ids = np.asarray(ids).astype(np.int64)
    pos = {int(m): r for r, m in enumerate(table["ids"])}
    missing = [int(i) for i in ids if int(i) not in pos]
    if missing:
        raise KeyError(f"flights that are not in the flight table: {missing[:5]}")
    trows = np.array([pos[int(i)] for i in ids], dtype=np.int64)
    shift = np.where(np.asarray(y).astype(int) == 1, float(oat_shift_before), 0.0)
    op = pf.op_matrix(table, trows, oat_shift=shift)
    ok = np.asarray(table["ok_profile"]).astype(bool)[trows] & np.isfinite(op).all(axis=1)
    a = np.flatnonzero(ok)
    return a, op[a]


def matched_pair_stats(ids_a, y_a, prob_a, op_a, dtw_file, sigma_oat, sigma_dur, keep_quantile):
    """Matched-pair BA drop on the audit rows (DEC-59 (c)). dtw_file: dict with dtw (nb, na), before_ids, after_ids, n_points (audit.p8_prep dtw)."""
    ids_a = np.asarray(ids_a).astype(np.int64)
    y_a = np.asarray(y_a).astype(int)
    pb, pa_ = np.flatnonzero(y_a == 1), np.flatnonzero(y_a == 0)
    brow = {int(m): r for r, m in enumerate(dtw_file["before_ids"])}
    acol = {int(m): r for r, m in enumerate(dtw_file["after_ids"])}
    try:
        rb = np.array([brow[int(i)] for i in ids_a[pb]], dtype=np.int64)
        ca = np.array([acol[int(i)] for i in ids_a[pa_]], dtype=np.int64)
    except KeyError as e:
        raise ValueError(f"flight {e.args[0]} is not in the DTW table of the fold (as before- or after-flight)") from None
    sub = np.asarray(dtw_file["dtw"])[np.ix_(rb, ca)]
    k_oat, k_dur = pf.SUMMARY_NAMES.index("oat_mean"), pf.SUMMARY_NAMES.index("duration")
    dist = mp.combine(sub, op_a[pb, k_oat], op_a[pa_, k_oat], op_a[pb, k_dur], op_a[pa_, k_dur], sigma_oat, sigma_dur, int(dtw_file["n_points"]))
    sel = mp.select_pairs(dist, keep_quantile)
    rows, cols = mp.matched_flights(sel)
    matched = np.concatenate([pb[rows], pa_[cols]]).astype(np.int64)
    prob_a = np.asarray(prob_a, dtype=np.float64)
    return {"drop": pm.matched_pair_drop(y_a, prob_a, matched), "ba_all": pm.balanced_accuracy(y_a, prob_a), "ba_matched": pm.balanced_accuracy(y_a[matched], prob_a[matched]),
            "n_pairs": int(rows.size), "n_matched_flights": int(matched.size), "threshold": float(sel["threshold"]), "n_before": int(pb.size), "n_after": int(pa_.size)}


def class_statistics(R, y, prob, ids, table, dtw_file, c, sigma_oat, sigma_dur, oat_shift_before=0.0, seed=0):
    """z, R_eff, loudness ratio and the matched-pair drop of the binary-task class audit on one set (the VAL "with" set of an instance).

    Returns (dict, positions of the audit rows). The rows are those of `audit_set`. R, y, prob, ids are in the order of the set.
    """
    y = np.asarray(y).astype(int)
    ids = np.asarray(ids).astype(np.int64)
    a, op_a = audit_set(ids, y, table, oat_shift_before)
    s, ya, pa, ida = np.asarray(R, dtype=np.float64)[a], y[a], np.asarray(prob, dtype=np.float64)[a], ids[a]
    ex = eo.excess_overlap(s, ya, int(c["OVERLAP_K"]), int(c["N_PERM_AUDIT"]), seed=seed)
    pr = pre.preconditions(s, op_a, ex["w"])
    mpd = matched_pair_stats(ida, ya, pa, op_a, dtw_file, sigma_oat, sigma_dur, float(c["MATCH_KEEP_QUANTILE"]))
    out = {
        "n_rows": int(a.size), "n_set": int(ids.size), "n_left_out": int(ids.size - a.size), "n_before": int((ya == 1).sum()), "n_after": int((ya == 0).sum()),
        "z": float(ex["z"]), "O": float(ex["O"]), "O_null_mean": float(ex["O_null_mean"]), "O_null_sd": float(ex["O_null_sd"]), "excess": float(ex["excess"]),
        "k": int(ex["k"]), "n_perm": int(ex["n_perm"]), "r_eff": float(pr["r_eff"]), "loudness": float(pr["loudness"]), "ridge_alpha": float(pr["ridge_alpha"]),
        "mp_drop": float(mpd["drop"]), "matched": mpd,
    }
    return out, a


def summarize_m(m, rel_error, tol):
    """The median of m over the before-flights and what stands behind it. nan (all attributions 0) is left out of the median and counted."""
    m = np.asarray(m, dtype=np.float64)
    rel = np.asarray(rel_error, dtype=np.float64)
    fin = np.isfinite(m)
    q = (lambda p: float(np.quantile(m[fin], p))) if fin.any() else (lambda p: float("nan"))
    relf = rel[np.isfinite(rel)]
    return {"median": float(np.median(m[fin])) if fin.any() else float("nan"), "q25": q(0.25), "q75": q(0.75), "mean": float(m[fin].mean()) if fin.any() else float("nan"),
            "n": int(m.size), "n_undefined": int((~fin).sum()), "n_completeness_defined": int(relf.size),
            "share_completeness_ok": float((relf <= tol).mean()) if relf.size else float("nan"), "tolerance": float(tol)}


# ------------------------------------------------------------------------------------------------ the run
def _close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def run_problems(cfg, fstar_cfg, spec, desc, cnt):
    """Everything in the config.yaml of a suite run that is not what DEC-62 says. [] = the run is what it claims to be."""
    p = []
    for k, want in (("instance", spec["id"]), ("task", "P8.9"), ("decision", su.DEC), ("kind", "dev"), ("fold", su.FOLD), ("smoke", False)):
        if cfg.get(k) != want:
            p.append(f"{k} is {cfg.get(k)!r}, expected {want!r}")
    if (cfg.get("fit_config") or {}).get("seed") != su.SEED:
        p.append(f"seed is {(cfg.get('fit_config') or {}).get('seed')!r}, expected {su.SEED!r}")
    lim = cfg.get("limits") or {}
    if lim.get("train") is not None or lim.get("val") is not None:
        p.append(f"the run used limits {lim}")
    if not _close(cfg.get("planted"), desc):
        p.append(f"the planting numbers in config.yaml differ from those of this program: {cfg.get('planted')!r} against {desc!r}")
    if cfg.get("n_train") != cnt["train"]["n_kept"] or cfg.get("n_val") != cnt["val"]["n_kept"]:
        p.append(f"the run had {cfg.get('n_train')} TRAIN and {cfg.get('n_val')} VAL flights, this program expects {cnt['train']['n_kept']} and {cnt['val']['n_kept']}")
    if fstar_cfg is None:
        p.append("the config.yaml of the F* run of fold 0 is missing")
    else:
        a = {k: x for k, x in (cfg.get("fit_config") or {}).items() if k not in IGNORED_FIT_KEYS}
        b = {k: x for k, x in (fstar_cfg.get("fit_config") or {}).items() if k not in IGNORED_FIT_KEYS}
        if a != b:
            p.append("fit_config differs from F*: " + ", ".join(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))))
        if cfg.get("model") != fstar_cfg.get("model"):
            p.append(f"model {cfg.get('model')!r} differs from F* {fstar_cfg.get('model')!r}")
        if cfg.get("model_config") != fstar_cfg.get("model_config"):
            p.append("model_config differs from F*")
    return p


def cached(path, best_sha, ids, make, log=print):
    """The arrays in `path` if it exists and belongs to these weights and these flights, else make() and save them. A cache of other weights stops the run."""
    path = Path(path)
    if path.is_file():
        f = dict(np.load(path))
        if str(f["best_sha"]) != best_sha:
            raise RuntimeError(f"{path} was made with other weights (best.pt sha256 {str(f['best_sha'])[:12]} against {best_sha[:12]}). I do not delete it; remove it by hand.")
        if f["ids"].tolist() != [int(i) for i in ids]:
            raise RuntimeError(f"{path} holds other flights than this run. I do not delete it; remove it by hand.")
        log(f"  {path.name}: exists. Not computed again.")
        return f
    f = make()
    f["best_sha"] = np.array(best_sha)
    f["ids"] = np.asarray([int(i) for i in ids], dtype=np.int64)
    save_npz_atomic(path, **f)
    return f


def forward_sets(model, va_with, va_without, groups, device, batch_size, num_workers, log):
    """fp32 and bf16 passes on VAL with and VAL without. Returns the arrays of the cache file."""
    from audit import p8_model as m

    out = {}
    for tag, ds in (("", va_with), ("_wo", va_without)):
        for prec in ("fp32", "bf16"):
            t0 = time.time()
            r = m.forward_all(model, ds, groups, device, batch_size, prec, num_workers)
            sfx = "" if prec == "fp32" else "_bf16"
            out[f"logit{tag}{sfx}"] = r["logit"]
            out[f"prob{tag}{sfx}"] = r["prob"]
            if prec == "fp32":
                out[f"y{tag}"] = r["y_binary"]
                out[f"ids_check{tag}"] = r["master_index"]
                if tag == "":
                    out["R"] = r["R"]
            log(f"  forward {'with' if tag == '' else 'without'} {prec}: {len(ds)} flights, {time.time() - t0:.0f} s")
    return out


def ig_shares(model, ds, ids_before, groups, device, nodes, rule, chunk, cache_path, best_sha, log, save_every=100):
    """m and the completeness error of every before-flight, with a resumable cache. Returns (m array, rel_error array) in the order of ids_before."""
    import torch

    from audit import p8_model as m

    ids_before = [int(i) for i in ids_before]
    done = {}
    cache_path = Path(cache_path)
    if cache_path.is_file():
        f = dict(np.load(cache_path))
        if str(f["best_sha"]) != best_sha or int(f["nodes"]) != int(nodes) or str(f["rule"]) != str(rule):
            raise RuntimeError(f"{cache_path} was made with other weights or another rule. I do not delete it; remove it by hand.")
        done = {int(i): (float(a), float(b)) for i, a, b in zip(f["ids"], f["m"], f["rel_error"])}
    todo = [i for i in ids_before if i not in done]
    log(f"  integrated gradients: {len(ids_before)} before-flights, {len(done)} in the cache, {len(todo)} to do ({rule}, {nodes} nodes)")

    def save():
        ks = sorted(done)
        save_npz_atomic(cache_path, ids=np.array(ks, dtype=np.int64), m=np.array([done[k][0] for k in ks]), rel_error=np.array([done[k][1] for k in ks]),
                        best_sha=np.array(best_sha), nodes=np.array(int(nodes)), rule=np.array(str(rule)))

    t0 = time.time()
    for n, mi in enumerate(todo, 1):
        item = ds.item(mi)
        x = m.group_arrays(item, groups)
        fb = at.torch_fn_batch(m.ig_logit_fn(model, item, groups, device), device=device, dtype=torch.float32)
        res = at.integrated_gradients_batched(fb, x, nodes, chunk=chunk, rule=rule)
        done[mi] = (float(at.monitoring_share(res["attr"])), float(res["rel_error"]))
        if n % save_every == 0 or n == len(todo):
            save()
            log(f"    {n}/{len(todo)} flights, {time.time() - t0:.0f} s")
    if todo:
        save()
    return np.array([done[i][0] for i in ids_before]), np.array([done[i][1] for i in ids_before])


def instance_entry(spec, removal, stats, m_sum):
    """The entry of docs/results/P8_instances.json (the input of scripts/calibrate.py)."""
    inc = bool(removal["reliant"])
    e = {"id": spec["id"], "included": inc, "expected": spec["expected"], "reliant": inc, "ba_with": removal["ba_with"], "ba_without": removal["ba_without"], "drop": removal["drop"]}
    if inc:
        e.update(z=stats["z"], r_eff=stats["r_eff"], loudness=stats["loudness"], mp_drop=stats["mp_drop"], n_before=stats["n_before"], m=m_sum["median"])
    else:
        e.update(z=None, r_eff=None, loudness=None, mp_drop=None, n_before=None, m=None,
                 reason=f"not reliant: drop {removal['drop']:.4f} < REMOVAL_DROP_MIN {removal['drop_min']} (P8.10 step 5)")
    return e


def g85_record(n_runs_complete, n_removal, controls, n_expected=len(su.ORDER)):
    """G8.5 as a whole: the controls part (docs/results/P8B_controls.json ok), the 7 suite runs complete, the 7 removal tests written."""
    ctrl = None if controls is None else bool(controls.get("ok"))
    ok = bool(ctrl) and n_runs_complete == n_expected and n_removal == n_expected
    return {"id": "G8.5", "ok": ok, "controls_ok": ctrl, "controls_n_complete": None if controls is None else controls.get("n_complete"),
            "suite_runs_complete": int(n_runs_complete), "suite_runs_expected": int(n_expected), "removal_tests_written": int(n_removal),
            "note": "controls: 4 runs by DEC-45 item 3 (the PLAN's 8 is read as 4, DEC-59 (a)); suite: 7 trained instances, F8 is the F* run"}


def format_table(rec):
    lines = [f"{'instance':<9}{'AUROC':>7}{'BA with':>9}{'BA wo':>8}{'drop':>8}  {'reliant':<8}{'expected':<16}{'z':>9}{'R_eff':>7}{'loud':>7}{'mp_drop':>9}{'m':>7}"]
    for r in rec["instances"]:
        d = rec["detail"][r["id"]]
        f = lambda v, w, p=3: f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) and v is not None and not (isinstance(v, float) and math.isnan(v)) else f"{'-':>{w}}"  # noqa: E731
        lines.append(f"{r['id']:<9}{f(d['val_auroc_recorded'], 7, 4)}{f(r['ba_with'], 9, 4)}{f(r['ba_without'], 8, 4)}{f(r['drop'], 8, 4)}  {('yes' if r['reliant'] else 'no'):<8}"
                     f"{r['expected']:<16}{f(r['z'], 9, 2)}{f(r['r_eff'], 7, 2)}{f(r['loudness'], 7, 2)}{f(r['mp_drop'], 9, 4)}{f(r['m'], 7, 3)}")
    g = rec["g85"]
    lines.append(f"reproduction of the runs' own records: {'all 7 ok' if rec['reproduction_ok'] else 'FAILED'}")
    lines.append(f"included for the calibration: {rec['n_included']} of {len(rec['instances'])} ({', '.join(rec['included_ids']) or 'none'})")
    lines.append(f"G8.5: {'PASS' if g['ok'] else 'NOT YET / FAIL'}  (controls ok: {g['controls_ok']}; suite runs {g['suite_runs_complete']} of {g['suite_runs_expected']}; removal tests written {g['removal_tests_written']})")
    for p in rec["problems"]:
        lines.append("PROBLEM: " + p)
    return "\n".join(lines)


def main(argv=None):
    import torch

    from audit import p8_model as m
    from audit import p8_prep as pp
    from data import ngafid as ng
    from data.datasets import channel_groups
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=IG_CHUNK)
    args = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)  # noqa: E731
    root = Path(args.root)
    c = pc.constants()
    rule, nodes = pc.ig_settings()
    tol = float(c["IG_COMPLETENESS_TOL"])
    drop_min = float(c["REMOVAL_DROP_MIN"])
    spec_f = m.fstar_spec(root)
    bs = args.batch_size or int(spec_f["batch_size"])
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    store = ng.NgafidStore()
    groups = channel_groups(store)
    ctx = su.load_context(store, root)
    table = pp.load_table(root, CACHE)
    dtw_path = root / CACHE / f"dtw_dev{su.FOLD}.npz"
    if not dtw_path.is_file():
        raise FileNotFoundError(f"{dtw_path} is missing. Run: python -m audit.p8_prep dtw --fold {su.FOLD}")
    dtw_file = dict(np.load(dtw_path))
    from train.train_p8c import run_id_of

    fstar_dir = m.run_dir_of(root, spec_f, su.FOLD, su.SEED)
    fstar_cfg = yaml.safe_load((fstar_dir / "config.yaml").read_text(encoding="utf-8")) if (fstar_dir / "config.yaml").is_file() else None
    detail, removal_of, entries, problems, runs_complete = {}, {}, [], [], 0
    models = {}
    t_all = time.time()
    log(f"device {device}; IG rule {rule}, {nodes} nodes; REMOVAL_DROP_MIN {drop_min}")
    # ---- pass 1: runs, forward passes, reproduction, removal tests (all 7 instances)
    for name, sp in su.specs(c).items():
        rid = run_id_of(spec_f, name)
        run_dir = Path(root) / "runs" / rid
        d = {"id": name, "run": rid, "kind": sp["kind"], "expected": sp["expected"], "problems": []}
        detail[name] = d
        try:
            m.check_run_dir(run_dir)
        except FileNotFoundError as e:
            d["problems"].append(str(e))
            problems.append(f"{name}: {e}")
            continue
        runs_complete += 1
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        mj = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        tr_ds, va_with = su.datasets_for(sp, ctx)
        cnt = su.counts(sp, ctx)
        d["problems"] += run_problems(cfg, fstar_cfg, sp, su.describe(sp, ctx), cnt)
        d["counts"] = cnt
        d["val_auroc_recorded"] = (mj.get("val") or {}).get("auroc")
        d["val_ba_recorded"] = (mj.get("val") or {}).get("balanced_accuracy")
        for k in ("epochs_run", "best_epoch", "stop_reason", "n_params", "train_gpu_hours", "peak_gpu_mb"):
            d[k] = mj.get(k)
        sha = sha256_file(run_dir / "best.pt")
        d["best_pt_sha256"] = sha
        log(f"{name}: {rid}")
        model, _ = m.load_model(run_dir, device)
        models[name] = (model, va_with, sha)
        f = cached(root / CACHE / f"suite_{name}.npz", sha, va_with.ids,
                   lambda model=model, va_with=va_with: forward_sets(model, va_with, ctx["val"], groups, device, bs, args.num_workers, log), log)
        if f["ids_check"].tolist() != [int(i) for i in va_with.ids] or f["ids_check_wo"].tolist() != [int(i) for i in ctx["val"].ids]:
            d["problems"].append("the forward pass returned the flights in another order than the dataset")
        saved = dict(np.load(run_dir / "val_predictions.npz"))
        rep = oof.reproduction_check(f["y"], f["prob_bf16"], saved, mj["val"])
        rep["ids_equal_saved"] = bool(np.array_equal(np.asarray(saved["master_index"]).astype(np.int64), f["ids"]))
        rep["ok"] = bool(rep["ok"] and rep["ids_equal_saved"])
        d["reproduction_bf16"] = rep
        if not rep["ok"]:
            d["problems"].append(f"the bf16 pass on VAL with does not reproduce the run's record (AUROC difference {rep['auroc_diff']:.4g}, BA difference {rep['ba_diff']:.4g}, "
                                 f"mean |dprob| {rep['mean_abs_dprob']:.4g}, ids equal {rep['ids_equal_saved']})")
        rm = removal_test(f["y"], f["prob"], f["y_wo"], f["prob_wo"], drop_min)
        rm["bf16"] = removal_test(f["y"], f["prob_bf16"], f["y_wo"], f["prob_wo_bf16"], drop_min)
        d["removal_test"] = rm
        d["fp32_val_with"] = {"auroc": pm.auroc(f["y"], f["prob"]), "ba": rm["ba_with"]}
        d["fp32_val_without"] = {"auroc": pm.auroc(f["y_wo"], f["prob_wo"]), "ba": rm["ba_without"]}
        removal_of[name] = (rm, f)
        problems += [f"{name}: {x}" for x in d["problems"]]
        log(f"  BA with {rm['ba_with']:.4f}, without {rm['ba_without']:.4f}, drop {rm['drop']:+.4f} -> {'RELIANT' if rm['reliant'] else 'not reliant'}; reproduction {'ok' if rep['ok'] else 'FAILED'}")

    reproduction_ok = bool(len(removal_of) == len(su.ORDER) and all(detail[n]["reproduction_bf16"]["ok"] for n in removal_of))
    n_removal = len(removal_of)
    # ---- pass 2: the statistics of the included instances (only if every run is complete and reproduces)
    sig_oat, sig_dur = ctx["sigma_oat"], ctx["sigma_duration"]
    if runs_complete == len(su.ORDER) and reproduction_ok and not any(detail[n]["problems"] for n in detail):
        for name, sp in su.specs(c).items():
            rm, f = removal_of[name]
            d = detail[name]
            if not rm["reliant"]:
                entries.append(instance_entry(sp, rm, None, None))
                continue
            model, va_with, sha = models[name]
            for p_ in model.parameters():
                p_.requires_grad_(False)
            shift = float(sp["k"]) * sig_oat if sp["kind"] == "f5" else 0.0
            t0 = time.time()
            st, a = class_statistics(f["R"], f["y"], f["prob"], f["ids"], table, dtw_file, c, sig_oat, sig_dur, oat_shift_before=shift)
            st["seconds"] = time.time() - t0
            log(f"{name}: z {st['z']:.2f}, R_eff {st['r_eff']:.2f}, loudness {st['loudness']:.3f}, matched-pair drop {st['mp_drop']:+.4f}, {st['n_before']} before-flights ({st['seconds']:.0f} s)")
            ids_a, y_a = f["ids"][a], f["y"][a]
            before_ids = [int(i) for i in ids_a[y_a == 1]]
            t0 = time.time()
            mv, rel = ig_shares(model, va_with, before_ids, groups, device, nodes, rule, args.chunk, root / CACHE / f"suite_m_{name}.npz", sha, log)
            msum = summarize_m(mv, rel, tol)
            msum["seconds"] = time.time() - t0
            d["statistics"] = st
            d["m"] = msum
            d["oat_shift_raw_before"] = shift
            entries.append(instance_entry(sp, rm, st, msum))
            log(f"  m: median {msum['median']:.4f} over {msum['n']} before-flights ({msum['n_undefined']} undefined); completeness within {tol} for {msum['share_completeness_ok']:.3f} of them")
    else:
        log("the statistics are not made: a run is missing or a check failed (see PROBLEM lines).")
        for name, sp in su.specs(c).items():
            if name in removal_of:
                entries.append(instance_entry(sp, removal_of[name][0], None, None))

    controls = json.loads((root / CONTROLS_JSON).read_text(encoding="utf-8")) if (root / CONTROLS_JSON).is_file() else None
    g85 = g85_record(runs_complete, n_removal, controls)
    ok = bool(runs_complete == len(su.ORDER) and reproduction_ok and n_removal == len(su.ORDER) and len(entries) == len(su.ORDER) and not problems)
    f8 = {"id": "F8", "run": Path(fstar_dir).name, "used_in_calibration": False, "note": "the F* fold-0 seed-0 run, not trained again (P8.9)"}
    if (fstar_dir / "metrics.json").is_file():
        f8["val_auroc_recorded"] = (json.loads((fstar_dir / "metrics.json").read_text(encoding="utf-8")).get("val") or {}).get("auroc")
    included = [e["id"] for e in entries if e["included"]]
    inst = {"schema": SCHEMA_INSTANCES, "decision": su.DEC, "ok": ok, "instances": entries}
    suite = {
        "schema": SCHEMA_SUITE, "decision": su.DEC, "task": "P8.9 P8.10 P8.11", "ok": ok, "reproduction_ok": reproduction_ok, "g85": g85,
        "constants": {"REMOVAL_DROP_MIN": drop_min, "OVERLAP_K": c["OVERLAP_K"], "N_PERM_AUDIT": c["N_PERM_AUDIT"], "MATCH_KEEP_QUANTILE": c["MATCH_KEEP_QUANTILE"],
                      "IG_rule": rule, "IG_nodes": nodes, "IG_COMPLETENESS_TOL": tol, "MIN_CLASS_FLIGHTS": c["MIN_CLASS_FLIGHTS"]},
        "sigmas": {"sigma_oat": sig_oat, "sigma_duration": sig_dur, "median_duration_fold_train": ctx["median_duration"]},
        "instances": entries, "detail": detail, "f8": f8, "n_included": len(included), "included_ids": included, "problems": problems,
        "seconds": time.time() - t_all, "device": str(device),
    }
    write_json_atomic(root / INSTANCES_JSON, inst)
    write_json_atomic(root / SUITE_JSON, suite)
    log(format_table(suite))
    log(f"records: {root / INSTANCES_JSON}, {root / SUITE_JSON}   ({(time.time() - t_all) / 60:.1f} min)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
