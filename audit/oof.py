"""P8.1. Out-of-fold R and predictions of F* (seed 0).

    python -m audit.oof                 # DEV folds 0 to 3
    python -m audit.oof --folds 0       # one fold

For every DEV flight: R (the pooled state, 64 numbers), the binary logit and the probability from the F* model of the fold in which the
flight is in the VAL part. DEV fold k is predefined fold k+1; its VAL part has 2289 flights that the model of that fold never trained on
(data.datasets.fold_datasets). The model is configs/model_fstar.yaml (A1x_d64_m1) with the weights runs/<model>_lr1e-3_dev<k>_s0/best.pt.

Two forward passes per fold, in eval mode:
    bf16   autocast bfloat16, the call that train_ngafid.evaluate makes. It must reproduce what the run recorded: the VAL AUROC and the
           balanced accuracy of metrics.json, and (reported, not gated) val_predictions.npz. This is the check that the right weights,
           the right flights and the right input path are in use. Gate (pre-registered in DEC-59 (j)): |AUROC - recorded| <= 0.002,
           |BA - recorded| <= 0.005, mean |prob - recorded prob| <= 0.002. A failure stops the script with exit code 1.
    fp32   no autocast. R and the probability that the audit uses. Reported against the recording; not gated.

Output  runs/P8_oof/F_dev<k>.npz   R float32 (n, 64), logit, prob (fp32), logit_bf16, prob_bf16, y_binary, y_class, master_index, fold
        docs/results/P8_oof.json   the record (schema p8_oof/1): per fold the numbers above and the hashes
The HOLDOUT is sealed: fold_datasets cannot return it and assert_no_holdout runs on every id list. Resumable: a fold whose file exists is
not computed again (the record is rebuilt from the files).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from audit import p8_metrics as pm

SCHEMA = "p8_oof/1"
REPRO_AUROC_TOL = 0.002
REPRO_BA_TOL = 0.005
REPRO_MEAN_DPROB_TOL = 0.002
FOLDS = (0, 1, 2, 3)


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def reproduction_check(y, prob_bf16, saved, recorded):
    """The P8.1 check, in NumPy. y, prob_bf16: the recomputed values. saved: dict with prob, master_index (val_predictions.npz).
    recorded: the `val` block of metrics.json (auroc, balanced_accuracy). Returns a dict with the differences and ok."""
    y = np.asarray(y).astype(int)
    p = np.asarray(prob_bf16, dtype=np.float64)
    sp = np.asarray(saved["prob"], dtype=np.float64)
    if p.shape != sp.shape:
        raise ValueError(f"{p.shape} flights recomputed, {sp.shape} recorded")
    auroc, ba = pm.auroc(y, p), pm.balanced_accuracy(y, p)
    d = np.abs(p - sp)
    out = {
        "auroc": auroc, "auroc_recorded": float(recorded["auroc"]), "auroc_diff": abs(auroc - float(recorded["auroc"])),
        "ba": ba, "ba_recorded": float(recorded["balanced_accuracy"]), "ba_diff": abs(ba - float(recorded["balanced_accuracy"])),
        "mean_abs_dprob": float(d.mean()), "max_abs_dprob": float(d.max()),
        "n_flips_at_0_5": int(((p >= 0.5) != (sp >= 0.5)).sum()),
    }
    out["ok"] = bool(
        out["auroc_diff"] <= REPRO_AUROC_TOL and out["ba_diff"] <= REPRO_BA_TOL and out["mean_abs_dprob"] <= REPRO_MEAN_DPROB_TOL
        and np.isfinite(auroc) and np.isfinite(ba)
    )
    return out


def fold_record(k, f, run_dir, saved, recorded, ids_expected):
    """The record of one fold from the arrays of its file `f` (dict-like), the recorded run files and the expected id list."""
    mi = np.asarray(f["master_index"]).astype(np.int64)
    ids_ok = mi.tolist() == [int(i) for i in ids_expected] and np.array_equal(mi, np.asarray(saved["master_index"]).astype(np.int64))
    y = np.asarray(f["y_binary"]).astype(int)
    rep = reproduction_check(y, f["prob_bf16"], saved, recorded)
    p32 = np.asarray(f["prob"], dtype=np.float64)
    return {
        "fold": int(k), "run": Path(run_dir).name, "n": int(y.size), "n_positive": int(y.sum()), "ids_equal_val_part_and_saved": bool(ids_ok),
        "reproduction_bf16": rep,
        "fp32": {
            "auroc": pm.auroc(y, p32), "ba": pm.balanced_accuracy(y, p32),
            "auroc_minus_recorded": pm.auroc(y, p32) - float(recorded["auroc"]),
            "mean_abs_dprob_vs_bf16": float(np.abs(p32 - np.asarray(f["prob_bf16"], dtype=np.float64)).mean()),
            "n_flips_vs_bf16_at_0_5": int(((p32 >= 0.5) != (np.asarray(f["prob_bf16"]) >= 0.5)).sum()),
        },
        "R_shape": list(np.asarray(f["R"]).shape), "R_all_finite": bool(np.isfinite(f["R"]).all()), "sha256_R": sha256_array(f["R"]),
        "ok": bool(ids_ok and rep["ok"] and np.isfinite(f["R"]).all()),
    }


def build_record(fold_records, spec):
    return {
        "schema": SCHEMA, "task": "P8.1", "model": spec["model"], "seed": 0, "folds": [r["fold"] for r in fold_records],
        "tolerances": {"auroc": REPRO_AUROC_TOL, "ba": REPRO_BA_TOL, "mean_abs_dprob": REPRO_MEAN_DPROB_TOL},
        "per_fold": fold_records, "ok": all(r["ok"] for r in fold_records),
        "n_flights": int(sum(r["n"] for r in fold_records)),
    }


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def compute_fold(k, root, store, groups, device, spec, batch_size, num_workers, out_dir, log=print):
    """Run both passes for DEV fold k and write the file. Returns the path."""
    import torch  # noqa: F401

    from audit import p8_model as m
    from data.datasets import fold_datasets
    from train.checks import assert_no_holdout, check_fold

    check_fold(store, "dev", k)
    _, va = fold_datasets(store, "dev", k)
    assert_no_holdout(va.ids, store)
    run_dir = m.check_run_dir(m.run_dir_of(root, spec, k))
    model, _ = m.load_model(run_dir, device)
    t0 = time.time()
    last = [0]

    def prog(d, n):
        if d - last[0] >= 640 or d == n:
            last[0] = d
            log(f"  fold {k}: {d}/{n}")

    r16 = m.forward_all(model, va, groups, device, batch_size, "bf16", num_workers, prog)
    r32 = m.forward_all(model, va, groups, device, batch_size, "fp32", num_workers, prog)
    out = Path(out_dir) / f"F_dev{k}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(
        tmp, R=r32["R"], logit=r32["logit"], prob=r32["prob"], logit_bf16=r16["logit"], prob_bf16=r16["prob"],
        y_binary=r32["y_binary"], y_class=r32["y_class"], master_index=r32["master_index"], fold=np.int64(k),
    )
    os.replace(tmp, out)
    log(f"fold {k}: written {out} ({time.time() - t0:.0f} s)")
    return out


def main(argv=None):
    import torch

    from audit import p8_model as m
    from data import ngafid as ng
    from data.datasets import channel_groups
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, nargs="*", default=list(FOLDS))
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--out", default="runs/P8_oof")
    ap.add_argument("--record", default="docs/results/P8_oof.json")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    root = Path(args.root)
    spec = m.fstar_spec(root)
    bs = args.batch_size or int(spec["batch_size"])
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    out_dir = root / args.out
    store = ng.NgafidStore()
    groups = channel_groups(store)
    log = lambda s: print(s, flush=True)  # noqa: E731
    recs = []
    for k in sorted(set(args.folds)):
        f_path = out_dir / f"F_dev{k}.npz"
        if f_path.is_file():
            log(f"fold {k}: {f_path} exists. Not computed again.")
        else:
            compute_fold(k, root, store, groups, device, spec, bs, args.num_workers, out_dir, log)
        run_dir = m.run_dir_of(root, spec, k)
        f = dict(np.load(f_path))
        saved = dict(np.load(run_dir / "val_predictions.npz"))
        recorded = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["val"]
        ids = ng.fold_split(store.splits, "dev", k)[1]
        rec = fold_record(k, f, run_dir, saved, recorded, ids)
        rec["best_pt_sha256"] = m.sha256_file(run_dir / "best.pt")
        recs.append(rec)
        r = rec["reproduction_bf16"]
        log(
            f"fold {k}: bf16 AUROC {r['auroc']:.4f} (recorded {r['auroc_recorded']:.4f}), BA {r['ba']:.4f} (recorded {r['ba_recorded']:.4f}), "
            f"mean |dprob| {r['mean_abs_dprob']:.2e}, max {r['max_abs_dprob']:.2e}, flips {r['n_flips_at_0_5']}; fp32 AUROC {rec['fp32']['auroc']:.4f}; "
            f"{'OK' if rec['ok'] else 'FAILED'}"
        )
    record = build_record(recs, spec)
    write_json_atomic(root / args.record, record)
    log(f"record: {root / args.record}  ok={record['ok']}")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
