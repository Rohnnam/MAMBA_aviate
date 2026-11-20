"""P9.7 input for the issue-class sets: the 19 issue logits of the F* fold models on their own VAL flights. Forward passes only; nothing is trained.  (DEC-69 (d).)

    python -m grounding.issue_scores                 # DEV folds 0 to 3; one fp32 forward pass per fold (audit.oof made two per fold: bf16 and fp32)
    python -m grounding.issue_scores --folds 0

audit/oof.py wrote R, the binary logit and the probability of F* (seed 0) for every DEV flight, but not the issue logits. The model returns them in the same
call (audit.p8_model.forward_all: issue_logits float32 (n, 19)). This script makes that call again for the same model, the same flights and the same precision
(fp32) and writes runs/P9_issue/F_dev<k>.npz: issue_logits, R, logit, y_binary, y_class, master_index, fold. Before it writes a fold it checks that the new pass
is the pass of audit.oof: the same flights in the same order, the same labels, and |logit - logit_oof| and |R - R_oof| at most 1e-3 (fixed here, before any pass).
If one check fails the script stops with exit code 1 and writes nothing for that fold. The HOLDOUT is sealed as in audit.oof (fold_datasets, assert_no_holdout).
Record: docs/results/P9_issue_scores.json (schema p9_issue_scores/1) and the hash list docs/results/P9_issue_scores.sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMA = "p9_issue_scores/1"
FOLDS = (0, 1, 2, 3)
TOL_LOGIT = 1e-3
TOL_R = 1e-3
N_ISSUE = 19
OOF_DIR = "runs/P8_oof"
OUT_DIR = "runs/P9_issue"
RECORD = "docs/results/P9_issue_scores.json"
MANIFEST = "docs/results/P9_issue_scores.sha256"
SATURATION_P = 0.999
KEYS = ("issue_logits", "R", "logit", "y_binary", "y_class", "master_index", "fold")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def reproduction(oof, new, tol_logit=TOL_LOGIT, tol_r=TOL_R):
    """Compare a new forward pass `new` (arrays from forward_all or from a P9 file) with the file of audit.oof `oof`. Never raises on a shape problem."""
    out = {"n_oof": int(np.asarray(oof["master_index"]).size), "n_new": int(np.asarray(new["master_index"]).size)}
    same_n = out["n_oof"] == out["n_new"]
    out["same_flights_same_order"] = bool(same_n and np.array_equal(np.asarray(oof["master_index"]).astype(np.int64), np.asarray(new["master_index"]).astype(np.int64)))
    out["same_labels"] = bool(same_n and np.array_equal(np.asarray(oof["y_binary"]).astype(int), np.asarray(new["y_binary"]).astype(int))
                              and np.array_equal(np.asarray(oof["y_class"]).astype(int), np.asarray(new["y_class"]).astype(int)))
    il = np.asarray(new["issue_logits"])
    out["issue_logits_shape_ok"] = bool(il.ndim == 2 and il.shape == (out["n_new"], N_ISSUE))
    out["issue_logits_finite"] = bool(np.isfinite(il).all())
    if same_n and out["same_flights_same_order"]:
        out["max_abs_dlogit"] = float(np.max(np.abs(np.asarray(oof["logit"], dtype=np.float64) - np.asarray(new["logit"], dtype=np.float64))))
        out["max_abs_dR"] = float(np.max(np.abs(np.asarray(oof["R"], dtype=np.float64) - np.asarray(new["R"], dtype=np.float64))))
    else:
        out["max_abs_dlogit"] = out["max_abs_dR"] = None
    out["tol_logit"], out["tol_R"] = tol_logit, tol_r
    out["ok"] = bool(
        out["same_flights_same_order"] and out["same_labels"] and out["issue_logits_shape_ok"] and out["issue_logits_finite"]
        and out["max_abs_dlogit"] is not None and out["max_abs_dlogit"] <= tol_logit and out["max_abs_dR"] <= tol_r
    )
    return out


def head_stats(issue_logits, y_binary, y_class):
    """RECORD: what the issue head does on the before-flights (y_binary = 1; classes 1 to 19). Not a gate."""
    il = np.asarray(issue_logits, dtype=np.float64)
    m = np.asarray(y_binary).astype(int) == 1
    if not m.any():
        return {"n_before": 0}
    z = il[m] - il[m].max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    y = np.asarray(y_class).astype(int)[m] - 1
    if y.min() < 0 or y.max() >= N_ISSUE:
        return {"n_before": int(m.sum()), "label_range_ok": False}
    top = p.argmax(axis=1)
    return {
        "n_before": int(m.sum()), "label_range_ok": True, "top1_accuracy": float((top == y).mean()), "mean_max_prob": float(p.max(axis=1).mean()),
        "share_max_prob_ge_0_999": float((p.max(axis=1) >= SATURATION_P).mean()), "mean_prob_of_true_class": float(p[np.arange(y.size), y].mean()),
    }


def compute_fold(k, root, store, groups, device, spec, batch_size, num_workers, deps, log=print):
    """One fp32 forward pass of the F* model of DEV fold k over its VAL flights. `deps` has check_fold, fold_datasets, assert_no_holdout, m (audit.p8_model)."""
    deps.check_fold(store, "dev", k)
    _, va = deps.fold_datasets(store, "dev", k)
    deps.assert_no_holdout(va.ids, store)
    run_dir = deps.m.check_run_dir(deps.m.run_dir_of(root, spec, k))
    model, _ = deps.m.load_model(run_dir, device)
    last = [0]

    def prog(d, n):
        if d - last[0] >= 640 or d == n:
            last[0] = d
            log(f"  fold {k}: {d}/{n}")

    t0 = time.time()
    res = deps.m.forward_all(model, va, groups, device, batch_size, "fp32", num_workers, prog)
    log(f"fold {k}: forward pass {time.time() - t0:.0f} s")
    return res, run_dir


def write_fold(path, res, k):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, issue_logits=res["issue_logits"], R=res["R"], logit=res["logit"], y_binary=res["y_binary"], y_class=res["y_class"],
             master_index=res["master_index"], fold=np.int64(k))
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run(folds, root, out_dir, record_path, manifest_path, make_context, log=print):
    """The whole job. make_context() -> (store, groups, device, spec, batch_size, deps). Returns the record; its "ok" says whether every fold passed."""
    root = Path(root)
    store = groups = device = spec = bs = deps = None
    recs, lines = [], []
    prev = {}
    if Path(record_path).is_file():
        try:
            prev = {int(r["fold"]): r.get("best_pt_sha256") for r in json.loads(Path(record_path).read_text(encoding="utf-8")).get("per_fold", [])}
        except (ValueError, KeyError, TypeError):
            prev = {}
    for k in sorted(set(folds)):
        oof_path = root / OOF_DIR / f"F_dev{k}.npz"
        if not oof_path.is_file():
            raise FileNotFoundError(f"{oof_path} is missing. Run python -m audit.oof first (P8.1).")
        oof = dict(np.load(oof_path))
        f_path = Path(out_dir) / f"F_dev{k}.npz"
        best_sha = prev.get(k)          # kept from the record of the run that made the file
        if f_path.is_file():
            log(f"fold {k}: {f_path} exists. Not computed again; it is checked against {oof_path} again.")
            new = dict(np.load(f_path))
            rep = reproduction(oof, new)
        else:
            if deps is None:
                store, groups, device, spec, bs, deps = make_context()
            new, run_dir = compute_fold(k, root, store, groups, device, spec, bs, 0, deps, log)
            rep = reproduction(oof, new)
            best_sha = deps.m.sha256_file(run_dir / "best.pt")
            if rep["ok"]:
                write_fold(f_path, new, k)
        hs = head_stats(new["issue_logits"], new["y_binary"], new["y_class"])
        log(f"fold {k}: {'OK' if rep['ok'] else 'FAILED'}; max |dlogit| {rep['max_abs_dlogit']}, max |dR| {rep['max_abs_dR']}; issue head top-1 on before-flights {hs.get('top1_accuracy')}, share of max prob >= {SATURATION_P}: {hs.get('share_max_prob_ge_0_999')}")
        rec = {"fold": int(k), "reproduction": rep, "issue_head_on_before_flights": hs, "best_pt_sha256": best_sha, "ok": bool(rep["ok"])}
        if rep["ok"]:
            rec["file"] = Path(os.path.relpath(f_path, root)).as_posix()      # relative to the repository root, as in the other hash lists
            rec["sha256"] = sha256_file(f_path)
            lines.append(f"{rec['sha256']}  {rec['file']}")
        recs.append(rec)
    record = {"schema": SCHEMA, "task": "P9.7", "model": "F* seed 0, fp32, eval mode", "folds": [r["fold"] for r in recs], "per_fold": recs, "ok": all(r["ok"] for r in recs)}
    write_json_atomic(record_path, record)
    if record["ok"] and lines:
        Path(manifest_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return record


def make_real_context(root, device_name="auto", batch_size=None):
    import torch

    from audit import p8_model as m
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets
    from train.checks import assert_no_holdout, check_fold

    spec = m.fstar_spec(root)
    bs = batch_size or int(spec["batch_size"])
    device = torch.device("cuda" if (device_name == "auto" and torch.cuda.is_available()) else ("cpu" if device_name == "auto" else device_name))
    store = ng.NgafidStore()
    groups = channel_groups(store)
    deps = SimpleNamespace(check_fold=check_fold, fold_datasets=fold_datasets, assert_no_holdout=assert_no_holdout, m=m)
    return store, groups, device, spec, bs, deps


def main(argv=None):
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, nargs="*", default=list(FOLDS))
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--record", default=RECORD)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    root = Path(a.root)
    rec = run(a.folds, root, root / a.out, root / a.record, root / a.manifest, lambda: make_real_context(root, a.device, a.batch_size), log=lambda s: print(s, flush=True))
    print(f"record: {root / a.record}  ok={rec['ok']}")
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
