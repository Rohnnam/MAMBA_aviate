"""R8.2 and the control-run part of G8.5 (DEC-61).

    python -m audit.p8_controls            # reads the 4 control runs and the F* runs of the same folds; writes docs/results/P8B_controls.json

For each variant (oponly = P8.2, mononly = P8.3) and each DEV fold of the control runs (0 and 1, DEC-45 item 3): the VAL metrics at the best epoch from metrics.json,
the epochs, the GPU hours, the sha256 of best.pt, and a check that the run is what it claims to be (config.yaml: variant, fold, seed, masked channel ids, phase,
no limits, and a fit configuration and model configuration equal to those of the F* run of the same fold, except num_workers). R8.2 = the AUROC of each variant,
mean +- sd over the folds (sample sd, n - 1, as in Table E1); the F* AUROC of the same folds is written next to it. No gate looks at these numbers.
G8.5 (controls part) = the 4 runs are complete and their configs check out. G8.5 as a whole also needs the 7 suite runs and the removal tests (a later record).
Exit code 0: all 4 runs are complete and check out. 1: not yet or a check fails (the record is written anyway, with ok = false).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import yaml

SCHEMA = "p8b_controls/1"
RECORD = "docs/results/P8B_controls.json"
FOLDS = (0, 1)
VARIANT_ORDER = ("oponly", "mononly")
TASK = {"oponly": "P8.2", "mononly": "P8.3"}
IGNORED_FIT_KEYS = ("num_workers",)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def mean_sd(values):
    """(mean, sample sd with n - 1, n) of the finite values. sd is None for fewer than 2 values, mean is None for none."""
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None, 1
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)), len(v)


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def config_problems(cfg, fstar_cfg, variant, fold, seed, groups):
    """Everything in a control run's config.yaml that is not what DEC-61 says. [] = the run is what it claims to be.

    cfg: the config.yaml of the control run; fstar_cfg: the config.yaml of the F* run of the same fold (or None); groups: {group: channel ids}.
    """
    from train.train_p8 import VARIANTS, mask_channel_ids

    p = []
    v = VARIANTS[variant]
    for k, want in (("variant", variant), ("kind", "dev"), ("fold", fold), ("task", v["task"]), ("smoke", False)):
        if cfg.get(k) != want:
            p.append(f"{k} is {cfg.get(k)!r}, expected {want!r}")
    if (cfg.get("fit_config") or {}).get("seed") != seed:
        p.append(f"seed is {(cfg.get('fit_config') or {}).get('seed')!r}, expected {seed!r}")
    if cfg.get("masked_channel_ids") != mask_channel_ids(variant, groups):
        p.append("masked_channel_ids differ from the channels of the groups " + "+".join(v["mask_groups"]))
    if bool(cfg.get("zero_phase")) != bool(v["zero_phase"]):
        p.append(f"zero_phase is {cfg.get('zero_phase')!r}, expected {bool(v['zero_phase'])!r}")
    lim = cfg.get("limits") or {}
    if lim.get("train") is not None or lim.get("val") is not None:
        p.append(f"the run used limits {lim}")
    if fstar_cfg is None:
        p.append("the config.yaml of the F* run of this fold is missing")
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


def run_row(root, spec, variant, fold, seed, groups):
    from train.train_p8 import run_id

    rid = run_id(spec, variant, fold, seed)
    d = Path(root) / "runs" / rid
    row = {"variant": variant, "task": TASK[variant], "fold": fold, "seed": seed, "run_id": rid, "complete": False, "problems": []}
    if not (d / "metrics.json").is_file():
        row["problems"].append("metrics.json is missing: the run is not complete")
        return row
    mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    val = mj.get("val") or {}
    for k in ("auroc", "balanced_accuracy", "f1", "macro_f1", "n", "n_positive"):
        row[k] = val.get(k)
    for k in ("epochs_run", "best_epoch", "stop_reason", "n_params", "train_gpu_hours", "peak_gpu_mb"):
        row[k] = mj.get(k)
    if not (d / "best.pt").is_file():
        row["problems"].append("best.pt is missing")
    else:
        row["best_pt_sha256"] = sha256_file(d / "best.pt")
    if not (d / "config.yaml").is_file():
        row["problems"].append("config.yaml is missing")
    else:
        fdir = Path(root) / "runs" / f"{spec['model']}_lr{_lr_tag(spec['lr'])}_dev{fold}_s{seed}"
        fcfg = load_yaml(fdir / "config.yaml") if (fdir / "config.yaml").is_file() else None
        row["problems"] += config_problems(load_yaml(d / "config.yaml"), fcfg, variant, fold, seed, groups)
    if row.get("auroc") is None or not math.isfinite(float(row["auroc"])):
        row["problems"].append("no finite AUROC in metrics.json")
    if spec.get("n_params") is not None and row.get("n_params") != spec["n_params"]:
        row["problems"].append(f"n_params {row.get('n_params')} differs from F* {spec['n_params']}")
    row["complete"] = True
    return row


def _lr_tag(lr):
    from audit.p8_model import lr_tag

    return lr_tag(lr)


def fstar_auroc(root, spec, fold, seed=0):
    f = Path(root) / "runs" / f"{spec['model']}_lr{_lr_tag(spec['lr'])}_dev{fold}_s{seed}" / "metrics.json"
    if not f.is_file():
        return None
    return (json.loads(f.read_text(encoding="utf-8")).get("val") or {}).get("auroc")


def build_record(rows, fstar):
    """rows: run_row dicts in the order variant, fold. fstar: {fold: AUROC of F* seed 0}. The record dict (no file is written here)."""
    summary = {}
    for v in VARIANT_ORDER:
        rr = [r for r in rows if r["variant"] == v and r["complete"]]
        m, sd, n = mean_sd([r.get("auroc") for r in rr])
        summary[v] = {"task": TASK[v], "auroc_mean": m, "auroc_sd": sd, "n_folds": n, "folds": [r["fold"] for r in rr],
                      "auroc_by_fold": {str(r["fold"]): r.get("auroc") for r in rr}}
    fm, fsd, fn = mean_sd([fstar.get(f) for f in FOLDS])
    n_complete = sum(1 for r in rows if r["complete"])
    problems = [f"{r['run_id']}: {x}" for r in rows for x in r["problems"]]
    ok = n_complete == len(VARIANT_ORDER) * len(FOLDS) and not problems
    return {
        "schema": SCHEMA, "decision": "DEC-61", "ok": bool(ok), "n_expected": len(VARIANT_ORDER) * len(FOLDS), "n_complete": n_complete,
        "g8_5_controls": {"id": "G8.5 (controls part)", "ok": bool(ok), "note": "4 runs by DEC-45 item 3; the PLAN's 8 is read as 4 (DEC-59 (a)). G8.5 also needs the 7 suite runs and the removal tests."},
        "r8_2": summary, "fstar_reference": {"auroc_by_fold": {str(f): fstar.get(f) for f in FOLDS}, "auroc_mean": fm, "auroc_sd": fsd, "n_folds": fn},
        "sd": "sample sd (n - 1)", "problems": problems, "runs": rows,
    }


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def format_table(rec):
    lines = [f"{'run':<52} {'AUROC':>7} {'BA':>7} {'epochs':>6} {'hours':>6}  state"]
    for r in rec["runs"]:
        if r["complete"]:
            lines.append(f"{r['run_id']:<52} {r['auroc']:>7.4f} {r['balanced_accuracy']:>7.4f} {r['epochs_run']:>6} {r['train_gpu_hours']:>6.2f}  {'ok' if not r['problems'] else 'PROBLEM'}")
        else:
            lines.append(f"{r['run_id']:<52} {'-':>7} {'-':>7} {'-':>6} {'-':>6}  not complete")
    for v in VARIANT_ORDER:
        s = rec["r8_2"][v]
        sd = "-" if s["auroc_sd"] is None else f"{s['auroc_sd']:.4f}"
        mean = "-" if s["auroc_mean"] is None else f"{s['auroc_mean']:.4f}"
        lines.append(f"R8.2 {v:<8} ({s['task']}): AUROC {mean} +- {sd} over {s['n_folds']} fold(s)")
    f = rec["fstar_reference"]
    lines.append("F* on the same folds: " + ", ".join(f"fold {k}: {x:.4f}" if x is not None else f"fold {k}: -" for k, x in f["auroc_by_fold"].items()))
    for p in rec["problems"]:
        lines.append("PROBLEM: " + p)
    lines.append(f"G8.5 (controls part): {'PASS' if rec['ok'] else 'NOT YET / FAIL'}  ({rec['n_complete']} of {rec['n_expected']} runs complete)")
    return "\n".join(lines)


def main(argv=None):
    from audit.p8_model import fstar_spec
    from data import ngafid as ng
    from data.datasets import channel_groups
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--record", default=RECORD)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    root = Path(args.root)
    spec = fstar_spec(root)
    groups = channel_groups(ng.NgafidStore())
    rows = [run_row(root, spec, v, f, args.seed, groups) for f in FOLDS for v in VARIANT_ORDER]
    rec = build_record(rows, {f: fstar_auroc(root, spec, f, args.seed) for f in FOLDS})
    path = Path(args.record)
    path = path if path.is_absolute() else root / path
    write_json_atomic(path, rec)
    print(format_table(rec))
    print(f"record: {path}")
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
