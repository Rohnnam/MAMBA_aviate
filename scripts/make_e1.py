#!/usr/bin/env python3
"""P5.14, Table E1 (PLAN R5.1 and R5.2): NGAFID VAL results of A0, A1, A1p, A2, A3 and F*, from runs/<run id>/metrics.json. New file.

    python scripts/make_e1.py                      # writes docs/results/E1.md and docs/results/E1.json

The runs are those of the plan as changed by DEC-43 to DEC-46 (the same list as G5.1): A0 on DEV folds 0 to 3 (P3); A1 and A1p on folds 0 and 1; A2 and A3 on fold 0 only;
F* (= A1, DEC-46) on folds 0 to 3, seed 0, and on fold 0 with seeds 1 and 2. All values are the VAL part of the DEV fold at the best epoch of the run (early stop on VAL AUROC).
Stops (exit 2) if a run of the list is missing. It reads results only. It decides nothing. The sd is the sample sd (n - 1); with one run there is no sd.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.grid import grid_name, parse_name  # noqa: E402
from train.run_p5 import ABLATION_FOLDS, FSTAR_FOLDS, FSTAR_SEEDS, KIND, SEED, fstar_model, run_id, selected_run  # noqa: E402

METRICS = (("auroc", "AUROC"), ("balanced_accuracy", "Balanced accuracy"), ("f1", "F1"), ("macro_f1", "Macro-F1 (issue)"))
ORDER = ("A0", "A1", "A1p", "A2", "A3", "F*")


def run_sets(repo_root=ROOT):
    """{label: [(run id, fold, seed)]} and the seed runs {label: [...]}."""
    name, lr = fstar_model(repo_root)
    if parse_name(name)[0] != "A1x":
        raise ValueError(f"F* is {name}. This script is written for F* = A1 (DEC-46). Ask Claude.")
    _, d, _, ssm = parse_name(name)
    m3, lr3 = selected_run(3, repo_root)
    _, d3, w3, s3 = parse_name(m3)
    a1p, a2, a3 = grid_name("A1px", d, None, ssm), grid_name("A2x", d3, w3, s3), grid_name("A3x", d3, w3, s3)
    sets = {
        "A0": [(f"A0_dev{k}_s0", k, 0) for k in range(4)],
        "A1": [(run_id(name, lr, KIND, k, SEED), k, SEED) for k in ABLATION_FOLDS],
        "A1p": [(run_id(a1p, lr, KIND, k, SEED), k, SEED) for k in ABLATION_FOLDS],
        "A2": [(run_id(a2, lr3, KIND, 0, SEED), 0, SEED)],
        "A3": [(run_id(a3, lr3, KIND, 0, SEED), 0, SEED)],
        "F*": [(run_id(name, lr, KIND, k, SEED), k, SEED) for k in (*ABLATION_FOLDS, *FSTAR_FOLDS)],
    }
    sets["F*"].sort(key=lambda t: t[1])
    seeds = [(run_id(name, lr, KIND, 0, s), 0, s) for s in FSTAR_SEEDS]
    return sets, seeds, {"fstar": name, "lr": lr, "a1p": a1p, "a2": a2, "a3": a3}


def collect(runs_root, sets, seeds):
    data, missing = {}, []
    for label, items in [*sets.items(), ("F*_seeds", seeds)]:
        data[label] = []
        for rid, fold, seed in items:
            p = Path(runs_root) / rid / "metrics.json"
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                missing.append(rid)
                continue
            val = m.get("val") or {}
            data[label].append({"run": rid, "fold": fold, "seed": seed, "val": {k: val.get(k) for k, _ in METRICS}, "n_params": m.get("n_params"),
                                "batch_size": (m.get("fit_config") or {}).get("batch_size"), "gpu_hours": m.get("train_gpu_hours"), "best_epoch": m.get("best_epoch"),
                                "epochs_run": m.get("epochs_run"), "stop_reason": m.get("stop_reason")})
    return data, missing


def ms(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None, None
    a = np.asarray(v, dtype=np.float64)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None)


def fmt(values, digits=4):
    m, s = ms(values)
    if m is None:
        return "-"
    return f"{m:.{digits}f} ± {s:.{digits}f}" if s is not None else f"{m:.{digits}f} (one run)"


def folds_text(rows):
    f = sorted({r["fold"] for r in rows})
    return f"{f[0]}–{f[-1]}" if len(f) > 2 and f == list(range(f[0], f[-1] + 1)) else ", ".join(str(x) for x in f)


def build(data, names, ruleI):
    out = {"rows": {}, "per_fold_auroc": {}, "names": names}
    for label in ORDER:
        rows = data[label]
        out["rows"][label] = {"n_runs": len(rows), "folds": sorted({r["fold"] for r in rows}), "run_ids": [r["run"] for r in rows],
                              "metrics": {k: [r["val"][k] for r in rows] for k, _ in METRICS}, "n_params": sorted({r["n_params"] for r in rows if r["n_params"] is not None}),
                              "batch_size": sorted({r["batch_size"] for r in rows if r["batch_size"] is not None}),
                              "gpu_hours": [r["gpu_hours"] for r in rows], "best_epoch": [r["best_epoch"] for r in rows]}
        out["per_fold_auroc"][label] = {str(r["fold"]): r["val"]["auroc"] for r in rows}
    f, a0 = out["per_fold_auroc"]["F*"], out["per_fold_auroc"]["A0"]
    diffs = {k: f[k] - a0[k] for k in sorted(f) if k in a0}
    out["fstar_minus_a0"] = {"per_fold": diffs, "mean": float(np.mean(list(diffs.values()))), "folds_higher": int(sum(d > 0 for d in diffs.values())), "n_folds": len(diffs)}
    sd = data["F*_seeds"]
    seed_rows = [r for r in data["F*"] if r["fold"] == 0] + sd
    seed_rows.sort(key=lambda r: r["seed"])
    out["fstar_seeds_fold0"] = {"seeds": [r["seed"] for r in seed_rows], "auroc": [r["val"]["auroc"] for r in seed_rows], "run_ids": [r["run"] for r in seed_rows],
                                "metrics": {k: [r["val"][k] for r in seed_rows] for k, _ in METRICS}}
    out["rule_i"] = ruleI
    return out


def markdown(res):
    names, R = res["names"], res["rows"]
    L = ["# Table E1: NGAFID VAL results of the ablation and the final model (PLAN P5.14, R5.1 and R5.2)\n",
         "Written by `scripts/make_e1.py` from `runs/*/metrics.json`. Do not edit by hand.\n",
         "Every number is the VAL part of a DEV fold (groups the run never trained on), at the best epoch of the run. Early stop and selection used the same VAL AUROC, so these are "
         "development numbers, not test numbers. The HOLDOUT is sealed until P11.1. Mean ± sd over the runs of the row (sample sd, n - 1). Seed 0 unless a column says otherwise.\n",
         "| Model | What it is | DEV folds | Runs | AUROC | Balanced accuracy | F1 | Macro-F1 (issue) | Parameters | Batch size | GPU hours per run |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    what = {"A0": "one stack, 4 blocks, all channels (P3)", "A1": "two stacks (context and health)", "A1p": "A1 + phase-delta (no SWA)", "A2": "A1 + sliding-window attention",
            "A3": "A1 + SWA + phase-delta", "F*": "the final model = A1 (DEC-46)"}
    for label in ORDER:
        r = R[label]
        gh = [x for x in r["gpu_hours"] if x is not None]
        L.append(f"| {label} | {what[label]} | {folds_text([{'fold': f} for f in r['folds']])} | {r['n_runs']} | " + " | ".join(fmt(r["metrics"][k]) for k, _ in METRICS)
                 + f" | {', '.join(f'{n:,}' for n in r['n_params']) or '-'} | {', '.join(str(b) for b in r['batch_size']) or '-'} | {fmt(gh, 2) if gh else '-'} |")
    by_bs = {}
    for label in ORDER:
        by_bs.setdefault(", ".join(str(b) for b in R[label]["batch_size"]) or "?", []).append(label)
    bs_text = "; ".join(f"{'/'.join(v)}: {k}" for k, v in by_bs.items())
    L.append("\nA1 and F* are the same model. The two A1 runs (folds 0 and 1) are also the first two runs of F*. A2 and A3 have one run each, so they have no sd. "
             f"Batch sizes by row: {bs_text}. A difference between rows can come from the batch size as well as from the architecture.\n")
    L.append("## AUROC by DEV fold\n")
    L.append("| Model | fold 0 | fold 1 | fold 2 | fold 3 |")
    L.append("|---|---|---|---|---|")
    for label in ORDER:
        pf = res["per_fold_auroc"][label]
        L.append(f"| {label} | " + " | ".join(f"{pf[str(k)]:.4f}" if str(k) in pf else "-" for k in range(4)) + " |")
    d = res["fstar_minus_a0"]
    L.append(f"\n**F* minus A0, fold by fold (AUROC):** " + ", ".join(f"fold {k}: {v:+.4f}" for k, v in d["per_fold"].items())
             + f". Mean {d['mean']:+.4f}. F* is higher in {d['folds_higher']} of {d['n_folds']} folds. Both models have one seed per fold here.\n")
    s = res["fstar_seeds_fold0"]
    L.append("## F* seeds on DEV fold 0 (R5.2, reduced by DEC-44)\n")
    L.append("| Seed | run | AUROC | Balanced accuracy | F1 |")
    L.append("|---|---|---|---|---|")
    for i, sd in enumerate(s["seeds"]):
        L.append(f"| {sd} | {s['run_ids'][i]} | " + " | ".join(f"{s['metrics'][k][i]:.4f}" if s["metrics"][k][i] is not None else "-" for k in ("auroc", "balanced_accuracy", "f1")) + " |")
    m, sdv = ms(s["auroc"])
    L.append(f"\nAUROC over the 3 seeds: {m:.4f} ± {sdv:.4f}; range {min(s['auroc']):.4f} to {max(s['auroc']):.4f}. A0 has seed 0 only (DEC-43), so there is no A0 seed spread to compare with. "
             f"The mean F* minus A0 difference over the 4 folds is {d['mean']:+.4f}; the sd of F* over 3 seeds on one fold is {sdv:.4f}. A difference smaller than that sd is not a finding.\n")
    ri = res["rule_i"]
    if ri:
        L.append("## Rule I as run (DEC-44, DEC-45, DEC-46)\n")
        L.append("| Component | Comparison | Per-fold difference (AUROC) | Mean | Folds higher | Result |")
        L.append("|---|---|---|---|---|---|")
        L.append(f"| SWA | A2 against A1 | {', '.join(f'{x:+.4f}' for x in ri['swa']['diffs'])} (fold {', '.join(str(f) for f in ri['swa'].get('folds_seen', [0]))} only) | {ri['swa']['mean_diff']:+.4f} | "
                 f"{ri['swa']['folds_higher']} of {ri['swa']['n_folds']} | {'KEEP' if ri['swa']['keep'] else 'REMOVE'} |")
        L.append(f"| Phase-delta | A1p against A1 | {', '.join(f'{x:+.4f}' for x in ri['phase_delta']['diffs'])} | {ri['phase_delta']['mean_diff']:+.4f} | "
                 f"{ri['phase_delta']['folds_higher']} of {ri['phase_delta']['n_folds']} | {'KEEP' if ri['phase_delta']['keep'] else 'REMOVE'} |")
        L.append(f"\nThe rule keeps a component if the mean gain is at least {ri['phase_delta']['min_delta']} and the AUROC is higher with it in every fold of the ablation "
                 f"(2 folds; the plan's 3 of 4 does not apply to 2 folds, DEC-44). The two-stack partition always stays (PLAN Rule I item 4).\n")
    L.append("## Notes for the README\n")
    L.append("- **Disclosure (R8).** The change of Rule I to 2 folds and the choice to test phase-delta as A1p against A1 (instead of A3 against A2) were decided after the fold 0 results of A1, A2 and A3 "
             "were visible. The user approved each change with those numbers visible (DEC-44, DEC-45).")
    L.append("- The ablation is 2 folds and one seed. A2 and A3 are single runs. A3 on fold 1 was never run, so SWA and phase-delta together were not tested on more than fold 0. "
             "A component that helps only together with another is not detected by testing the parts one at a time.")
    au = res["fstar_seeds_fold0"]["auroc"]
    L.append(f"- The 3 seeds of F* on fold 0 differ by {max(au) - min(au):.4f} AUROC between the best and the worst (see the seed table). The ablation cannot resolve gaps smaller than a spread like that.")
    L.append("- The F* RANDOM-fold leakage runs were removed (DEC-43), so there is no leakage gap of F* (R5.3). The leakage gap of A0 and InceptionTime is in `docs/results/B1.md` (P3). "
             "InceptionTime is in B1 and not in this table.")
    L.append("- Mamba-2 lost against Mamba-1 in stage 3 with fixed sizes that were not tuned (DEC-42); SWA window and d_model came from a one-fold, one-seed grid (DEC-39 to DEC-42).")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out-dir", default="docs/results")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else ROOT / root
    out_dir = Path(a.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    sets, seeds, names = run_sets()
    data, missing = collect(root, sets, seeds)
    if missing:
        print("STOP: these runs have no metrics.json: " + ", ".join(sorted(set(missing))))
        return 2
    ri_path = ROOT / "docs" / "results" / "P5_stage4_ruleI.json"
    ruleI = json.loads(ri_path.read_text(encoding="utf-8")) if ri_path.is_file() else None
    res = build(data, names, ruleI)
    res["runs"] = {k: v for k, v in data.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "E1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out_dir / "E1.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"Written: {out_dir / 'E1.md'} and E1.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
