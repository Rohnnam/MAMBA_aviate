"""P3.10 / P3.11. Table B1 from the 16 runs of Table P3-A, and the records R3.2 and R3.3.

    python scripts/make_b1.py            # writes docs/results/B1.md
    python scripts/make_b1.py --preview  # prints it, writes nothing

Reads runs/<run id>/metrics.json of the 16 runs (train/run_table_p3a.py). A run directory must hold config.yaml, commit.txt, env.txt and
metrics.json (G3.5). Mean and standard deviation are over the 4 folds (sample sd, ddof = 1), per model and split.
R3.2: leakage gap = mean AUROC on RANDOM folds minus mean AUROC on DEV folds, per model.
R3.3: projection = (mean GPU hours of one run, all 16 runs) x 81 + 10 (PLAN Section 8 and 5.7). Over 150: FB3.2 / 5.7 applies.
It changes no value. It only reads and reports.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from train.run_table_p3a import FOLDS, KINDS, MODELS, run_id  # noqa: E402

N_NGAFID_RUNS = 81
N_NCMAPSS_HOURS = 10
BUDGET_HOURS = 150
MAX_EPOCHS = 30
REQUIRED_FILES = ("config.yaml", "commit.txt", "env.txt", "metrics.json")
METRICS = (("auroc", "AUROC"), ("balanced_accuracy", "Balanced accuracy"), ("f1", "F1"), ("macro_f1", "Macro-F1"))


def load_runs(root):
    """Returns ({run_id: metrics}, [problems]). A problem is a missing file or a missing run."""
    runs, problems = {}, []
    for m in MODELS:
        for k in KINDS:
            for f in FOLDS:
                rid = run_id(m, k, f)
                d = Path(root) / rid
                missing = [x for x in REQUIRED_FILES if not (d / x).is_file()]
                if missing:
                    problems.append(f"{rid}: missing {', '.join(missing)}")
                    continue
                runs[rid] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    return runs, problems


def mean_sd(xs):
    xs = [float(x) for x in xs]
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else float("nan"))


def values(runs, model, kind, key):
    out = []
    for f in FOLDS:
        v = (runs[run_id(model, kind, f)].get("val") or {}).get(key)
        if v is not None:
            out.append(v)
    return out


def fmt(xs):
    if len(xs) != len(FOLDS):
        return "none" if not xs else f"incomplete ({len(xs)} of {len(FOLDS)} folds)"
    m, s = mean_sd(xs)
    return f"{m:.4f} ± {s:.4f}"


def summary(runs):
    """All numbers of the report, as a dict (the tests read this)."""
    out = {"auroc_mean": {}, "gap": {}, "hours": [], "projection": None}
    for m in MODELS:
        for k in KINDS:
            out["auroc_mean"][(m, k)] = mean_sd(values(runs, m, k, "auroc"))[0]
        out["gap"][m] = out["auroc_mean"][(m, "random")] - out["auroc_mean"][(m, "dev")]
    out["hours"] = [float(r["train_gpu_hours"]) for r in runs.values()]
    out["mean_hours"] = statistics.fmean(out["hours"])
    out["projection"] = out["mean_hours"] * N_NGAFID_RUNS + N_NCMAPSS_HOURS
    out["over_budget"] = out["projection"] > BUDGET_HOURS
    return out


def notes(runs, batch_sizes=None):
    """The notes under Table B1. Facts from the metrics files and the batch-size files only."""
    capped = [rid for rid, r in runs.items() if r.get("stop_reason") == "max_epochs"]
    late = [rid for rid in capped if runs[rid]["best_epoch"] >= MAX_EPOCHS - 5]
    bs = batch_sizes or {}
    L = ["## Notes", "",
         "- Seed 0 only (Table P3-A). The sd is over the 4 folds. It is not a seed sd.",
         "- Batch size: " + (", ".join(f"{m} {bs[m]}" for m in MODELS if m in bs) if bs else "not given here") +
         ". The training recipe is the same for both models (DEC-26, DEC-28). The difference in batch size is a difference in the comparison.",
         "- InceptionTime has a binary head only. Its macro-F1 is none.",
         f"- Runs that stopped at the cap of {MAX_EPOCHS} epochs: {len(capped)} of {len(runs)}"
         + (f" ({', '.join(sorted(capped))})" if capped else "") + ".",
         f"- Of these, {len(late)} had the best epoch at {MAX_EPOCHS - 5} or later" + (f" ({', '.join(sorted(late))})" if late else "") +
         ". The cap is a fixed value of PLAN 4.2. It is not changed after the result (R8). Those models may have trained longer with a larger cap.",
         "- DEV folds hold out a different aircraft group in each VAL part. RANDOM folds split flights, so one aircraft can be in TRAIN and VAL. A positive gap means RANDOM is higher.",
         ""]
    return L


def render(runs, batch_sizes=None):
    s = summary(runs)
    L = ["# Table B1: first baselines on NGAFID (P3.10)", "",
         "Seed 0. Mean ± sample standard deviation (ddof 1) over the 4 folds of each split. Metrics are from the best epoch on the VAL fold.",
         "DEV: predefined folds 1 to 4, a different aircraft group in VAL each time. RANDOM: flight-level folds. HOLDOUT is not used.", ""]
    L += ["| Model | Split | " + " | ".join(n for _, n in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for m in MODELS:
        for k in KINDS:
            L.append(f"| {m} | {k.upper()} | " + " | ".join(fmt(values(runs, m, k, key)) for key, _ in METRICS) + " |")
    L += ["", "Macro-F1 is for the 19 issue classes. InceptionTime has a binary head only, so its macro-F1 is none.", "",
          "## Runs", "", "| Run | Best epoch | Epochs | Stop | AUROC | GPU hours | Peak MB |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for k in KINDS:
            for f in FOLDS:
                rid = run_id(m, k, f)
                r = runs[rid]
                L.append(f"| {rid} | {r['best_epoch']} | {r['epochs_run']} | {r['stop_reason']} | {r['val']['auroc']:.4f} | {r['train_gpu_hours']:.2f} | {r.get('peak_gpu_mb', 0):.0f} |")
    L += ["", "## R3.2 Leakage gap", "", "Gap = mean AUROC on RANDOM folds minus mean AUROC on DEV folds. The header has no aircraft ID, so this is the only check of aircraft leakage.", "",
          "| Model | AUROC RANDOM | AUROC DEV | Gap |", "|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {s['auroc_mean'][(m, 'random')]:.4f} | {s['auroc_mean'][(m, 'dev')]:.4f} | {s['gap'][m]:+.4f} |")
    L += ["", "## R3.3 Compute projection", "",
          f"- Runs measured: {len(s['hours'])}. Mean GPU hours of one run: {s['mean_hours']:.3f} h.",
          f"- Projection = {s['mean_hours']:.3f} x {N_NGAFID_RUNS} + {N_NCMAPSS_HOURS} = {s['projection']:.1f} GPU hours. Budget: {BUDGET_HOURS} h.",
          "- " + ("OVER the budget. The reductions of PLAN 5.7 (FB3.2) apply, each with a decision record." if s["over_budget"] else "Within the budget. No reduction is needed."),
          "", "The 81 is the NGAFID total of PLAN Section 8 (up to 81). The 10 is the N-CMAPSS allowance. Runs of later phases can differ from these runs in cost.", ""]
    L += notes(runs, batch_sizes)
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="docs/results/B1.md")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    runs, problems = load_runs(root)
    if problems:
        print("STOP: the 16 runs are not complete (G3.5):")
        for p in problems:
            print("  " + p)
        return 1
    try:
        from train.batch_sizes import batch_size_for

        bsz = {m: batch_size_for(m, REPO_ROOT) for m in MODELS}
    except (OSError, ValueError, KeyError):
        bsz = None
    text = render(runs, bsz)
    if a.preview:
        print(text)
        return 0
    out = Path(a.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    s = summary(runs)
    print(f"projection {s['projection']:.1f} GPU hours (budget {BUDGET_HOURS}); gaps " + ", ".join(f"{m} {g:+.4f}" for m, g in s["gap"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
