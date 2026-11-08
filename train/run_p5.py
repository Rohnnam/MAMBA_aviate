"""P5. The runs of one grid stage, one after another. Resumable. (PLAN P5.1 to P5.7, with the changes of DEC-44 and DEC-45.)

    python -m train.run_p5 --stage 1             # run what is not complete
    python -m train.run_p5 --stage 1 --status    # show the runs
    python -m train.run_p5 --stage 1 --dry-run   # print the commands

Stage 1 (P5.1): F-full = A3x_d<D>_w128_m1 (two-stack, SWA W = SWA_W_START, phase-delta, mamba1), LR_GRID x D_MODEL_GRID (learning rate outer, d_model inner),
DEV fold 0, seed 0. 4 runs. Rule S selects (scripts/select_p5.py).
Stage 2 (P5.2): the window W in SWA_W_GRID, with the d_model and the learning rate that stage 1 selected (docs/results/P5_stage1_selection.json). The run
for W = SWA_W_START (128) is the run of stage 1: it has the same run id, so it is not run again and Rule S reads it. 3 new runs.
Stage 3 (P5.3): the same d_model, window and learning rate that stage 2 selected, with mamba2 (m2). 1 new run. The list has two runs: the stage 2 winner (mamba1,
complete, so it is skipped) and the mamba2 run. Rule S selects between them. A tie goes to mamba1 (PLAN P5.3).
Stage 4 (P5.4, the ablation, changed by DEC-44 and DEC-45): the model of stage 3 gives d_model, learning rate and ssm. The runs are A1 (two stacks) and A1p (A1 + phase-delta, no SWA, model
name A1px_d<D>_<m>) on DEV folds 0 and 1, seed 0, in the order fold 0 (A1, A1p), fold 1 (A1, A1p). 4 runs. SWA (A2 against A1) is decided by the A2 runs that exist (A2 fold 0 is lower than A1: Rule I
cannot be met, DEC-45), so A2 on fold 1 and A3 on fold 1 do not run. Phase-delta is A1p against A1 (DEC-45 changes PLAN P5 Rule I item 3, which says A3 against A2).
Stage "56" = stage 5, then stage 6 (4 runs), so that one launcher call queues both.
Stage 5 (P5.6, changed by DEC-44): F* (the model that Rule I chose, docs/results/P5_stage4_ruleI.json) with seed 0 on DEV folds 2 and 3, the folds that the ablation does not cover. 2 runs.
Stage 6 (P5.7, changed by DEC-44): F* with seeds 1 and 2 on DEV fold 0 only. 2 runs (PLAN P5.7 has 16 runs: F* and A0, folds 0-3, seeds 1 and 2).
`--num-workers N` (any stage) loads the batches in N worker processes. The default 0 is the setting of every earlier run. The order and the content of the batches do not depend on N.
Each run is a call of `python -m train.train_p5` with its run id <model>_lr<lr>_dev0_s0 and the batch size of that model from docs/results/P5_preflight.json
(the rule of P3.7, DEC-26, DEC-37). A complete run (metrics.json) is skipped. A run that stopped half way resumes at its last finished epoch.
The log of each run: runs/_logs/<run id>.log. The launcher stops at the first run that fails (exit code 1). It deletes nothing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from models.grid import grid_name, parse_name
from models.registry import load_constants
from utils.runlog import REPO_ROOT

PREFLIGHT = "docs/results/P5_preflight.json"
PREFLIGHT_EXTRA = "docs/results/P5_preflight_extra.json"  # models measured later (python -m train.p5_preflight --models ...). The first file is never rewritten.
SELECTION = "docs/results/P5_stage{stage}_selection.json"
KIND, FOLD, SEED = "dev", 0, 0
ABLATION_FOLDS = (0, 1)  # DEC-44: DEV folds 0 and 1 (PLAN P5.4 says 0-3; the user approved the cut on 2026-11-08)
ABLATION_BASES = ("A1x", "A1px")  # DEC-45: the ablation runs are A1 and A1p (A2 and A3 only where they already exist)
FSTAR_FOLDS = (2, 3)  # DEC-44: F* seed 0 on the folds that the ablation does not cover
FSTAR_SEEDS = (1, 2)  # DEC-44: F* seeds 1 and 2 on DEV fold 0 only (PLAN P5.7: folds 0-3)
RULE_I = "docs/results/P5_stage4_ruleI.json"


def lr_tag(lr):
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e")


def run_id(model, lr, kind=KIND, fold=FOLD, seed=SEED):
    return f"{model}_lr{lr_tag(lr)}_{kind}{fold}_s{seed}"


def batch_size_for(model, root=None):
    """The batch size of a model: the rule of P3.7, measured by the preflight. Looks in the preflight file, then in the extra file."""
    base = Path(root or REPO_ROOT)
    p = base / PREFLIGHT
    if not p.is_file():
        raise FileNotFoundError(f"{p} is missing. Run the preflight first.")
    for name in (PREFLIGHT, PREFLIGHT_EXTRA):
        f = base / name
        if not f.is_file():
            continue
        row = json.loads(f.read_text(encoding="utf-8"))["models"].get(model)
        if row and isinstance(row.get("batch_size"), int):
            return row["batch_size"]
    raise KeyError(f"no batch size for {model!r} in {PREFLIGHT} or {PREFLIGHT_EXTRA}. A model that is not in them has not been measured. "
                   f"Measure it:  python -m train.p5_preflight --models {model}")


def selected_run(stage, root=None):
    """The configuration that Rule S selected in an earlier stage: (model name, learning rate). Read from the selection file of scripts/select_p5.py."""
    f = Path(root or REPO_ROOT) / SELECTION.format(stage=stage)
    if not f.is_file():
        raise FileNotFoundError(f"{f} is missing. Finish stage {stage} and run:  python scripts/select_p5.py --stage {stage}")
    sel = json.loads(f.read_text(encoding="utf-8"))["selected"]
    return sel["model"], float(sel["lr"])


def fstar_model(root=None):
    """(model name, learning rate) of F*, from the Rule I output of scripts/select_p5.py --stage 4. The learning rate is the one of stage 3."""
    f = Path(root or REPO_ROOT) / RULE_I
    if not f.is_file():
        raise FileNotFoundError(f"{f} is missing. Finish stage 4 and run:  python scripts/select_p5.py --stage 4")
    res = json.loads(f.read_text(encoding="utf-8"))
    if not res.get("fstar_model"):
        raise ValueError(f"Rule I chose a model that has no name yet ({res.get('fstar')}). P5.6 needs it built first. Ask Claude.")
    return res["fstar_model"], selected_run(3, root)[1]


def stage_runs(stage, root=None):
    arch = load_constants()["architecture"]
    if str(stage) == "1":
        w = arch["SWA_W_START"]
        return [dict(model=grid_name("A3x", d, w, "m1"), lr=float(lr), kind=KIND, fold=FOLD, seed=SEED) for lr in arch["LR_GRID"] for d in arch["D_MODEL_GRID"]]
    if str(stage) == "2":
        base, d, w, ssm = parse_name(selected_run(1, root)[0])
        lr = selected_run(1, root)[1]
        if w != arch["SWA_W_START"] or ssm != "m1":
            raise ValueError(f"the stage 1 selection {base}_d{d}_w{w}_{ssm} is not a model of stage 1")
        return [dict(model=grid_name(base, d, win, ssm), lr=lr, kind=KIND, fold=FOLD, seed=SEED) for win in arch["SWA_W_GRID"]]
    if str(stage) == "3":
        model, lr = selected_run(2, root)
        base, d, w, ssm = parse_name(model)
        if ssm != "m1" or w not in arch["SWA_W_GRID"]:
            raise ValueError(f"the stage 2 selection {model} is not a mamba1 model of the window grid")
        return [dict(model=model, lr=lr, kind=KIND, fold=FOLD, seed=SEED), dict(model=grid_name(base, d, w, "m2"), lr=lr, kind=KIND, fold=FOLD, seed=SEED)]
    if str(stage) == "4":
        model, lr = selected_run(3, root)
        base, d, w, ssm = parse_name(model)
        if base != "A3x" or w not in arch["SWA_W_GRID"]:
            raise ValueError(f"the stage 3 selection {model} is not an A3x model of the window grid")
        names = [grid_name(b, d, None, ssm) for b in ABLATION_BASES]  # A1, A1p
        return [dict(model=m, lr=lr, kind=KIND, fold=f, seed=SEED) for f in ABLATION_FOLDS for m in names]
    if str(stage) == "56":  # stages 5 and 6 in one launcher call (DEC-46): the runs of stage 5, then the runs of stage 6
        return stage_runs(5, root) + stage_runs(6, root)
    if str(stage) in ("5", "6"):
        model, lr = fstar_model(root)
        if str(stage) == "5":
            return [dict(model=model, lr=lr, kind=KIND, fold=f, seed=SEED) for f in FSTAR_FOLDS]
        return [dict(model=model, lr=lr, kind=KIND, fold=FOLD, seed=sd) for sd in FSTAR_SEEDS]
    raise ValueError(f"stage {stage!r} is not defined yet")


def run_state(root, rid):
    d = Path(root) / rid
    if (d / "metrics.json").exists():
        return "complete"
    if (d / "config.yaml").exists():
        return "partial"
    return "todo"


def print_status(root, runs):
    done = 0
    for r in runs:
        rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
        st = run_state(root, rid)
        extra = ""
        if st == "complete":
            done += 1
            mj = json.loads((Path(root) / rid / "metrics.json").read_text(encoding="utf-8"))
            extra = f"  AUROC {(mj.get('val') or {}).get('auroc'):.4f}  epochs {mj.get('epochs_run')}  {mj.get('train_gpu_hours'):.2f} h  ({mj.get('stop_reason')})"
        print(f"{rid:<44} {st}{extra}")
    print(f"{done} of {len(runs)} complete.")
    return done


def command(r, root, python=None, workers=0):
    rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
    cmd = [python or sys.executable, "-m", "train.train_p5", "--model", r["model"], "--kind", r["kind"], "--fold", str(r["fold"]), "--seed", str(r["seed"]),
           "--batch-size", str(batch_size_for(r["model"])), "--lr", str(r["lr"]), "--run-id", rid, "--runs-root", str(root)]
    if int(workers) > 0:
        cmd += ["--num-workers", str(int(workers))]  # the argument already exists in train.train_ngafid (locked); the default 0 is what every earlier run used
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0, help="batch loading processes (default 0, as in every earlier run)")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    runs = stage_runs(a.stage)
    if a.status:
        print_status(root, runs)
        return 0
    missing = []
    for r in runs:
        if run_state(root, run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])) == "complete":
            continue
        try:
            batch_size_for(r["model"])
        except KeyError:
            missing.append(r["model"])
    if missing:
        print(f"STOP: no measured batch size for: {' '.join(missing)}\nMeasure them first (a few minutes):  python -m train.p5_preflight --models {' '.join(missing)}", flush=True)
        return 2
    logs = root / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for r in runs:
        rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
        if run_state(root, rid) == "complete":
            print(f"{rid}: complete. Skipped.", flush=True)
            continue
        cmd = command(r, root, workers=a.num_workers)
        if a.dry_run:
            print(" ".join(cmd))
            continue
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: start ({run_state(root, rid)})", flush=True)
        t0 = time.time()
        with open(logs / f"{rid}.log", "a", encoding="utf-8") as lf:
            lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n")
            lf.flush()
            code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
        if code != 0:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: FAILED with code {code}. See {logs / (rid + '.log')}. Stopped.", flush=True)
            return 1
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    if not a.dry_run:
        print_status(root, runs)
        print(f"Stage {a.stage} done. {(time.time() - t_all) / 3600:.2f} h this session.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
