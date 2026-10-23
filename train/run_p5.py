"""P5. The runs of one grid stage, one after another. Resumable. (PLAN P5.1 to P5.3; the later stages are added when their inputs exist.)

    python -m train.run_p5 --stage 1             # run what is not complete
    python -m train.run_p5 --stage 1 --status    # show the runs
    python -m train.run_p5 --stage 1 --dry-run   # print the commands

Stage 1 (P5.1): F-full = A3x_d<D>_w128_m1 (two-stack, SWA W = SWA_W_START, phase-delta, mamba1), LR_GRID x D_MODEL_GRID (learning rate outer, d_model inner),
DEV fold 0, seed 0. 4 runs. Rule S selects (scripts/select_p5.py).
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

from models.grid import grid_name
from models.registry import load_constants
from utils.runlog import REPO_ROOT

PREFLIGHT = "docs/results/P5_preflight.json"
KIND, FOLD, SEED = "dev", 0, 0


def lr_tag(lr):
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e")


def run_id(model, lr, kind=KIND, fold=FOLD, seed=SEED):
    return f"{model}_lr{lr_tag(lr)}_{kind}{fold}_s{seed}"


def batch_size_for(model, root=None):
    p = Path(root or REPO_ROOT) / PREFLIGHT
    if not p.is_file():
        raise FileNotFoundError(f"{p} is missing. Run the preflight first.")
    row = json.loads(p.read_text(encoding="utf-8"))["models"].get(model)
    if not row or not isinstance(row.get("batch_size"), int):
        raise KeyError(f"no batch size for {model!r} in {p}. Add it to the preflight (a model that is not in it has not been measured).")
    return row["batch_size"]


def stage_runs(stage):
    arch = load_constants()["architecture"]
    if str(stage) == "1":
        w = arch["SWA_W_START"]
        return [dict(model=grid_name("A3x", d, w, "m1"), lr=float(lr), kind=KIND, fold=FOLD, seed=SEED) for lr in arch["LR_GRID"] for d in arch["D_MODEL_GRID"]]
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


def command(r, root, python=None):
    rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
    return [python or sys.executable, "-m", "train.train_p5", "--model", r["model"], "--kind", r["kind"], "--fold", str(r["fold"]), "--seed", str(r["seed"]),
            "--batch-size", str(batch_size_for(r["model"])), "--lr", str(r["lr"]), "--run-id", rid, "--runs-root", str(root)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    runs = stage_runs(a.stage)
    if a.status:
        print_status(root, runs)
        return 0
    logs = root / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for r in runs:
        rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
        if run_state(root, rid) == "complete":
            print(f"{rid}: complete. Skipped.", flush=True)
            continue
        cmd = command(r, root)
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
