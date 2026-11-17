"""P8. The control runs, one after another. Resumable. (PLAN P8.2 and P8.3, DEV folds 0 and 1 by DEC-45 item 3; DEC-61.)

    python -m train.run_p8 --stage controls             # run what is not complete
    python -m train.run_p8 --stage controls --status    # show the runs
    python -m train.run_p8 --stage controls --dry-run   # print the commands

Stage "controls": the operational-only model (oponly, P8.2) and the monitoring-only model (mononly, P8.3) on DEV folds 0 and 1, seed 0. 4 runs, in this order:
fold 0 oponly, fold 0 mononly, fold 1 oponly, fold 1 mononly. Each run is a call of `python -m train.train_p8`; the learning rate and the batch size are those of
configs/model_fstar.yaml. A complete run (metrics.json) is skipped. A run that stopped half way resumes at its last finished epoch.
`--num-workers N` loads the batches in N worker processes (default 2, the setting of the P5 runs since DEC-45; the content and the order of the batches do not depend on N).
The log of each run: runs/_logs/<run id>.log. The launcher stops at the first run that fails (exit code 1). It deletes nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from audit.p8_model import fstar_spec
from train.train_p8 import KIND, run_id
from utils.runlog import REPO_ROOT

FOLDS = (0, 1)  # DEC-45 item 3: the control models run on DEV folds 0 and 1
SEED = 0
ORDER = ("oponly", "mononly")


def stage_runs(stage):
    if str(stage) != "controls":
        raise ValueError(f"stage {stage!r} is not defined. The stage is: controls")
    return [dict(variant=v, kind=KIND, fold=f, seed=SEED) for f in FOLDS for v in ORDER]


def run_state(root, rid):
    d = Path(root) / rid
    if (d / "metrics.json").exists():
        return "complete"
    if (d / "config.yaml").exists():
        return "partial"
    return "todo"


def rid_of(spec, r):
    return run_id(spec, r["variant"], r["fold"], r["seed"], r["kind"])


def print_status(root, spec, runs):
    done = 0
    for r in runs:
        rid = rid_of(spec, r)
        st = run_state(root, rid)
        extra = ""
        if st == "complete":
            done += 1
            mj = json.loads((Path(root) / rid / "metrics.json").read_text(encoding="utf-8"))
            auroc = (mj.get("val") or {}).get("auroc")
            extra = f"  AUROC {auroc:.4f}  epochs {mj.get('epochs_run')}  {mj.get('train_gpu_hours'):.2f} h  ({mj.get('stop_reason')})" if auroc is not None else "  (no AUROC)"
        print(f"{rid:<52} {st}{extra}")
    print(f"{done} of {len(runs)} complete.")
    return done


def command(r, root, python=None, workers=0):
    cmd = [python or sys.executable, "-m", "train.train_p8", "--variant", r["variant"], "--fold", str(r["fold"]), "--seed", str(r["seed"]), "--runs-root", str(root)]
    if int(workers) > 0:
        cmd += ["--num-workers", str(int(workers))]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2, help="batch loading processes (default 2)")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    spec = fstar_spec(REPO_ROOT)
    runs = stage_runs(a.stage)
    if a.status:
        print_status(root, spec, runs)
        return 0
    logs = root / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for r in runs:
        rid = rid_of(spec, r)
        if run_state(root, rid) == "complete":
            print(f"{rid}: complete. Skipped.", flush=True)
            continue
        cmd = command(r, root, workers=a.num_workers)
        if a.dry_run:
            print(" ".join(cmd))
            continue
        env = dict(os.environ, PYTHONUNBUFFERED="1")  # the log file shows each epoch as it ends
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: start ({run_state(root, rid)})", flush=True)
        t0 = time.time()
        with open(logs / f"{rid}.log", "a", encoding="utf-8") as lf:
            lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n")
            lf.flush()
            code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
        if code != 0:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: FAILED with code {code}. See {logs / (rid + '.log')}. Stopped.", flush=True)
            return 1
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    if not a.dry_run:
        print_status(root, spec, runs)
        print(f"Stage {a.stage} done. {(time.time() - t_all) / 3600:.2f} h this session.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
