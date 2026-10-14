"""P3.10. The 16 runs of Table P3-A, one after another. Resumable.

    python -m train.run_table_p3a            # run what is not complete
    python -m train.run_table_p3a --status   # show the 16 runs

Order: A0 on DEV folds 0-3, A0 on RANDOM folds 0-3, InceptionTime on DEV folds 0-3, InceptionTime on RANDOM folds 0-3. Seed 0 (PLAN Table P3-A).
Each run is a call of `python -m train.train_ngafid` with its own run id `<model>_<kind><fold>_s0`. A complete run (metrics.json) is skipped.
A run that stopped half way resumes at its last finished epoch. The log of each run: runs/_logs/<run id>.log.
The launcher stops at the first run that fails and exits with code 1. It does not skip a failed run. It deletes nothing.
Batch sizes: train/batch_sizes.py (DEC-26, DEC-28). Nothing here tunes a model value.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from train.batch_sizes import batch_size_for
from utils.runlog import REPO_ROOT

MODELS = ("A0", "InceptionTime")
KINDS = ("dev", "random")
FOLDS = (0, 1, 2, 3)
SEED = 0


def table_runs():
    return [(m, k, f) for m in MODELS for k in KINDS for f in FOLDS]


def run_id(model, kind, fold, seed=SEED):
    return f"{model}_{kind}{fold}_s{seed}"


def run_state(root, rid):
    d = Path(root) / rid
    if (d / "metrics.json").exists():
        return "complete"
    if (d / "config.yaml").exists():
        return "partial"
    return "todo"


def status_rows(root):
    rows = []
    for m, k, f in table_runs():
        rid = run_id(m, k, f)
        row = {"run_id": rid, "state": run_state(root, rid)}
        if row["state"] == "complete":
            mj = json.loads((Path(root) / rid / "metrics.json").read_text(encoding="utf-8"))
            row.update(auroc=(mj.get("val") or {}).get("auroc"), epochs=mj.get("epochs_run"), hours=mj.get("train_gpu_hours"), stop=mj.get("stop_reason"))
        rows.append(row)
    return rows


def print_status(root):
    rows = status_rows(root)
    for r in rows:
        extra = ""
        if r["state"] == "complete":
            extra = f"  AUROC {r['auroc']:.4f}  epochs {r['epochs']}  {r['hours']:.2f} h  ({r['stop']})"
        print(f"{r['run_id']:<24} {r['state']}{extra}")
    done = sum(r["state"] == "complete" for r in rows)
    print(f"{done} of {len(rows)} complete.")
    return done


def command(model, kind, fold, root, python=None):
    return [
        python or sys.executable, "-m", "train.train_ngafid", "--model", model, "--kind", kind, "--fold", str(fold), "--seed", str(SEED),
        "--batch-size", str(batch_size_for(model)), "--run-id", run_id(model, kind, fold), "--runs-root", str(root),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    if a.status:
        print_status(root)
        return 0
    logs = root / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for m, k, f in table_runs():
        rid = run_id(m, k, f)
        if run_state(root, rid) == "complete":
            print(f"{rid}: complete. Skipped.", flush=True)
            continue
        cmd = command(m, k, f, root)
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
        print_status(root)
        print(f"All runs done. Total {(time.time() - t_all) / 3600:.2f} h this session.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
