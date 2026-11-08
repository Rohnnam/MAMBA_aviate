"""P5. Live progress of the grid runs. Read-only. The log of a run is empty until the run ends, so this reads the checkpoint (runs/<id>/last.pt).

    python scripts/p5_progress.py            # the run that is training now (the newest last.pt), and a line for every other P5 grid run
    python scripts/p5_progress.py --run A3x_d64_w64_m1_lr1e-3_dev0_s0
    python scripts/p5_progress.py --stage 4  # also: how many runs of that stage are complete (the ablation has 12, one of them is the stage 3 run)

It prints: epoch of MAX_EPOCHS, best validation AUROC, the patience counter, the last five AUROC values, minutes per epoch, and the latest finish time
(the run can end earlier by early stop). Nothing is written.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_EPOCHS = 30  # configs/plan_constants.yaml MAX_EPOCHS; checked against the file below when the repo code can be imported
PATIENCE = 5


def load_state(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)["state"]


def constants():
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from models.registry import load_constants

        t = load_constants()["training"]
        return int(t["MAX_EPOCHS"]), int(t["EARLY_STOP_PATIENCE"])
    except Exception:  # the script must work even if the repo code does not import
        return MAX_EPOCHS, PATIENCE


def describe(rid, state, max_epochs, patience, now=None, finished=False):
    """Lines of text for one run. state: the 'state' dict of last.pt."""
    h = state["history"]
    last = h[-5:]
    sec = sum(x["seconds"] for x in last) / len(last) if last else float("nan")
    left = max(max_epochs - state["epoch"], 0)
    eta = (now or time.time()) + left * sec
    lines = [rid,
             f"  epoch {state['epoch']}/{max_epochs}  best {state['best_auroc']:.4f} (epoch {state['best_epoch']})  no-improve {state['bad']}/{patience}",
             f"  last val_auroc: {[round(x['val_auroc'], 3) for x in last]}"]
    if finished:
        lines.append(f"  finished at epoch {state['epoch']} ({sec / 60:.1f} min per epoch)")
    elif left:
        lines.append(f"  {sec / 60:.1f} min per epoch; latest finish {time.strftime('%d %b %H:%M', time.localtime(eta))} (earlier if early stop)")
    return lines


def stage_line(stage, root):
    """'stage 4: 5 of 12 runs complete' (read-only; needs the repo code and the selection files of the earlier stages)."""
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from train.run_p5 import run_id, run_state, stage_runs

        runs = stage_runs(stage)
        done = sum(run_state(root, run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])) == "complete" for r in runs)
        return f"stage {stage}: {done} of {len(runs)} runs complete ({100 * done // len(runs)} %)\n"
    except Exception as e:  # the live view must still work
        return f"stage {stage}: not counted ({type(e).__name__}: {e})\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=None)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--stage", default=None)
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    max_epochs, patience = constants()
    files = sorted({f for pat in ("A1x_*_dev[0-9]_s0", "A2x_*_dev[0-9]_s0", "A3x_*_dev[0-9]_s0") for f in glob.glob(str(root / pat / "last.pt"))}, key=os.path.getmtime)
    if a.stage:
        print(stage_line(a.stage, root))
    if a.run:
        f = root / a.run / "last.pt"
        if not f.is_file():
            print(f"no checkpoint yet: {f}")
            return 1
        files = [str(f)]
    if not files:
        print("no P5 grid run has a checkpoint yet")
        return 1
    newest = files[-1]
    rid = Path(newest).parent.name
    done = (Path(newest).parent / "metrics.json").exists()
    print("last finished run:" if done else "training now:")
    print("\n".join(describe(rid, load_state(newest), max_epochs, patience, finished=done)))
    others = [f for f in files[:-1]] if not a.run else []
    if others:
        print("\nother P5 grid runs:")
        for f in others:
            st = load_state(f)
            print(f"  {Path(f).parent.name:<44} epoch {st['epoch']:>2}  best {st['best_auroc']:.4f}  {'complete' if (Path(f).parent / 'metrics.json').exists() else 'partial'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
