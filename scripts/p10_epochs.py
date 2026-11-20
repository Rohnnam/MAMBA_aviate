#!/usr/bin/env python
"""P10.2. The epoch count of the two final fits (PLAN P10.2; DEC-74 (b)).

PLAN P10.2: epoch count = round(median best epoch of the F* DEV-fold runs, seed 0). No early stop.

    python scripts/p10_epochs.py            print the four best epochs, the median and the count. Writes nothing.
    python scripts/p10_epochs.py --write    write docs/results/P10_epochs.json. It is written once: a file that exists must equal the new one, else stop (R7).
    python scripts/p10_epochs.py --check    the file equals what the four metrics.json files give now. Writes nothing.

Rule (DEC-74 (b)): the runs are the four DEV-fold runs of F* with seed 0, named by configs/model_fstar.yaml (model and learning rate):
<model>_lr<lr tag>_dev<k>_s0 for k = 0 to 3. The median is the usual one (for four values: the mean of the two middle values).
The count is the median rounded half up (21.5 gives 22). This is not Python's round(), which goes to the nearest even number.
Only `best_epoch` of each metrics.json is used, and the seed and the run name of the file as checks. No metric of any run is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = "docs/results/P10_epochs.json"
FSTAR_YAML = "configs/model_fstar.yaml"
SCHEMA = "p10_epochs/1"
FOLDS = (0, 1, 2, 3)
SEED = 0
RULE = "median of the best epochs of the four F* DEV-fold runs, seed 0 (mean of the two middle values), rounded half up"


class Stop(Exception):
    pass


def lr_tag(lr):
    """The learning-rate part of a run id. The same function as in train/run_p5.py (0.001 gives 1e-3)."""
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e")


def run_ids(fstar):
    return [f"{fstar['model']}_lr{lr_tag(fstar['lr'])}_dev{k}_s{SEED}" for k in FOLDS]


def median_half_up(values):
    """(median as a Fraction, the median rounded half up as an int)."""
    v = sorted(int(x) for x in values)
    if not v:
        raise Stop("no values")
    n = len(v)
    med = Fraction(v[n // 2]) if n % 2 else Fraction(v[n // 2 - 1] + v[n // 2], 2)
    return med, int(math.floor(med + Fraction(1, 2)))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_run(root, rid):
    f = Path(root) / "runs" / rid / "metrics.json"
    if not f.is_file():
        raise Stop(f"{f} is missing. The four F* DEV-fold runs of seed 0 must be complete.")
    m = json.loads(f.read_text(encoding="utf-8"))
    be, er = m.get("best_epoch"), m.get("epochs_run")
    if isinstance(be, bool) or not isinstance(be, int) or be < 1:
        raise Stop(f"{f}: best_epoch is {be!r}, expected a whole number of 1 or more.")
    if isinstance(er, bool) or not isinstance(er, int) or er < be:
        raise Stop(f"{f}: epochs_run is {er!r} and best_epoch is {be}; epochs_run must be a whole number not below best_epoch.")
    if (m.get("fit_config") or {}).get("seed") != SEED:
        raise Stop(f"{f}: the seed is {(m.get('fit_config') or {}).get('seed')!r}, expected {SEED}.")
    if m.get("run_dir") != rid:
        raise Stop(f"{f}: run_dir is {m.get('run_dir')!r}, expected {rid!r}.")
    return {"run_id": rid, "best_epoch": be, "epochs_run": er, "stop_reason": m.get("stop_reason"), "metrics_sha256": sha256_file(f)}


def compute(root=None):
    root = Path(root or ROOT)
    cfg = root / FSTAR_YAML
    if not cfg.is_file():
        raise Stop(f"{cfg} is missing.")
    fstar = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    runs = [read_run(root, rid) for rid in run_ids(fstar)]
    best = [r["best_epoch"] for r in runs]
    med, count = median_half_up(best)
    return {
        "schema": SCHEMA, "plan": "P10.2", "decision": "DEC-74 (b)", "rule": RULE, "seed": SEED,
        "fstar_config": FSTAR_YAML, "fstar_config_sha256": sha256_file(cfg),
        "runs": runs, "best_epochs": best, "median": float(med), "epochs": count,
    }


def write_once(root, rec):
    path = Path(root) / OUT
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != rec:
            raise Stop(f"{path} exists and differs from what the four runs give now. It is written once and not changed (R7). Send me both.")
        return "same"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return "written"


def show(rec):
    print("F* DEV-fold runs, seed 0:")
    for r in rec["runs"]:
        print(f"  {r['run_id']:<32} best epoch {r['best_epoch']:>3}   epochs run {r['epochs_run']:>3}   ({r['stop_reason']})")
    print(f"best epochs {rec['best_epochs']}  median {rec['median']:g}  ->  epoch count {rec['epochs']} (rounded half up)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=None, help="repository root (tests only)")
    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else ROOT
    try:
        rec = compute(root)
        show(rec)
        if a.write:
            print(f"{OUT}: {write_once(root, rec)}.")
        elif a.check:
            path = root / OUT
            if not path.is_file():
                raise Stop(f"{path} is missing.")
            if json.loads(path.read_text(encoding="utf-8")) != rec:
                raise Stop(f"{path} differs from what the four runs give now.")
            print(f"{OUT}: equal to what the four runs give now.")
    except Stop as e:
        print(f"STOP: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
