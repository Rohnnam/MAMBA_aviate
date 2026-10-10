#!/usr/bin/env python
"""P1.16 and P1.17. Select the N-CMAPSS VAL units and write the N-CMAPSS splits.

P1.16  Select VAL units: 2 dev units, seed 0. Use 1 unit if the subset has fewer than 6 dev units.
P1.17  Write N-CMAPSS TRAIN, VAL, and EVAL units to data/splits/ncmapss_splits.json.

Reads   docs/table_p1b.json        (P1.15: the primary subset)
        docs/inspect_ncmapss.json  (P1.6: the units of that subset)
        configs/plan_constants.yaml (SEED_DEV)
Writes  data/splits/ncmapss_splits.json
Then    "decide" appends the decision record (PLAN 5.5) to docs/decisions.md.

The script reads no HDF5 file. It uses unit IDs only. EVAL units = the units of the official test file (PLAN: EVAL units
are used for evaluation only, R15). They play no part in the choice of the VAL units.

How the VAL units are selected (the PLAN says "seed 0" and nothing more):
  1. Sort the dev unit IDs.
  2. Draw one number for each dev unit: numpy.random.default_rng(SEED_DEV).random(n_dev).
  3. VAL = the n_val units with the smallest numbers. TRAIN = the other dev units.
The raw uniform numbers of the PCG64 generator are used on purpose. Their stream does not depend on the numpy version
as much as the algorithm of Generator.choice does. The selected units are in the JSON, and the JSON is locked.

The script is deterministic. It does not overwrite a different existing file unless --force is given.

Run from the repository root:

    python scripts/make_splits_ncmapss.py run
    python scripts/make_splits_ncmapss.py decide --commit <hash of the commit that holds this script and the splits file>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "ncmapss_splits/1"
N_VAL = 2  # PLAN P1.16
MIN_DEV_UNITS_FOR_N_VAL = 6  # PLAN P1.16: fewer dev units than this -> 1 VAL unit


def die(msg: str) -> None:
    print(f"STOP: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_dev(path=ROOT / "configs" / "plan_constants.yaml") -> int:
    return int(yaml.safe_load(Path(path).read_text())["general"]["SEED_DEV"])


def n_val_for(n_dev: int) -> int:
    if n_dev < 2:
        die(f"the subset has {n_dev} dev unit. TRAIN and VAL need at least 2")
    return N_VAL if n_dev >= MIN_DEV_UNITS_FOR_N_VAL else 1


def select_val(dev_units, seed: int):
    """(val units, train units), both sorted. See the docstring for the method."""
    dev = sorted(int(u) for u in dev_units)
    if len(set(dev)) != len(dev):
        die(f"dev unit IDs are not unique: {dev}")
    n_val = n_val_for(len(dev))
    draw = np.random.default_rng(seed).random(len(dev))
    order = np.argsort(draw, kind="stable")
    val = sorted(dev[i] for i in order[:n_val])
    train = [u for u in dev if u not in val]
    return val, train


def check_split(dev, train, val, eval_):
    """The disjoint and complete rules (compare G1.3 for NGAFID)."""
    if set(train) & set(val) or set(train) & set(eval_) or set(val) & set(eval_):
        die("TRAIN, VAL, and EVAL units are not pairwise disjoint")
    if sorted(set(train) | set(val)) != sorted(dev):
        die("TRAIN and VAL together are not the dev units")
    if not set(val) <= set(dev) or not val:
        die("VAL units are not a non-empty part of the dev units")
    if not eval_:
        die("there are no EVAL units")
    if len(val) != n_val_for(len(dev)):
        die(f"{len(val)} VAL units for {len(dev)} dev units. The rule gives {n_val_for(len(dev))}")


def build(table, p16, seed, table_path, inspect_path):
    sel = table["selected"]
    entry = next((s for s in p16["subsets"] if s["subset"] == sel), None)
    if entry is None:
        die(f"{sel} is not in the P1.6 JSON")
    if "error" in entry:
        die(f"{sel} has an error entry in the P1.6 JSON")
    dev, eval_ = sorted(entry["dev_units"]), sorted(entry["test_units"])
    val, train = select_val(dev, seed)
    check_split(dev, train, val, eval_)
    part = {**{u: "train" for u in train}, **{u: "val" for u in val}, **{u: "eval" for u in eval_}}
    units = [{"unit": u["unit"], "part": part[u["unit"]], "fc_values": u["fc_values"], "n_cycles": u["n_cycles"]}
             for u in sorted(entry["units"], key=lambda u: (u["split"] != "dev", u["unit"]))]  # fmt: skip
    return {
        "schema": SCHEMA,
        "tasks": ["P1.16", "P1.17"],
        "subset": sel,
        "file": entry["file"],
        "sha256": entry["sha256"],
        "source": {
            "table_p1b_json": Path(table_path).name, "table_p1b_json_sha256": sha256_of(table_path),
            "inspect_json": Path(inspect_path).name, "inspect_json_sha256": sha256_of(inspect_path),
        },  # fmt: skip
        "selection": {
            "rule": f"PLAN P1.16: {N_VAL} dev units, seed 0. 1 unit if the subset has fewer than {MIN_DEV_UNITS_FOR_N_VAL} dev units",
            "seed": seed,
            "method": "sorted dev unit IDs; one number each from numpy.random.default_rng(seed).random(n_dev); VAL = the n_val smallest",
            "numpy": np.__version__,
            "n_dev_units": len(dev),
            "n_val": len(val),
        },
        "dev_units": dev,
        "train_units": train,
        "val_units": val,
        "eval_units": eval_,
        "units": units,
    }


def run(argv):
    ap = argparse.ArgumentParser(prog="make_splits_ncmapss.py run")
    ap.add_argument("--table", default=str(ROOT / "docs" / "table_p1b.json"))
    ap.add_argument("--inspect", default=str(ROOT / "docs" / "inspect_ncmapss.json"))
    ap.add_argument("--constants", default=str(ROOT / "configs" / "plan_constants.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "splits" / "ncmapss_splits.json"))
    ap.add_argument("--force", action="store_true", help="overwrite a different existing file")
    args = ap.parse_args(argv)
    table = json.loads(Path(args.table).read_text())
    p16 = json.loads(Path(args.inspect).read_text())
    out = build(table, p16, seed_dev(args.constants), args.table, args.inspect)
    text = json.dumps(out, indent=1, allow_nan=False) + "\n"
    p = Path(args.out)
    if p.exists() and p.read_text() != text and not args.force:
        die(f"{p} exists and differs. It was not changed. Use --force to overwrite")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    print(f"{out['subset']}: dev units {out['dev_units']}")
    print(f"  TRAIN {out['train_units']}")
    print(f"  VAL   {out['val_units']}   ({out['selection']['n_val']} of {out['selection']['n_dev_units']} dev units, seed {out['selection']['seed']})")
    print(f"  EVAL  {out['eval_units']}")
    print(f"wrote {p}")
    return 0


# ---------------------------------------------------------------------------------------------- the decision record


def fc_of(units, part):
    return sorted({v for u in units if u["part"] == part for v in u["fc_values"]})


def decision_text(splits, number, commit):
    s = splits["selection"]
    why = (f"The subset has {s['n_dev_units']} dev units, so the rule gives {s['n_val']} VAL units."
           if s["n_dev_units"] >= MIN_DEV_UNITS_FOR_N_VAL else
           f"The subset has {s['n_dev_units']} dev units, fewer than {MIN_DEV_UNITS_FOR_N_VAL}, so the rule gives 1 VAL unit.")  # fmt: skip
    u = splits["units"]
    return (
        f"\n## DEC-{number:02d}\n"
        f"Phase/task: P1.16\n"
        f"Rule: P1.16 (VAL units: {N_VAL} dev units, seed {s['seed']}; 1 unit if fewer than {MIN_DEV_UNITS_FOR_N_VAL} dev units)\n"
        f"Inputs: Primary subset {splits['subset']} (DEC for P1.15). Dev units {splits['dev_units']}. {why} "
        f"Method: sort the dev units. Draw one number for each unit with numpy.random.default_rng({s['seed']}).random({s['n_dev_units']}). "
        f"VAL = the {s['n_val']} smallest. numpy {s['numpy']}.\n"
        f"Result: VAL units {splits['val_units']}. TRAIN units {splits['train_units']}. EVAL units {splits['eval_units']} (the official test units). "
        f"Written to `data/splits/ncmapss_splits.json` (P1.17).\n"
        f"Notes: The Fc values are TRAIN {fc_of(u, 'train')}, VAL {fc_of(u, 'val')}, EVAL {fc_of(u, 'eval')}. "
        f"The VAL choice does not use the EVAL units.\n"
        f"Script: `scripts/make_splits_ncmapss.py` (commit: {commit}).\n"
    )


def decide(argv):
    ap = argparse.ArgumentParser(prog="make_splits_ncmapss.py decide")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--splits", default=str(ROOT / "data" / "splits" / "ncmapss_splits.json"))
    ap.add_argument("--decisions", default=str(ROOT / "docs" / "decisions.md"))
    args = ap.parse_args(argv)
    splits = json.loads(Path(args.splits).read_text())
    text = Path(args.decisions).read_text(encoding="utf-8")
    if "Phase/task: P1.16" in text:
        die("docs/decisions.md already has a record for P1.16")
    nums = [int(x) for x in re.findall(r"^## DEC-(\d+)", text, re.M)]
    number = max(nums, default=0) + 1
    with open(args.decisions, "a", encoding="utf-8") as f:
        f.write(decision_text(splits, number, args.commit))
    print(f"DEC-{number:02d}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "decide"):
        die("usage: make_splits_ncmapss.py run [...] | make_splits_ncmapss.py decide --commit <hash>")
    return {"run": run, "decide": decide}[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
