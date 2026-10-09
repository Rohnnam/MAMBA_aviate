#!/usr/bin/env python
"""P1.9 to P1.13. Make the NGAFID splits. PLAN Table P1-A, row 3 (predefined folds).

Reads    <two-days>/flight_header.csv    (the benchmark subset selected at P1.7)
Writes   data/splits/ngafid_splits.json  (P1.13)
         docs/results/R1.md              (R1.1 and R1.2)

What the script does:
  1. Apply Table P1-A to the header columns. The script supports row 3 only.
     If row 1, row 2, or row 4 applies, it stops (PLAN 5.6, item 1 for row 4).
  2. HOLDOUT = predefined fold 0.
  3. DEV fold k (k = 0..3) = predefined fold k + 1.   The VAL part of DEV fold k is that fold.
  4. RANDOM folds (P1.12): StratifiedKFold over the DEV flights, N_DEV_FOLDS folds, seed SEED_DEV.
     Labels = flight class ID (target_class, 0 = after maintenance).
  5. Check that the parts are disjoint and complete (the G1.3 rule).

The script is deterministic. It does not overwrite a different existing file unless --force is given.

Run from the repository root:

    python scripts/make_splits_ngafid.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]

ID_COL = "Master Index"
FOLD_COL = "fold"
CLASS_COL = "class"
NAME_COL = "label"
BA_COL = "before_after"
LABEL_COL = "target_class"  # flight class ID. 0 = after maintenance.

# Table P1-A: a column counts for a row when its lower-case name contains one of the tokens.
AIRCRAFT_TOKENS = ("aircraft", "tail", "airframe", "registration", "plane", "n_number", "system_id")
EVENT_TOKENS = ("event", "maintenance_id", "mx_id", "work_order")
SPLIT_TOKENS = ("fold", "split")

PAPER_CLASSES = 19  # PLAN R1.1
PAPER_FLIGHTS = 11446  # PLAN R1.1
SCHEMA = "ngafid_splits/1"


def die(msg: str) -> None:
    print(f"STOP: {msg}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------- Table P1-A


def table_p1a(columns) -> tuple[int, list[str]]:
    """Check the rows of Table P1-A in order. Return (first true row, matching columns)."""
    low = {c: str(c).lower() for c in columns}
    for row, tokens in ((1, AIRCRAFT_TOKENS), (2, EVENT_TOKENS), (3, SPLIT_TOKENS)):
        hits = [c for c, name in low.items() if any(t in name for t in tokens)]
        if hits:
            return row, hits
    return 4, []


# --------------------------------------------------------------------------- header checks


def validate_header(df: pd.DataFrame, n_dev_folds: int) -> dict:
    """Stop on any header fact that the later steps assume. Return the class names."""
    need = [ID_COL, FOLD_COL, CLASS_COL, NAME_COL, BA_COL, LABEL_COL]
    missing = [c for c in need if c not in df.columns]
    if missing:
        die(f"header has no column {missing}. Columns: {list(df.columns)}")
    if df[ID_COL].isna().any() or df[ID_COL].duplicated().any():
        die(f"{ID_COL} has null or duplicate values")
    if df[[FOLD_COL, CLASS_COL, LABEL_COL, BA_COL]].isna().any().any():
        die("fold, class, target_class, or before_after has null values")
    folds = sorted(df[FOLD_COL].unique().tolist())
    if folds != list(range(n_dev_folds + 1)):
        die(f"fold values are {folds}. Expected 0..{n_dev_folds} (HOLDOUT plus N_DEV_FOLDS DEV folds)")
    # target_class is the flight class ID: the issue class for a before-flight, 0 for an after-flight.
    expected = np.where(df[BA_COL] == 1, df[CLASS_COL], 0)
    if not (df[LABEL_COL].to_numpy() == expected).all():
        die("target_class is not (class if before_after == 1 else 0)")
    # class and label name must map one to one.
    if (df.groupby(CLASS_COL)[NAME_COL].nunique() != 1).any() or (
        df.groupby(NAME_COL)[CLASS_COL].nunique() != 1
    ).any():
        die("class and label are not one to one")
    names = df.drop_duplicates(CLASS_COL).set_index(CLASS_COL)[NAME_COL]
    return {int(k): str(v) for k, v in sorted(names.items())}


# --------------------------------------------------------------------------- splits


def make_splits(df: pd.DataFrame, seed: int, n_dev_folds: int) -> dict:
    """HOLDOUT = fold 0. DEV fold k = predefined fold k + 1. RANDOM folds: StratifiedKFold over DEV."""
    df = df.sort_values(ID_COL, kind="stable").reset_index(drop=True)
    ids = df[ID_COL].astype("int64")
    holdout = ids[df[FOLD_COL] == 0].tolist()
    dev_df = df[df[FOLD_COL] != 0].reset_index(drop=True)
    dev = dev_df[ID_COL].astype("int64").tolist()
    dev_folds = {
        str(k): dev_df.loc[dev_df[FOLD_COL] == k + 1, ID_COL].astype("int64").tolist()
        for k in range(n_dev_folds)
    }
    skf = StratifiedKFold(n_splits=n_dev_folds, shuffle=True, random_state=seed)
    random_folds = {}
    for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(dev_df)), dev_df[LABEL_COL].to_numpy())):
        random_folds[str(k)] = sorted(dev_df.loc[val_idx, ID_COL].astype("int64").tolist())
    return {"holdout": holdout, "dev": dev, "dev_folds": dev_folds, "random_folds": random_folds}


def verify_splits(splits: dict, all_ids) -> None:
    """The G1.3 rule: HOLDOUT and DEV do not intersect. The folds are pairwise disjoint and complete."""
    holdout, dev = set(splits["holdout"]), set(splits["dev"])
    all_ids = set(int(i) for i in all_ids)
    assert len(holdout) == len(splits["holdout"]) and len(dev) == len(splits["dev"]), "duplicate ids"
    assert not (holdout & dev), "HOLDOUT and DEV intersect"
    assert holdout | dev == all_ids, "HOLDOUT plus DEV is not the full flight set"
    for name in ("dev_folds", "random_folds"):
        parts = [set(v) for v in splits[name].values()]
        assert sum(len(p) for p in parts) == len(dev), f"{name}: parts overlap or lose flights"
        assert set().union(*parts) == dev, f"{name}: parts do not cover DEV"
        assert not (set().union(*parts) & holdout), f"{name}: part intersects HOLDOUT"


# --------------------------------------------------------------------------- output


def counts_table(df: pd.DataFrame, columns: dict[str, set[int]], class_names: dict[int, str]) -> list[str]:
    """Rows = flight class ID (0 = after). Columns = flight sets. Markdown lines."""
    lab = df.set_index(ID_COL)[LABEL_COL]
    names = {0: "after maintenance (no issue)", **class_names}
    head = ["Class", "Name"] + list(columns) + ["Total"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cols = {c: lab.loc[sorted(s)].value_counts() for c, s in columns.items()}
    total = lab.value_counts()
    for k in sorted(names):
        vals = [int(cols[c].get(k, 0)) for c in columns]
        lines.append(f"| {k} | {names[k]} | " + " | ".join(str(v) for v in vals) + f" | {int(total.get(k, 0))} |")
    sums = [int(sum(cols[c])) for c in columns]
    lines.append("| | **All flights** | " + " | ".join(f"**{v}**" for v in sums) + f" | **{len(lab)}** |")
    return lines


def render_r1(df: pd.DataFrame, splits: dict, class_names: dict[int, str], seed: int, header_rel: str) -> str:
    n_cls, n_fl = len(class_names), len(df)
    n_before = int((df[BA_COL] == 1).sum())
    n_after = int((df[BA_COL] == 0).sum())
    ok = (n_cls, n_fl) == (PAPER_CLASSES, PAPER_FLIGHTS)
    dev_cols = {f"DEV{k}": set(v) for k, v in splits["dev_folds"].items()}
    rnd_cols = {f"RANDOM{k}": set(v) for k, v in splits["random_folds"].items()}
    t1 = {"HOLDOUT": set(splits["holdout"]), **dev_cols}
    L = [
        "# R1: benchmark subset and splits",
        "",
        "Generated by `scripts/make_splits_ngafid.py`. Do not edit by hand.",
        f"Source: `{header_rel}`. Group key: predefined (Table P1-A, row 3). Seed: {seed}.",
        "",
        "## R1.1 Benchmark subset",
        "",
        "| Item | Value | PLAN R1.1 reference |",
        "|---|---|---|",
        f"| Issue classes | {n_cls} | {PAPER_CLASSES} |",
        f"| Flights | {n_fl} | {PAPER_FLIGHTS} |",
        f"| Before-maintenance flights | {n_before} | |",
        f"| After-maintenance flights | {n_after} | |",
        f"| Agrees with the reference | {'yes' if ok else 'NO'} | |",
        "",
        "## R1.2 Flights and groups per fold and per class",
        "",
        "Group key: predefined. The group is the predefined fold. The header has no aircraft or",
        "maintenance-event identifier, so no finer group exists. Groups per part: 1 each.",
        "Class 0 = after-maintenance flights. Classes 1 to 19 = before-maintenance flights of that issue class.",
        "",
        "### HOLDOUT and DEV folds (VAL part of each DEV fold)",
        "",
        *counts_table(df, t1, class_names),
        "",
        "### RANDOM folds (VAL part; used for leakage runs only)",
        "",
        *counts_table(df, rnd_cols, class_names),
        "",
        "### Part sizes",
        "",
        "| Part | Flights |",
        "|---|---|",
        f"| HOLDOUT | {len(splits['holdout'])} |",
        f"| DEV | {len(splits['dev'])} |",
    ]
    for k, v in splits["dev_folds"].items():
        L.append(f"| DEV fold {k} VAL / TRAIN | {len(v)} / {len(splits['dev']) - len(v)} |")
    for k, v in splits["random_folds"].items():
        L.append(f"| RANDOM fold {k} VAL / TRAIN | {len(v)} / {len(splits['dev']) - len(v)} |")
    return "\n".join(L) + "\n"


def render_json(obj: dict) -> str:
    """One key per line. Each value on one line. The output is deterministic."""
    items = list(obj.items())
    lines = ["{"]
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        lines.append(f"  {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_recorded_hash(header: Path, checksums: Path, digest: str) -> str:
    """Compare the header hash with data/raw/ngafid.sha256 (P1.2) when that file has the header."""
    if not checksums.exists():
        return "not checked (no checksum file)"
    for line in checksums.read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[1].strip().endswith("2days/flight_header.csv"):
            if parts[0] != digest:
                die(f"{header} differs from the hash in {checksums}")
            return "matches data/raw/ngafid.sha256"
    return "not checked (header not listed in checksum file)"


def build(header: Path, constants: Path, header_rel: str, digest: str) -> tuple[dict, str, pd.DataFrame]:
    gen = yaml.safe_load(constants.read_text())["general"]
    seed, n_dev = int(gen["SEED_DEV"]), int(gen["N_DEV_FOLDS"])
    df = pd.read_csv(header)

    row, cols = table_p1a(df.columns)
    if row != 3:
        die(
            f"Table P1-A row {row} applies (columns {cols}). This script supports row 3 only. "
            "Row 4 is stop-and-ask item 1. Rows 1 and 2 need StratifiedGroupKFold (P1.10, P1.11)."
        )
    if cols != [FOLD_COL]:
        die(f"row 3 matched columns {cols}. Expected exactly ['{FOLD_COL}']")

    class_names = validate_header(df, n_dev)
    splits = make_splits(df, seed, n_dev)
    verify_splits(splits, df[ID_COL])

    out = {
        "schema": SCHEMA,
        "plan_rule": "Table P1-A row 3",
        "group_key": "predefined",
        "source": {
            "header": header_rel,
            "header_sha256": digest,
            "n_flights": int(len(df)),
            "id_column": ID_COL,
            "predefined_fold_column": FOLD_COL,
            "label_column": LABEL_COL,
        },
        "seed": seed,
        "n_dev_folds": n_dev,
        "holdout_predefined_fold": 0,
        "dev_fold_to_predefined_fold": {str(k): k + 1 for k in range(n_dev)},
        "random_folds_rule": f"StratifiedKFold(n_splits={n_dev}, shuffle=True, random_state={seed}) over DEV flights sorted by id; y = {LABEL_COL}",
        "notes": "dev_folds[k] and random_folds[k] list the VAL part of fold k. The TRAIN part is dev minus that list.",
        "class_names": {str(k): v for k, v in class_names.items()},
        "counts": {
            "holdout": len(splits["holdout"]),
            "dev": len(splits["dev"]),
            "dev_folds": {k: len(v) for k, v in splits["dev_folds"].items()},
            "random_folds": {k: len(v) for k, v in splits["random_folds"].items()},
        },
        **splits,
    }
    r1 = render_r1(df, splits, class_names, seed, header_rel)
    return out, r1, df


def write_guarded(path: Path, text: str, force: bool) -> str:
    if path.exists():
        old = path.read_text()
        if old == text:
            return "unchanged"
        if not force:
            die(f"{path} exists and differs from the new output. Nothing written. Use --force only if you intend to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "written"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--header", default=str(ROOT / "data/raw/ngafid/2days/flight_header.csv"))
    ap.add_argument("--constants", default=str(ROOT / "configs/plan_constants.yaml"))
    ap.add_argument("--checksums", default=str(ROOT / "data/raw/ngafid.sha256"))
    ap.add_argument("--out", default=str(ROOT / "data/splits/ngafid_splits.json"))
    ap.add_argument("--results", default=str(ROOT / "docs/results/R1.md"))
    ap.add_argument("--force", action="store_true", help="replace existing outputs that differ")
    a = ap.parse_args()

    header = Path(a.header)
    if not header.exists():
        die(f"{header} not found")
    digest = sha256_of(header)
    print(f"header {header}  sha256 {digest[:16]}...  {check_recorded_hash(header, Path(a.checksums), digest)}")

    # data/raw/ngafid is a symlink. Record the repository path, not the link target.
    try:
        header_rel = str(header.absolute().relative_to(ROOT))
    except ValueError:
        header_rel = str(header)

    out, r1, df = build(header, Path(a.constants), header_rel, digest)
    s1 = write_guarded(Path(a.out), render_json(out), a.force)
    s2 = write_guarded(Path(a.results), r1, a.force)

    c = out["counts"]
    print(f"group key: {out['group_key']}   flights: {out['source']['n_flights']}   classes: {len(out['class_names'])}")
    print(f"HOLDOUT {c['holdout']}   DEV {c['dev']}")
    print(f"DEV folds (VAL sizes)    {list(c['dev_folds'].values())}")
    print(f"RANDOM folds (VAL sizes) {list(c['random_folds'].values())}")
    print(f"{a.out}: {s1}")
    print(f"{a.results}: {s2}")


if __name__ == "__main__":
    main()
