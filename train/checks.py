"""G3.4 and the HOLDOUT guard (R14), as functions and as a command: `python -m train.checks`.

What G3.4 checks here (DEC-25): the bookkeeping of the folds.
  Every fold: TRAIN and VAL share no flight; TRAIN + VAL = DEV; no HOLDOUT flight in either; no flight listed twice.
  The four VAL parts of a fold kind are disjoint and together are DEV.
  DEV folds (group = predefined fold): no VAL group is in the TRAIN part, the VAL group is the one the splits file names,
    and the predefined fold 0 (HOLDOUT) is in neither part.
  RANDOM folds split by flight, so groups overlap by design. Only the flight checks run. The overlap is counted and shown.
It does not and cannot check that the predefined folds are disjoint in aircraft. The header has no aircraft ID.
R3.2 (the gap RANDOM minus DEV) is the empirical check.
"""
from __future__ import annotations

import sys

from data import ngafid as ng

KINDS = ("dev", "random")


def assert_no_holdout(ids, store):
    held = sorted(int(i) for i in ids if int(i) in store.holdout)
    if held:
        raise PermissionError(f"{len(held)} HOLDOUT flights in the training data (first: {held[0]}). The HOLDOUT is sealed until P11.1 (R14).")


def check_fold(store, kind, k):
    """Raises AssertionError with every problem found. Returns a small dict when all is well."""
    sp = store.splits
    train, val = ng.fold_split(sp, kind, k)  # raises AssertionError itself if a HOLDOUT flight is in a part
    ts, vs = set(train), set(val)
    dev = {int(i) for i in store.dev}
    hold = {int(i) for i in store.holdout}
    err = []
    if len(ts) != len(train) or len(vs) != len(val):
        err.append("a flight is listed twice in a part")
    if ts & vs:
        err.append(f"{len(ts & vs)} flights are in both TRAIN and VAL")
    if (ts | vs) != dev:
        err.append("TRAIN + VAL is not DEV")
    if (ts | vs) & hold:
        err.append("a HOLDOUT flight is in a part")
    parts = sp[ng.FOLD_KINDS[kind]]
    seen = set()
    for key in sorted(parts):
        p = {int(i) for i in parts[key]}
        if p & seen:
            err.append(f"the VAL parts of the {kind} folds overlap (fold {key})")
        seen |= p
    if seen != dev:
        err.append(f"the VAL parts of the {kind} folds are not DEV")
    info = {"kind": kind, "fold": int(k), "n_train": len(train), "n_val": len(val)}
    tg = {int(store.headers[i].fold) for i in train}
    vg = {int(store.headers[i].fold) for i in val}
    if kind == "dev":
        if tg & vg:
            err.append(f"VAL groups {sorted(tg & vg)} are in the TRAIN part")
        want = {int(sp["dev_fold_to_predefined_fold"][str(k)])}
        if vg != want:
            err.append(f"the VAL groups are {sorted(vg)}, the splits file says {sorted(want)}")
        if 0 in tg | vg:
            err.append("predefined fold 0 (HOLDOUT) is in a part")
        info["train_groups"], info["val_groups"] = sorted(tg), sorted(vg)
    else:
        info["groups_in_both_parts"] = sorted(tg & vg)  # shown, not asserted
    if err:
        raise AssertionError(f"G3.4 {kind} fold {k}: " + "; ".join(err))
    return info


def check_all(store):
    return [check_fold(store, kind, k) for kind in KINDS for k in range(int(store.splits["n_dev_folds"]))]


def main():
    store = ng.NgafidStore()
    try:
        rows = check_all(store)
    except AssertionError as e:
        print("G3.4 FAIL:", e)
        return 1
    for r in rows:
        print("G3.4", r)
    print(f"G3.4 PASS: {len(rows)} folds, bookkeeping only. Aircraft-disjointness of the predefined folds cannot be tested here (no aircraft ID).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
