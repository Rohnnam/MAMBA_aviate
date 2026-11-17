"""P8.9 (the suite of Table P8-B). Which planted condition each instance is, and how a dataset of the fold is made for it. DEC-62. NumPy only.

    python -m audit.p8_suite --check     # CPU only, no model. Builds the context from the real data and checks every instance on 8 before- and 8 after-flights.

Instances (the 7 runs of P8.9; F8 is the F* fold-0 seed-0 run and is not trained again):
    F5a, F5b, F5c   OAT + k * sigma_OAT on before-flights, k = F5_OAT_SIGMAS = 0.5, 1.0, 2.0                      expected if reliant: CONTEXT-DRIVEN
    F6              before-flights shorter than the median duration and after-flights longer than it are removed    expected if reliant: CONTEXT-DRIVEN
    F7a, F7b, F7c   linear drift 0 -> F7_SIGMA * sigma_ch over the flight on one channel of F7_CHANNELS, before-flights  expected if reliant: VALIDATED
                    a, b, c are the channels in the order of F7_CHANNELS (E1 CHT1, E1 OilT, volt1)
Every condition is applied to the TRAIN part of DEV fold 0 and to the VAL "with" set (the VAL part of DEV fold 0 with the same condition). The planting
functions are those of audit.p8_plant (DEC-59 (i)); this module only says which one with which number, and checks the result.

The context (`load_context`) holds what the planting needs: sigma_OAT and sigma_ch = the all-DEV standard deviations of the stats file, std_fold = the
TRAIN statistics of the fold (the input is z-scored with them), the median duration of the TRAIN flights of the fold (F6), the duration and the label of every flight.
"""
from __future__ import annotations

import functools

import numpy as np

from audit import p8_constants as pc
from audit.p8_plant import TransformedDataset, keep_f6, plant_drift, plant_oat, shift_norm

DEC = "DEC-62"
FOLD = 0
SEED = 0
ORDER = ("F5a", "F5b", "F5c", "F6", "F7a", "F7b", "F7c")  # the order of the runs
EXPECTED = {"f5": "CONTEXT-DRIVEN", "f6": "CONTEXT-DRIVEN", "f7": "VALIDATED"}
SMOKE_TRAIN, SMOKE_VAL = 64, 64
TOL = 1e-5  # float32 rounding of the planted shift


def specs(c=None):
    """{id: spec} for the 7 instances. spec: id, kind, expected, and k (F5) or channel and sigma (F7)."""
    c = c or pc.constants()
    out = {}
    for name, k in zip("abc", c["F5_OAT_SIGMAS"]):
        out[f"F5{name}"] = {"id": f"F5{name}", "kind": "f5", "k": float(k), "expected": EXPECTED["f5"]}
    out["F6"] = {"id": "F6", "kind": "f6", "expected": EXPECTED["f6"]}
    for name, ch in zip("abc", c["F7_CHANNELS"]):
        out[f"F7{name}"] = {"id": f"F7{name}", "kind": "f7", "channel": str(ch), "sigma": float(c["F7_SIGMA"]), "expected": EXPECTED["f7"]}
    if tuple(out) != ORDER:
        raise ValueError(f"the instances are {tuple(out)}, expected {ORDER}")
    return out


def spec_of(instance, c=None):
    s = specs(c)
    if instance not in s:
        raise KeyError(f"unknown instance {instance!r}. Known: {list(s)}")
    return s[instance]


# ------------------------------------------------------------------------------------------------ context
def make_context(train, val, channels, sigma_dev, std_fold, duration_of, label_of, sigma_duration, fold=FOLD):
    """The context from plain values (the tests use it with made-up flights).

    train, val: datasets of the fold (objects with .ids and .item(mi)); channels: channel names; sigma_dev, std_fold: per-channel arrays (all-DEV std of the
    stats file, TRAIN std of the fold); duration_of: {master index: duration in rows}; label_of(mi) -> 1 before, 0 after; sigma_duration: the DEV std of the durations.
    """
    channels = list(channels)
    sigma_dev = np.asarray(sigma_dev, dtype=np.float64)
    std_fold = np.asarray(std_fold, dtype=np.float64)
    if sigma_dev.shape != (len(channels),) or std_fold.shape != (len(channels),):
        raise ValueError("sigma_dev and std_fold need one value per channel")
    c = pc.constants()
    need = ["OAT"] + [str(x) for x in c["F7_CHANNELS"]]
    missing = [n for n in need if n not in channels]
    if missing:
        raise KeyError(f"channels {missing} are not in the channel file (names: {channels})")
    cols = {n: channels.index(n) for n in need}
    ids_train = [int(i) for i in train.ids]
    median = float(np.median([duration_of[i] for i in ids_train]))
    return {
        "fold": int(fold), "train": train, "val": val, "channels": channels, "cols": cols, "sigma_dev": sigma_dev, "std_fold": std_fold,
        "duration_of": duration_of, "label_of": label_of, "median_duration": median, "sigma_duration": float(sigma_duration),
        "sigma_oat": float(sigma_dev[cols["OAT"]]),
    }


def load_context(store, root, fold=FOLD, table_dir="runs/P8_cache"):
    """The context from the repository: all-DEV stats, the fold, the flight table of P8.4. The laptop only (needs data/)."""
    from audit import p8_flights as pf
    from audit import p8_prep as pp
    from data import ngafid as ng
    from data import stats as st
    from data.datasets import fold_datasets

    ids = sorted(int(i) for i in store.dev)
    s = st.read_stats(ng.STATS_DIR / "ngafid_alldev.json")
    if s["channels"] != store.channels:
        raise ValueError("the all-DEV statistics file has other channels than the channel file")
    if s["train_flight_ids"] != ids:
        raise ValueError("the all-DEV statistics file does not list exactly the DEV flights")
    tr, va = fold_datasets(store, "dev", fold)
    table = pp.load_table(root, table_dir)
    if table["ids"].tolist() != ids:
        raise ValueError("the flight table does not hold exactly the DEV flights. Run: python -m audit.p8_prep table")
    oat = store.channels.index("OAT")
    sig = pf.sigmas(table["duration"], float(np.asarray(s["std"], dtype=np.float64)[oat]))
    duration_of = {int(i): float(d) for i, d in zip(table["ids"], table["duration"])}
    return make_context(tr, va, store.channels, s["std"], tr.std, duration_of, lambda mi: int(store.meta(mi).before_after), sig["sigma_duration"], fold)


# ------------------------------------------------------------------------------------------------ the instance as datasets
def kept_ids(spec, ids, ctx):
    """The ids that stay. F5 and F7 keep all; F6 removes before-flights shorter than the median and after-flights longer than it."""
    ids = [int(i) for i in ids]
    if spec["kind"] != "f6":
        return ids
    y = np.array([ctx["label_of"](i) for i in ids], dtype=np.int64)
    d = np.array([ctx["duration_of"][i] for i in ids], dtype=np.float64)
    keep = keep_f6(y, d, ctx["median_duration"])
    return [i for i, k in zip(ids, keep) if k]


def transform_fn(spec, ctx):
    """The function item -> planted item (None for F6, which only removes flights). Picklable."""
    cols = ctx["cols"]
    if spec["kind"] == "f5":
        col = cols["OAT"]
        return functools.partial(plant_oat, k=float(spec["k"]), sigma_oat_dev=float(ctx["sigma_oat"]), std_fold_oat=float(ctx["std_fold"][col]), oat_col=int(col))
    if spec["kind"] == "f7":
        col = cols[spec["channel"]]
        return functools.partial(plant_drift, f7_sigma=float(spec["sigma"]), sigma_dev=float(ctx["sigma_dev"][col]), std_fold=float(ctx["std_fold"][col]), col=int(col))
    if spec["kind"] == "f6":
        return None
    raise KeyError(spec["kind"])


def datasets_for(spec, ctx, limit_train=None, limit_val=None):
    """(TRAIN dataset, VAL "with" dataset) of the instance. limit_*: keep the first n of the kept flights (the smoke run)."""
    ids_tr = kept_ids(spec, ctx["train"].ids, ctx)
    ids_va = kept_ids(spec, ctx["val"].ids, ctx)
    if limit_train is not None:
        ids_tr = ids_tr[: int(limit_train)]
    if limit_val is not None:
        ids_va = ids_va[: int(limit_val)]
    fn = transform_fn(spec, ctx)
    return TransformedDataset(ctx["train"], fn, ids_tr), TransformedDataset(ctx["val"], fn, ids_va)


def describe(spec, ctx):
    """What goes into config.yaml: the numbers the planting used."""
    out = {"id": spec["id"], "kind": spec["kind"], "expected_if_reliant": spec["expected"]}
    cols = ctx["cols"]
    if spec["kind"] == "f5":
        col = cols["OAT"]
        out.update(k=float(spec["k"]), channel="OAT", channel_id=int(col), sigma_oat_dev=float(ctx["sigma_oat"]), std_fold=float(ctx["std_fold"][col]),
                   shift_raw=float(spec["k"]) * float(ctx["sigma_oat"]), shift_z=shift_norm(spec["k"], ctx["sigma_oat"], ctx["std_fold"][col]))
    elif spec["kind"] == "f7":
        col = cols[spec["channel"]]
        out.update(channel=spec["channel"], channel_id=int(col), f7_sigma=float(spec["sigma"]), sigma_dev=float(ctx["sigma_dev"][col]), std_fold=float(ctx["std_fold"][col]),
                   end_shift_raw=float(spec["sigma"]) * float(ctx["sigma_dev"][col]), end_shift_z=shift_norm(spec["sigma"], ctx["sigma_dev"][col], ctx["std_fold"][col]))
    else:
        out.update(median_duration=float(ctx["median_duration"]), median_of="TRAIN flights of the fold, before and after together")
    return out


def counts(spec, ctx):
    """Flights before and after the planting, by part and label."""
    out = {}
    for part in ("train", "val"):
        ids = [int(i) for i in ctx[part].ids]
        kept = kept_ids(spec, ids, ctx)
        yb = lambda l: int(sum(ctx["label_of"](i) for i in l))  # noqa: E731
        out[part] = {"n": len(ids), "n_kept": len(kept), "n_removed": len(ids) - len(kept), "before_kept": yb(kept), "after_kept": len(kept) - yb(kept),
                     "before_removed": yb(ids) - yb(kept)}
    return out


# ------------------------------------------------------------------------------------------------ checks
def _first_observed(miss_col):
    ok = ~np.asarray(miss_col, dtype=bool)
    return int(np.argmax(ok)) if ok.any() else None


def _expected_delta(spec, a, ctx):
    """The change in x that the instance must make to the item `a` (a before-flight): array (T, C), written from the formula, not by the planting function."""
    t, n_ch = a["x"].shape
    d = np.zeros((t, n_ch), dtype=np.float64)
    cols = ctx["cols"]
    if spec["kind"] == "f5":
        col = cols["OAT"]
        f = _first_observed(a["miss"][:, col])
        if f is not None:
            d[f:, col] = float(spec["k"]) * ctx["sigma_oat"] / ctx["std_fold"][col]
    elif spec["kind"] == "f7":
        col = cols[spec["channel"]]
        f = _first_observed(a["miss"][:, col])
        if f is not None and t > 1:
            d[f:, col] = float(spec["sigma"]) * ctx["sigma_dev"][col] / ctx["std_fold"][col] * (np.arange(t, dtype=np.float64) / (t - 1))[f:]
    return d


def pick_flights(ids, label_of, n=8):
    """Up to n before-flights and n after-flights, evenly spread over the ids (in the order given)."""
    out = {1: [], 0: []}
    for i in ids:
        out[int(label_of(i))].append(int(i))
    pick = lambda l: [l[int(j * len(l) / n)] for j in range(n)] if len(l) > n else list(l)  # noqa: E731
    return pick(out[1]), pick(out[0])


def verify_plant(spec, ctx, base, wrapped, n=8, limit=None):
    """The wrapped dataset is the base dataset with the instance applied and nothing else. AssertionError otherwise. Returns the number of flights compared.

    limit: the number of flights that the smoke run keeps (the first `limit` of the kept flights); None for the real runs.

    F5, F7: after-flights equal to the base in every array; before-flights differ from the base in x of the planted channel by the expected amount and nowhere
    else (x of other channels, miss, phase, labels equal); at least one before-flight with an observed value shows a change. F6: the ids are the kept ids of the
    base ids and the items are equal to the base items.
    """
    want = kept_ids(spec, base.ids, ctx)
    if limit is not None:
        want = want[: int(limit)]
    if [int(i) for i in wrapped.ids] != want:
        raise AssertionError(f"the flights of the dataset are not the kept flights ({len(wrapped.ids)} against {len(want)})")
    if not want:
        raise AssertionError("no flight is left")
    before, after = pick_flights(wrapped.ids, ctx["label_of"], n)
    if spec["kind"] != "f6" and not before:
        raise AssertionError("no before-flight to compare")
    changed = False
    for mi in before + after:
        a, b = base.item(mi), wrapped.item(mi)
        if set(a) != set(b):
            raise AssertionError(f"flight {mi}: the keys differ")
        for k in ("y_binary", "y_class", "master_index", "fold"):
            if int(a[k]) != int(b[k]):
                raise AssertionError(f"flight {mi}: {k} changed")
        if a["x"].shape != b["x"].shape or not np.array_equal(a["miss"], b["miss"]) or not np.array_equal(a["phase"], b["phase"]):
            raise AssertionError(f"flight {mi}: the shape, the mask or the phase changed")
        exp = _expected_delta(spec, a, ctx) if int(a["y_binary"]) == 1 else np.zeros(a["x"].shape)
        got = b["x"].astype(np.float64) - a["x"].astype(np.float64)
        if not np.allclose(got, exp, atol=TOL, rtol=0.0):
            bad = np.argwhere(~np.isclose(got, exp, atol=TOL, rtol=0.0))[0]
            raise AssertionError(f"flight {mi} (label {int(a['y_binary'])}): x changed by {got[tuple(bad)]:.6g} at row {bad[0]}, channel {bad[1]}; expected {exp[tuple(bad)]:.6g}")
        changed = changed or bool(np.abs(exp).max() > 0)
    if spec["kind"] != "f6" and not changed:
        raise AssertionError("no before-flight in the sample has an observed value on the planted channel: nothing was checked")
    if spec["kind"] == "f6":
        ids = [int(i) for i in wrapped.ids]
        y = np.array([ctx["label_of"](i) for i in ids])
        d = np.array([ctx["duration_of"][i] for i in ids])
        m = ctx["median_duration"]
        if bool(((y == 1) & (d < m)).any()) or bool(((y == 0) & (d > m)).any()):
            raise AssertionError("a flight that F6 removes is still in the dataset")
    return len(before) + len(after)


def main(argv=None):
    import argparse

    from data import ngafid as ng
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="build the context from the real data and verify every instance (CPU, no model)")
    ap.add_argument("--root", default=str(REPO_ROOT))
    a = ap.parse_args(argv)
    if not a.check:
        ap.error("only --check is defined")
    store = ng.NgafidStore()
    ctx = load_context(store, a.root)
    print(f"context: fold {ctx['fold']}, {len(ctx['train'].ids)} TRAIN flights, {len(ctx['val'].ids)} VAL flights, sigma_OAT {ctx['sigma_oat']:.4f}, "
          f"sigma_duration {ctx['sigma_duration']:.1f}, median duration of the TRAIN flights {ctx['median_duration']:.1f}")
    for name, sp in specs().items():
        tr, va = datasets_for(sp, ctx)
        n_tr = verify_plant(sp, ctx, ctx["train"], tr)
        n_va = verify_plant(sp, ctx, ctx["val"], va)
        d = describe(sp, ctx)
        cn = counts(sp, ctx)
        extra = (f"k {d['k']}, shift {d['shift_raw']:.3f} raw = {d['shift_z']:.3f} z" if sp["kind"] == "f5" else
                 f"{d['channel']} (column {d['channel_id']}), end shift {d['end_shift_raw']:.4g} raw = {d['end_shift_z']:.3f} z" if sp["kind"] == "f7" else
                 f"median {d['median_duration']:.1f}; TRAIN removed {cn['train']['n_removed']} of {cn['train']['n']}, VAL removed {cn['val']['n_removed']} of {cn['val']['n']}")
        print(f"{name}: {extra}; TRAIN {len(tr)} flights ({cn['train']['before_kept']} before), VAL {len(va)} flights ({cn['val']['before_kept']} before); "
              f"checked {n_tr} TRAIN and {n_va} VAL flights: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
