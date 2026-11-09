#!/usr/bin/env python
"""P6.7 (DEC-50 b). The 6 W summaries of every cycle of the model file, from the raw rows of the N-CMAPSS file.

The model file cannot give them: its W is a 10-to-1 block mean, so a maximum would differ. This script reads the raw rows of
W and A only (W_dev, A_dev, W_test, A_test and the names W_var, A_var). It never opens T, X_s, X_v or Y. The summaries are made by the
code of Table P1-B (scripts/table_p1b.py: summary_spec and cycle_table; mean by bincount, maximum by reduceat), so they are the same numbers
that the data card used.

    reads    data/raw/ncmapss/<file of the primary subset> (checked against data/raw/ncmapss.sha256; unpacked from --zip if absent),
             data/cache/ncmapss/ds02_model.npz (unit, cycle, Fc, n_raw: the order of the 648 cycles), data/splits/ncmapss_splits.json
    writes   data/cache/ncmapss/ds02_p6_wsummaries.npz (deterministic bytes) and its SHA-256 into docs/results/P6_inputs.sha256

Checks (STOP on any): the cycles of the file are exactly the cycles of the model file, dev rows only for TRAIN and VAL cycles and test rows
only for EVAL cycles; Fc and the number of raw rows of each cycle equal the model file's (fc, n_raw); no value is NaN or infinite.

Run from the repository root:   python scripts/build_p6_wsummaries.py
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import table_p1b as p1b  # noqa: E402  (the code of Table P1-B)
from audit import targets as tg  # noqa: E402

ins, cks = p1b.ins, p1b.cks
die = ins.die


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_part(path, which):
    """W and A rows of one part ('dev' or 'test') and the names. Nothing else in the file is read."""
    try:
        f = h5py.File(path, "r")
    except OSError as exc:
        die(f"HDF5 cannot open {path}: {exc}")
    with f:
        names = {}
        for k in ("W", "A"):
            if f"{k}_var" not in f:
                die(f"{path}: no {k}_var")
            names[k] = ins.as_text(f[f"{k}_var"])
        if names["A"] != ins.A_NAMES:
            die(f"{path}: A_var is {names['A']}, expected {ins.A_NAMES}")
        a = np.asarray(f[f"A_{which}"][()], dtype=float)
        w = np.asarray(f[f"W_{which}"][()], dtype=float)
    if a.ndim != 2 or a.shape[1] != 4 or w.shape != (a.shape[0], len(names["W"])):
        die(f"{path}: A_{which} has shape {a.shape} and W_{which} has shape {w.shape}")
    if not (np.isfinite(a).all() and np.isfinite(w).all()):
        die(f"{path}: A_{which} or W_{which} has values that are not finite")
    return names, a, w


def part_table(a, w, spec):
    """cycle_table of Table P1-B plus the number of raw rows of each cycle. One row per (unit, cycle), sorted by unit then cycle."""
    tab = p1b.cycle_table(a, np.zeros((a.shape[0], 1)), w, spec)  # theta is not used: a dummy column
    unit = ins.int_valued(a[:, 0], "A unit")
    cyc = ins.int_valued(a[:, 1], "A cycle")
    uniq, counts = np.unique(unit * ins.MAX_CYCLE + cyc, return_counts=True)
    if not (np.array_equal(uniq // ins.MAX_CYCLE, tab["unit"]) and np.array_equal(uniq % ins.MAX_CYCLE, tab["c"].astype(np.int64))):
        die("the row counts and the cycle table disagree on the cycles")
    return {"unit": tab["unit"], "cycle": tab["c"].astype(np.int64), "fc": tab["fc"], "wsum": tab["wsum"], "n_raw": counts.astype(np.int64)}


def align(parts, model):
    """Put the cycles of dev and test parts in the order of the model file. STOP unless the cycle sets are equal."""
    key_m = model["unit"].astype(np.int64) * ins.MAX_CYCLE + model["cycle"].astype(np.int64)
    cat = {k: np.concatenate([p[k] for p in parts]) for k in ("unit", "cycle", "fc", "wsum", "n_raw")}
    part_id = np.concatenate([np.full(len(p["unit"]), i) for i, p in enumerate(parts)])
    key_f = cat["unit"].astype(np.int64) * ins.MAX_CYCLE + cat["cycle"]
    if np.unique(key_f).size != key_f.size:
        die("a (unit, cycle) pair is in both the dev rows and the test rows")
    if np.unique(key_m).size != key_m.size:
        die("the model file has a (unit, cycle) pair twice")
    missing, extra = np.setdiff1d(key_m, key_f), np.setdiff1d(key_f, key_m)
    if missing.size or extra.size:
        die(f"the cycles of the raw file and of the model file differ: {missing.size} model cycles are not in the raw file (first {missing[:5].tolist()}), "
            f"{extra.size} raw cycles are not in the model file (first {extra[:5].tolist()})")  # fmt: skip
    order = np.argsort(key_f)
    pos = order[np.searchsorted(key_f[order], key_m)]
    out = {k: cat[k][pos] for k in cat}
    # dev rows hold TRAIN and VAL cycles, test rows hold EVAL cycles
    is_eval = model["split"] == 2
    want_part = np.where(is_eval, 1, 0)
    if not np.array_equal(part_id[pos], want_part):
        die("a cycle of the model file is in the other part of the raw file (dev rows for an EVAL cycle, or test rows for a TRAIN or VAL cycle)")
    for k_raw, k_model in (("fc", "fc"), ("n_raw", "n_raw")):
        bad = np.flatnonzero(out[k_raw] != model[k_model])
        if bad.size:
            i = bad[0]
            die(f"{k_raw} differs from the model file for {bad.size} cycles, first: unit {model['unit'][i]} cycle {model['cycle'][i]}: raw {out[k_raw][i]}, model {model[k_model][i]}")
    return out


def npz_bytes(arrays: dict) -> bytes:
    """An .npz with fixed time stamps and no compression, so the same arrays give the same bytes (and the same SHA-256)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            with zf.open(info, "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)
    return buf.getvalue()


def update_manifest(path, digest, rel_path):
    """Replace or add the line of this file in a manifest of lines '<sha256>  <path>'. Other lines stay as they are."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    base = Path(rel_path).name
    kept = [ln for ln in lines if ln.strip() and Path(ln.split(None, 1)[1].strip().lstrip("*")).name != base]
    kept.append(f"{digest}  {rel_path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def build(raw_path, model, w_summaries, subset_sha):
    names_dev, a_dev, w_dev = read_part(raw_path, "dev")
    names_test, a_test, w_test = read_part(raw_path, "test")
    if names_dev["W"] != names_test["W"]:
        die("W_var differs between the parts")
    spec = p1b.summary_spec(w_summaries, names_dev["W"])
    parts = [part_table(a_dev, w_dev, spec), part_table(a_test, w_test, spec)]
    print(f"dev rows {a_dev.shape[0]}: {len(parts[0]['unit'])} cycles, units {sorted(set(parts[0]['unit'].tolist()))}")
    print(f"test rows {a_test.shape[0]}: {len(parts[1]['unit'])} cycles, units {sorted(set(parts[1]['unit'].tolist()))}")
    out = align(parts, model)
    return {
        "unit": model["unit"].astype(np.int64), "cycle": model["cycle"].astype(np.int64), "fc": out["fc"].astype(np.int64),
        "n_raw": out["n_raw"].astype(np.int64), "wsum": out["wsum"].astype(np.float64),
        "names": np.array(w_summaries), "source_sha256": np.array(subset_sha), "source_file": np.array(Path(raw_path).name),
    }  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(prog="build_p6_wsummaries.py")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "ncmapss"))
    ap.add_argument("--list", default=str(ROOT / "data" / "raw" / "ncmapss.sha256"))
    ap.add_argument("--zip", help="data_set.zip; needed only if the file is not unpacked")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--manifest", default=str(ROOT / "docs" / "results" / "P6_inputs.sha256"))
    ap.add_argument("--replace", action="store_true", help="replace an existing output file that differs")
    args = ap.parse_args(argv)

    import data.ncmapss as nc  # noqa: E402

    splits = nc.load_splits(args.splits)
    cdir = Path(args.cache_dir or nc.CACHE_DIR)
    model_name, _ = nc.file_names(splits["subset"])
    with np.load(cdir / model_name, allow_pickle=False) as z:
        model = {k: z[k] for k in ("unit", "cycle", "fc", "split", "n_raw")}
    consts = p1b.constants()
    if consts["W_SUMMARIES"] != tg.W_SUMMARIES:
        die("configs/plan_constants.yaml and audit/residualize.py disagree on W_SUMMARIES")
    try:
        listed = cks.read_list(args.list)
    except cks.Stop as exc:
        die(str(exc))
    files = ins.subset_files(listed, consts["SUBSET_ORDER"])
    subset = str(splits["subset"])
    if subset not in files:
        die(f"{subset} is not in {args.list}")
    name = files[subset]
    if splits["sha256"] != listed[name]:
        die(f"the SHA-256 of {name} in {args.list} differs from the one in the splits file")
    path = Path(args.raw_dir) / name
    if path.exists():
        print(f"{path}: checking the SHA-256 ...", flush=True)
        if cks.hash_file(path) != listed[name]:
            die(f"{path} differs from {args.list}. It was not touched.")
        print("the checksum agrees", flush=True)
    else:
        if not args.zip:
            die(f"{path} is missing and --zip was not given")
        print(f"unpacking {name}", flush=True)
        ins.unpack(args.zip, name, args.raw_dir, listed[name])

    arrays = build(path, model, consts["W_SUMMARIES"], listed[name])
    blob = npz_bytes(arrays)
    digest = sha256_bytes(blob)
    out_path = cdir / tg.WSUM_NAME.format(subset=subset.lower())
    if out_path.is_file():
        if out_path.read_bytes() == blob:
            print(f"{out_path} already exists and is identical.")
        elif not args.replace:
            die(f"{out_path} exists and differs from what this run made. Not replaced (use --replace if you mean it).")
    if not out_path.is_file() or out_path.read_bytes() != blob:
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, out_path)
        print(f"written: {out_path} ({len(blob)} bytes)")
    rel = f"data/cache/ncmapss/{out_path.name}"
    update_manifest(args.manifest, digest, rel)
    print(f"SHA-256 {digest}  {rel}  (in {args.manifest})")
    print(f"cycles {arrays['unit'].shape[0]}, summaries {[str(s) for s in arrays['names']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
