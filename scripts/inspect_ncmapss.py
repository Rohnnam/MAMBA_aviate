#!/usr/bin/env python
"""P1.6. Inspect the N-CMAPSS release (NASA PCoE item 17, "Turbofan Engine Degradation Simulation Data Set 2").

Reads   one HDF5 file for each subset (from data/raw/ncmapss/data_set/, or unpacked from the zip when it is not there)
        data/raw/ncmapss.sha256 (P1.4), configs/plan_constants.yaml
Writes  docs/inspect_ncmapss.json

For each subset the JSON gives:
  - the array names, shapes, and dtypes; the variable names of W, X_s, X_v, T, and A
  - the dev unit IDs and the test unit IDs
  - for each unit: flight class (Fc) values, number of cycles, number of rows
  - for each theta component (the T array): the variance over the dev cycles, and whether it is above THETA_VAR_MIN

Data read from the file: A_dev, T_dev, A_test, and the five *_var arrays. The script does not read W, X_s, X_v, or Y,
and it does not read T_test (PLAN R15: EVAL units are not used for selection). A_test gives only unit IDs, Fc, and cycle counts.

"Variance over the dev cycles": one row = one (unit, cycle) pair. The value of a theta component for a cycle is the mean
of its rows in that cycle. The variance is the population variance (ddof = 0) of these values over all dev cycles.
The script also records the largest deviation of any row from its cycle mean, so a reader can see that theta is constant in a cycle.

A file that HDF5 cannot open stops the run, unless its subset is named in --skip-unreadable. For such a file the JSON
gets an "error" entry with a diagnosis (see diagnose_unreadable). The diagnosis reads the superblock, and the size and place
of each dataset. It reads no array data.

The script does not change the data files. A file that is not in --raw-dir is unpacked from --zip, checked against the
checksum list, read, and, with --drop-extracted, removed again. Only files that this run unpacked are removed.

Run from the repository root:

    python scripts/inspect_ncmapss.py --zip "<...>/data_set.zip" --drop-extracted
    python scripts/inspect_ncmapss.py --subsets DS02            # files that are already unpacked
    python scripts/inspect_ncmapss.py --zip "<...>/data_set.zip" --drop-extracted --skip-unreadable DS08d
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ncmapss_checksums as cks  # noqa: E402

ROOT = HERE.parent
FILE_RE = re.compile(r"^data_set/N-CMAPSS_(DS\d{2}[a-z]?)(?:-\d+)?\.h5$")
VAR_KEYS = ("W", "X_s", "X_v", "T", "A")
A_NAMES = ["unit", "cycle", "Fc", "hs"]
MAX_CYCLE = 1_000_000


def die(msg: str) -> None:
    print(f"STOP: {msg}", file=sys.stderr)
    sys.exit(1)


def constants(path=ROOT / "configs" / "plan_constants.yaml"):
    pb = yaml.safe_load(Path(path).read_text())["probe_bench"]
    return float(pb["THETA_VAR_MIN"]), [str(s) for s in pb["SUBSET_ORDER"]]


def subset_files(listed, order):
    """{subset: file name in the zip} for the HDF5 files in the checksum list, in SUBSET_ORDER (DS08a, c, d come with DS08)."""
    found = {}
    for name in listed:
        m = FILE_RE.match(name)
        if m:
            found[m.group(1)] = name

    def rank(s):
        base = s[:4]
        return (order.index(base) if base in order else len(order), s)

    return {s: found[s] for s in sorted(found, key=rank)}


def as_text(ds) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(ds[()]).ravel()]


def unpack(zip_path, name, raw_dir, expected):
    """Unpack one file of the zip into raw_dir. The checksum is tested before the file gets its final name."""
    with zipfile.ZipFile(zip_path) as zf:
        try:
            size = zf.getinfo(name).file_size
        except KeyError:
            die(f"{name} is not in {zip_path}")
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(raw_dir).free
    if free < size + cks.FREE_MARGIN:
        die(f"{free} bytes free in {raw_dir}; {name} needs {size} plus a margin. Nothing was written.")
    try:
        cks.extract_one(zip_path, name, raw_dir, expected)
    except cks.Stop as exc:
        die(str(exc))


def int_valued(x, what):
    if not np.all(x == np.round(x)):
        die(f"{what} has values that are not whole numbers")
    return x.astype(np.int64)


def unit_table(a, split):
    unit = int_valued(a[:, 0], "A unit")
    cyc = int_valued(a[:, 1], "A cycle")
    fc = int_valued(a[:, 2], "A Fc")
    rows = []
    for u in np.unique(unit):
        m = unit == u
        cycles = np.unique(cyc[m])
        rows.append(
            {
                "unit": int(u),
                "split": split,
                "fc_values": [int(x) for x in np.unique(fc[m])],
                "n_cycles": int(len(cycles)),
                "n_rows": int(m.sum()),
                "cycle_min": int(cycles.min()),
                "cycle_max": int(cycles.max()),
                "cycles_are_1_to_n": bool(np.array_equal(cycles, np.arange(1, len(cycles) + 1))),
            }
        )
    return rows


def theta_over_dev_cycles(a, t, names, theta_var_min):
    unit = int_valued(a[:, 0], "A unit")
    cyc = int_valued(a[:, 1], "A cycle")
    if cyc.max() >= MAX_CYCLE or cyc.min() < 0:
        die("cycle numbers are outside 0 to 999999")
    key = unit * MAX_CYCLE + cyc
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    comps = []
    for j, name in enumerate(names):
        col = t[:, j]
        per_cycle = np.bincount(inv, weights=col) / counts
        var = float(per_cycle.var())
        comps.append(
            {
                "name": name,
                "variance": var,
                "mean": float(per_cycle.mean()),
                "min": float(per_cycle.min()),
                "max": float(per_cycle.max()),
                "max_abs_deviation_from_cycle_mean": float(np.abs(col - per_cycle[inv]).max()),
                "varying": bool(var > theta_var_min),
            }
        )
    return int(len(counts)), comps


class Unreadable(Exception):
    """HDF5 cannot open the file."""

    def __init__(self, path, exc):
        super().__init__(f"{path}: {exc}")
        self.path, self.exc = path, exc


def superblock_eof(path):
    """The end-of-file address that the HDF5 superblock stores (versions 0 to 3), read without the HDF5 library. None if not found."""
    with open(path, "rb") as f:
        head = f.read(128)
    if head[:8] != b"\x89HDF\r\n\x1a\n":
        return None
    v = head[8]
    if v in (0, 1):
        o = head[13]
        pos = (24 if v == 0 else 28) + 2 * o  # skip the base address and the free-space address
    elif v in (2, 3):
        o = head[9]
        pos = 12 + 2 * o  # skip the base address and the superblock extension address
    else:
        return None
    return int.from_bytes(head[pos : pos + o], "little")


class PaddedFile(io.RawIOBase):
    """Read-only view of a file with `pad` zero bytes added at the end. Used only to look at the layout of a truncated file."""

    def __init__(self, path, pad):
        super().__init__()
        self._f = open(path, "rb")
        self._n = os.path.getsize(path)
        self._end = self._n + pad
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        self._pos = offset if whence == 0 else (self._pos + offset if whence == 1 else self._end + offset)
        return self._pos

    def readinto(self, b):
        want = min(len(b), max(0, self._end - self._pos))
        got = 0
        if self._pos < self._n and want:
            self._f.seek(self._pos)
            got = self._f.readinto(memoryview(b)[: min(want, self._n - self._pos)])
        if got < want and self._pos + got >= self._n:
            b[got:want] = bytes(want - got)
            got = want
        self._pos += got
        return got

    def close(self):
        self._f.close()
        super().close()


def diagnose_unreadable(path, exc):
    """Facts about a file that HDF5 cannot open. No array data is read."""
    size = Path(path).stat().st_size
    eof = superblock_eof(path)
    d = {"kind": "hdf5_open_failed", "hdf5_message": str(exc), "file_bytes": size, "superblock_stored_eof": eof}
    if eof is None or eof <= size:
        return d
    d["missing_bytes"] = eof - size
    with open(path, "rb") as f:
        f.seek(max(0, size - 32))
        d["last_32_bytes_hex"] = f.read(32).hex()
    try:
        extents = []
        with PaddedFile(path, eof - size) as pf, h5py.File(pf, "r") as f:

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    off = obj.id.get_offset()
                    extents.append({"name": name, "offset": off, "storage_bytes": int(obj.id.get_storage_size())})

            f.visititems(visit)
        d["padded_open"] = "ok"
        for e in extents:
            e["end"] = None if e["offset"] is None else e["offset"] + e["storage_bytes"]
        d["datasets_without_fixed_place"] = [e["name"] for e in extents if e["end"] is None]
        d["datasets_ending_after_the_file"] = [
            {"name": e["name"], "bytes_beyond_the_file": e["end"] - size} for e in extents if e["end"] is not None and e["end"] > size
        ]
        d["last_dataset_end"] = max((e["end"] for e in extents if e["end"] is not None), default=None)
    except Exception as exc2:  # diagnosis only: report and go on
        d["padded_open"] = f"failed: {type(exc2).__name__}: {exc2}"
    return d


def inspect_file(path, theta_var_min):
    try:
        f = h5py.File(path, "r")
    except OSError as exc:
        raise Unreadable(path, exc) from exc
    with f:
        arrays = {k: {"shape": [int(x) for x in f[k].shape], "dtype": str(f[k].dtype)} for k in sorted(f.keys())}
        var_names = {}
        for k in VAR_KEYS:
            if f"{k}_var" not in f:
                die(f"{path}: no {k}_var")
            var_names[k] = as_text(f[f"{k}_var"])
        if var_names["A"] != A_NAMES:
            die(f"{path}: A_var is {var_names['A']}, expected {A_NAMES}")
        a_dev = np.asarray(f["A_dev"][()], dtype=float)
        t_dev = np.asarray(f["T_dev"][()], dtype=float)
        a_test = np.asarray(f["A_test"][()], dtype=float)
    for nm, arr, ncol in (("A_dev", a_dev, 4), ("A_test", a_test, 4)):
        if arr.ndim != 2 or arr.shape[1] != ncol:
            die(f"{path}: {nm} has shape {arr.shape}")
    if t_dev.ndim != 2 or t_dev.shape[0] != a_dev.shape[0] or t_dev.shape[1] != len(var_names["T"]):
        die(f"{path}: T_dev has shape {t_dev.shape}. A_dev has {a_dev.shape[0]} rows and T_var has {len(var_names['T'])} names")
    if not (np.isfinite(a_dev).all() and np.isfinite(t_dev).all() and np.isfinite(a_test).all()):
        die(f"{path}: A_dev, T_dev, or A_test has values that are not finite")
    units = unit_table(a_dev, "dev") + unit_table(a_test, "test")
    n_cycles, comps = theta_over_dev_cycles(a_dev, t_dev, var_names["T"], theta_var_min)
    return {
        "arrays": arrays,
        "var_names": var_names,
        "dev_units": [u["unit"] for u in units if u["split"] == "dev"],
        "test_units": [u["unit"] for u in units if u["split"] == "test"],
        "units": units,
        "n_dev_cycles": n_cycles,
        "theta_over_dev_cycles": {
            "definition": "population variance (ddof 0) over dev (unit, cycle) pairs of the per-cycle mean of each T column",
            "theta_var_min": theta_var_min,
            "components": comps,
        },
        "varying_components": [c["name"] for c in comps if c["varying"]],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "ncmapss"))
    ap.add_argument("--list", default=str(ROOT / "data" / "raw" / "ncmapss.sha256"))
    ap.add_argument("--zip", help="data_set.zip; needed for files that are not unpacked")
    ap.add_argument("--out", default=str(ROOT / "docs" / "inspect_ncmapss.json"))
    ap.add_argument("--subsets", help="comma-separated, for example DS02,DS03. Default: all")
    ap.add_argument("--drop-extracted", action="store_true", help="remove the files that this run unpacked, after reading them")
    ap.add_argument("--skip-unreadable", default="", help="comma-separated subsets that may fail to open. They get an error entry in the JSON")
    ap.add_argument("--constants", default=str(ROOT / "configs" / "plan_constants.yaml"))
    args = ap.parse_args(argv)

    theta_var_min, order = constants(args.constants)
    try:
        listed = cks.read_list(args.list)
    except cks.Stop as exc:
        die(str(exc))
    files = subset_files(listed, order)
    if not files:
        die(f"{args.list} lists no N-CMAPSS HDF5 files")
    if args.subsets:
        want = [s.strip() for s in args.subsets.split(",") if s.strip()]
        missing = [s for s in want if s not in files]
        if missing:
            die(f"subsets not in the list: {missing}. Known: {list(files)}")
        files = {s: files[s] for s in files if s in want}

    skip = {x.strip() for x in args.skip_unreadable.split(",") if x.strip()}
    results = []
    for subset, name in files.items():
        path = Path(args.raw_dir) / name
        extracted_here = False
        try:
            if path.exists():
                if cks.hash_file(path) != listed[name]:
                    die(f"{path} differs from {args.list}. It was not touched.")
                print(f"{subset}: {name} is unpacked, checksum agrees", flush=True)
            else:
                if not args.zip:
                    die(f"{path} is missing and --zip was not given")
                print(f"{subset}: unpacking {name}", flush=True)
                unpack(args.zip, name, args.raw_dir, listed[name])
                extracted_here = True
            print(f"{subset}: reading", flush=True)
            base = {"subset": subset, "file": name, "sha256": listed[name], "bytes": path.stat().st_size}
            try:
                info = inspect_file(path, theta_var_min)
            except Unreadable as exc:
                if subset not in skip:
                    die(f"HDF5 cannot open {path}: {exc.exc}. To record this in the JSON and go on, name the subset in --skip-unreadable.")
                results.append({**base, "error": diagnose_unreadable(path, exc.exc)})
                print(f"{subset}: HDF5 cannot open the file. Recorded as an error entry (allowed by --skip-unreadable)", flush=True)
            else:
                results.append({**base, **info})
                d = results[-1]
                print(
                    f"{subset}: dev units {d['dev_units']}, test units {d['test_units']}, "
                    f"{d['n_dev_cycles']} dev cycles, varying theta: {len(d['varying_components'])} of {len(d['var_names']['T'])}",
                    flush=True,
                )
        finally:
            if extracted_here and args.drop_extracted and path.exists():
                os.remove(path)
                print(f"{subset}: removed the copy that this run unpacked", flush=True)

    out = {
        "schema": "inspect_ncmapss/1",
        "task": "P1.6",
        "constants": {"THETA_VAR_MIN": theta_var_min, "SUBSET_ORDER": order},
        "source": {
            "checksum_list": os.path.relpath(args.list, ROOT) if Path(args.list).is_absolute() else args.list,
            "checksum_list_sha256": hashlib.sha256(Path(args.list).read_bytes()).hexdigest(),
        },
        "subsets": results,
    }
    text = json.dumps(out, indent=1, allow_nan=False) + "\n"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, out_path)
    print(f"wrote {out_path}: {len(results)} subsets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
