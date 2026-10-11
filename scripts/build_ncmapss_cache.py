#!/usr/bin/env python
"""P2.7 to P2.9. Make the N-CMAPSS cache: one segment for each (unit, cycle), block mean 10, TRAIN statistics.

Reads    data/raw/ncmapss/data_set/N-CMAPSS_DS02-006.h5   (the file named in data/splits/ncmapss_splits.json)
         data/splits/ncmapss_splits.json, configs/plan_constants.yaml (NCMAPSS_DOWNSAMPLE)
Writes   data/cache/ncmapss/<subset>_model.npz       W, X_s, Y, A for each segment                    P2.7, P2.8
         data/cache/ncmapss/<subset>_analysis.npz    theta (T) and X_v for each segment               P2.9
         data/cache/ncmapss/_parts/                  one small work file for each unit (for resume)
         data/cache/ncmapss.manifest.json            checksums, counts, and the checks that were made
         data/stats/ncmapss_train.json               mean and std of W and X_s over the steps of the TRAIN units

The script resumes where it stopped: a unit whose work file is complete is not read again.
Every file is written to <name>.tmp, flushed to disk, and renamed.

What the script stops for (the message says what was found)
  * the H5 file is missing or its SHA-256 differs from the one in the splits file
  * A_var is not [unit, cycle, Fc, hs]; a model variable name is also a theta or X_v name
  * the units of A_dev / A_test differ from the units in the splits file
  * the rows of a (unit, cycle) pair are not together in the file
  * Y, Fc, or hs changes inside a cycle (the segment label would not be defined)
  * a value in W, X_s, X_v, T, or Y is not finite
The script reads A, W, X_s, X_v, T, and Y of the dev and test arrays. The EVAL units are copied into the cache for evaluation
only (R15). No statistic comes from VAL or EVAL units.

Run from the repository root:

    python scripts/build_ncmapss_cache.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ncmapss as nc  # noqa: E402
from data import stats as st  # noqa: E402
from scripts.build_ngafid_cache import Stop, check_cache_dir  # noqa: E402  (same Stop class for both cache scripts)

GB = 1 << 30
PARTS_DIR = "_parts"
PART_FORMAT = "ncmapss_part/1"


def say(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ reading the H5 file
def as_text(ds):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(ds[()]).ravel()]


def read_var_names(f):
    names = {}
    for k in ("W", "X_s", "X_v", "T", "A"):
        if f"{k}_var" not in f:
            raise Stop(f"the H5 file has no {k}_var")
        names[k] = as_text(f[f"{k}_var"])
    if names["A"] != nc.A_NAMES:
        raise Stop(f"A_var is {names['A']}, expected {nc.A_NAMES}")
    overlap = set(names["W"] + names["X_s"]) & set(names["T"] + names["X_v"])
    if overlap:
        raise Stop(f"model variable names are also theta or X_v names: {sorted(overlap)}")
    return names


def read_a(f, part):
    """(unit, cycle, fc, hs) of the rows of A_<part> as int64 arrays."""
    a = np.asarray(f[f"A_{part}"][()], dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 4:
        raise Stop(f"A_{part} has shape {a.shape}, expected (rows, 4)")
    if not np.isfinite(a).all():
        raise Stop(f"A_{part} has values that are not finite")
    if not np.all(a == np.round(a)):
        raise Stop(f"A_{part} has values that are not whole numbers")
    a = a.astype(np.int64)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def runs_by_unit(unit, cycle):
    try:
        starts, ends, u, c = nc.segment_runs(unit, cycle)
    except ValueError as e:
        raise Stop(f"{e}. The rows of a cycle must be together; the build does not sort rows.")
    out = {}
    for s, e, uu, cc in zip(starts.tolist(), ends.tolist(), u.tolist(), c.tolist()):
        out.setdefault(int(uu), []).append((s, e, int(cc)))
    return out


def adjacent_groups(runs, chunk_rows):
    """Group runs (in file order) that touch each other, up to about chunk_rows rows per group."""
    groups, cur, n = [], [], 0
    for r in sorted(runs):
        if cur and (cur[-1][1] != r[0] or n >= chunk_rows):
            groups.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += r[1] - r[0]
    if cur:
        groups.append(cur)
    return groups


def process_unit(f, part, unit, runs, fc_all, hs_all, downsample, chunk_rows):
    """All segments of one unit, in cycle order. Returns a dict of arrays (see save_part)."""
    segs = []
    for group in adjacent_groups(runs, chunk_rows):
        s0, e1 = group[0][0], group[-1][1]
        d = {k: np.asarray(f[f"{k}_{part}"][s0:e1], dtype=np.float64) for k in ("W", "X_s", "X_v", "T", "Y")}
        for r_s, r_e, cyc in group:
            sl = slice(r_s - s0, r_e - s0)
            w, xs, xv, th, y = (d[k][sl] for k in ("W", "X_s", "X_v", "T", "Y"))
            tag = f"unit {unit} cycle {cyc}"
            for nm, arr in (("W", w), ("X_s", xs), ("X_v", xv), ("T", th), ("Y", y)):
                if not np.isfinite(arr).all():
                    raise Stop(f"{tag}: {nm} has a value that is not finite")
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            if y.ndim != 1:
                raise Stop(f"{tag}: Y has shape {y.shape}")
            fc, hs = fc_all[r_s:r_e], hs_all[r_s:r_e]
            if np.any(y != y[0]):
                raise Stop(f"{tag}: Y changes inside the cycle (min {y.min()}, max {y.max()}). The segment label is not defined.")
            if np.any(fc != fc[0]) or np.any(hs != hs[0]):
                raise Stop(f"{tag}: Fc or hs changes inside the cycle")
            tmean = th.mean(axis=0)
            segs.append(
                {
                    "cycle": cyc,
                    "fc": int(fc[0]),
                    "hs": int(hs[0]),
                    "y": float(y[0]),
                    "n_raw": int(r_e - r_s),
                    "w": nc.block_mean(w, downsample),
                    "x_s": nc.block_mean(xs, downsample),
                    "x_v": nc.block_mean(xv, downsample),
                    "theta": nc.block_mean(th, downsample),
                    "theta_mean": tmean,
                    "theta_dev": float(np.abs(th - tmean).max()),
                }
            )
    segs.sort(key=lambda s: s["cycle"])
    lens = np.array([s["w"].shape[0] for s in segs], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return {
        "unit": np.full(len(segs), unit, dtype=np.int64),
        "cycle": np.array([s["cycle"] for s in segs], dtype=np.int64),
        "fc": np.array([s["fc"] for s in segs], dtype=np.int64),
        "hs": np.array([s["hs"] for s in segs], dtype=np.int64),
        "y": np.array([s["y"] for s in segs], dtype=np.float64),
        "n_raw": np.array([s["n_raw"] for s in segs], dtype=np.int64),
        "offsets": off,
        "w": np.concatenate([s["w"] for s in segs]) if segs else np.zeros((0, 0)),
        "x_s": np.concatenate([s["x_s"] for s in segs]) if segs else np.zeros((0, 0)),
        "x_v": np.concatenate([s["x_v"] for s in segs]) if segs else np.zeros((0, 0)),
        "theta": np.concatenate([s["theta"] for s in segs]) if segs else np.zeros((0, 0)),
        "theta_cycle_mean": np.stack([s["theta_mean"] for s in segs]) if segs else np.zeros((0, 0)),
        "theta_dev": np.array(max((s["theta_dev"] for s in segs), default=0.0)),
    }


# ------------------------------------------------------------------------------------------------ work files (resume)
def part_path(cache_dir, unit):
    return Path(cache_dir) / PARTS_DIR / f"unit{int(unit)}.npz"


def part_signature(h5_sha, downsample, unit, part):
    return json.dumps({"format": PART_FORMAT, "h5": h5_sha, "downsample": int(downsample), "unit": int(unit), "part": part}, sort_keys=True)


def save_part(path, arrays, sig):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = nc.npz_bytes_arrays({**arrays, "sig": np.array(sig)})
    nc.write_bytes_atomic(path, data)


def load_part(path, sig):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["sig"]) != sig:
                return None
            return {k: z[k] for k in z.files if k != "sig"}
    except Exception:
        return None  # an unreadable work file is our own: it is made again


# ------------------------------------------------------------------------------------------------ the build
def build(
    *,
    h5_path=None,
    splits_path=None,
    constants_path=None,
    cache_dir=None,
    manifest_path=None,
    stats_path=None,
    root=None,
    check_h5_sha=True,
    require_outside_repo=True,
    force_stats=False,
    chunk_rows=500_000,
    log=say,
):
    import h5py

    root = Path(root or ROOT)
    splits_path = Path(splits_path or nc.SPLITS_JSON)
    cache_dir = Path(cache_dir or nc.CACHE_DIR)
    manifest_path = Path(manifest_path or nc.MANIFEST_JSON)
    stats_path = Path(stats_path or nc.STATS_JSON)
    constants_path = Path(constants_path or nc.CONSTANTS_YAML)

    splits = nc.load_splits(splits_path)
    downsample = nc.load_downsample(constants_path)
    h5_path = Path(h5_path or (nc.RAW_DIR / splits["file"]))
    if not h5_path.is_file():
        raise Stop(f"{h5_path} is missing")
    real_cache = check_cache_dir(cache_dir, root, require_outside_repo)
    del real_cache

    if check_h5_sha:
        log(f"checking the checksum of {h5_path.name} ({h5_path.stat().st_size / GB:.2f} GB) ...")
        h5_sha = st.sha256_file(h5_path)
        if h5_sha != splits["sha256"]:
            raise Stop(f"{h5_path} has sha256 {h5_sha}. {splits_path.name} says {splits['sha256']}.")
    else:
        h5_sha = splits["sha256"]

    unit_split = nc.split_of_unit(splits)
    with h5py.File(h5_path, "r") as f:
        names = read_var_names(f)
        a_parts = {}
        for part in ("dev", "test"):
            unit, cycle, fc, hs = read_a(f, part)
            a_parts[part] = {"runs": runs_by_unit(unit, cycle), "fc": fc, "hs": hs}
        dev_units = set(a_parts["dev"]["runs"])
        test_units = set(a_parts["test"]["runs"])
        if dev_units != set(int(u) for u in splits["dev_units"]):
            raise Stop(f"units in A_dev {sorted(dev_units)} differ from dev_units {sorted(splits['dev_units'])} in the splits file")
        if test_units != set(int(u) for u in splits["eval_units"]):
            raise Stop(f"units in A_test {sorted(test_units)} differ from eval_units {sorted(splits['eval_units'])} in the splits file")
        n_expected = sum(len(r) for p in a_parts.values() for r in p["runs"].values())
        log(f"{n_expected} unique (unit, cycle) pairs: {len(dev_units)} dev units, {len(test_units)} test units. Downsample {downsample}.")

        t0 = time.time()
        parts = {}
        for part in ("dev", "test"):
            for unit in sorted(a_parts[part]["runs"]):
                sig = part_signature(h5_sha, downsample, unit, part)
                got = load_part(part_path(cache_dir, unit), sig)
                if got is not None:
                    parts[unit] = got
                    log(f"unit {unit}: done before ({len(got['cycle'])} cycles)")
                    continue
                got = process_unit(f, part, unit, a_parts[part]["runs"][unit], a_parts[part]["fc"], a_parts[part]["hs"], downsample, chunk_rows)
                save_part(part_path(cache_dir, unit), got, sig)
                parts[unit] = got
                log(f"unit {unit} ({part}, {nc.SPLIT_NAME[unit_split[unit]]}): {len(got['cycle'])} cycles, {int(got['offsets'][-1])} steps. {time.time() - t0:.0f} s")

    return assemble(
        parts=parts, names=names, splits=splits, unit_split=unit_split, downsample=downsample, n_expected=n_expected, h5_path=h5_path,
        h5_sha=h5_sha, splits_path=splits_path, constants_path=constants_path, cache_dir=cache_dir, manifest_path=manifest_path,
        stats_path=stats_path, root=root, force_stats=force_stats, log=log,
    )


def _rel(path, root):
    try:
        return str(Path(path).absolute().relative_to(Path(root).absolute()))
    except ValueError:
        return str(path)


def assemble(*, parts, names, splits, unit_split, downsample, n_expected, h5_path, h5_sha, splits_path, constants_path, cache_dir, manifest_path, stats_path, root, force_stats, log):
    units = sorted(parts)
    cat = lambda k: np.concatenate([parts[u][k] for u in units])  # noqa: E731
    lens = np.concatenate([np.diff(parts[u]["offsets"]) for u in units])
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    unit_a = cat("unit")
    if unit_a.size != n_expected:
        raise Stop(f"{unit_a.size} segments made, {n_expected} (unit, cycle) pairs expected")
    split_a = np.array([unit_split[int(u)] for u in unit_a], dtype=np.int8)
    w, x_s = cat("w").astype(np.float32), cat("x_s").astype(np.float32)

    model = {
        "w": w,
        "x_s": x_s,
        "offsets": offsets,
        "unit": unit_a,
        "cycle": cat("cycle"),
        "fc": cat("fc"),
        "hs": cat("hs"),
        "y": cat("y"),
        "split": split_a,
        "n_raw": cat("n_raw"),
        "w_names": np.array(names["W"]),
        "x_s_names": np.array(names["X_s"]),
        "downsample": np.array(downsample),
    }
    analysis = {
        "theta": cat("theta").astype(np.float32),
        "x_v": cat("x_v").astype(np.float32),
        "theta_cycle_mean": cat("theta_cycle_mean"),
        "offsets": offsets,
        "unit": unit_a,
        "cycle": model["cycle"],
        "split": split_a,
        "downsample": np.array(downsample),
        "theta_names": np.array(names["T"]),
        "x_v_names": np.array(names["X_v"]),
    }
    model_name, analysis_name = nc.file_names(splits["subset"])
    files = {}
    for key, name, arrays in (("model", model_name, model), ("analysis", analysis_name, analysis)):
        data = nc.npz_bytes_arrays(arrays)
        nc.write_bytes_atomic(Path(cache_dir) / name, data)
        files[key] = {"name": name, "bytes": len(data), "sha256": nc.sha256_bytes(data)}

    # TRAIN statistics: steps of the TRAIN units only (P2.3 in the same way as for NGAFID)
    train = np.flatnonzero(split_a == nc.SPLIT_CODE["train"])
    moments = []
    for i in train:
        s, e = int(offsets[i]), int(offsets[i + 1])
        moments.append(st.flight_moments(np.concatenate([w[s:e], x_s[s:e]], axis=1)))
    n, mean, m2 = st.combine(moments)
    mean, std = st.finalize(n, mean, m2)
    keys = [int(unit_a[i]) * nc.MAX_CYCLE + int(model["cycle"][i]) for i in train]
    train_units = sorted(int(u) for u in splits["train_units"])
    rec = st.stats_record(
        kind="ncmapss_train", fold=None, channels=list(names["W"]) + list(names["X_s"]), n=n, mean=mean, std=std, flight_ids=keys, groups=train_units,
        source={"model_file_sha256": files["model"]["sha256"], "splits_sha256": st.sha256_file(splits_path), "downsample": downsample,
                "note": "flight_ids are segment keys: unit * 1000000 + cycle"},
    )
    stats_status = write_stats_guarded(stats_path, rec, force_stats)
    log(f"{_rel(stats_path, root)}: {stats_status}")

    per_split = {}
    for name_, code in nc.SPLIT_CODE.items():
        idx = np.flatnonzero(split_a == code)
        per_split[name_] = {
            "units": sorted({int(unit_a[i]) for i in idx}),
            "n_segments": int(idx.size),
            "n_steps": int(sum(lens[i] for i in idx)),
        }
    unit_info = {}
    for u in units:
        p = parts[u]
        unit_info[str(u)] = {
            "split": nc.SPLIT_NAME[unit_split[u]],
            "n_cycles": int(p["cycle"].size),
            "cycle_min": int(p["cycle"].min()),
            "cycle_max": int(p["cycle"].max()),
            "fc_values": sorted({int(v) for v in p["fc"]}),
            "hs_values": sorted({int(v) for v in p["hs"]}),
            "y_min": float(p["y"].min()),
            "y_max": float(p["y"].max()),
        }
    manifest = {
        "schema": nc.MANIFEST_SCHEMA,
        "subset": splits["subset"],
        "h5": {"path": _rel(h5_path, root), "bytes": h5_path.stat().st_size, "sha256": h5_sha},
        "splits": {"path": _rel(splits_path, root), "sha256": st.sha256_file(splits_path)},
        "downsample": int(downsample),
        "downsample_rule": "block mean inside each segment; the last block holds the remaining rows",
        "names": names,
        "n_segments": int(unit_a.size),
        "n_unique_unit_cycle_pairs": int(n_expected),
        "n_raw_rows": int(model["n_raw"].sum()),
        "n_steps": int(offsets[-1]),
        "per_split": per_split,
        "checks": {
            "y_fc_hs_constant_in_every_cycle": True,
            "all_values_finite": True,
            "max_abs_theta_deviation_from_cycle_mean": float(max(float(parts[u]["theta_dev"]) for u in units)),
            "model_names_disjoint_from_theta_and_x_v": True,
        },
        "units": unit_info,
        "files": files,
        "stats": {"path": _rel(stats_path, root), "sha256": st.sha256_file(stats_path)},
    }
    st.write_json_atomic(manifest_path, manifest)
    return manifest


def write_stats_guarded(path, rec, force):
    path = Path(path)
    new = json.dumps(rec, indent=1) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == new:
            return "unchanged"
        if not force:
            raise Stop(f"{path} exists and differs from the new output. Nothing written. Use --force only if you intend to replace it.")
    st.write_json_atomic(path, rec)
    return "written"


def summary_lines(m):
    L = [f"subset {m['subset']}   segments {m['n_segments']}   unique (unit, cycle) pairs {m['n_unique_unit_cycle_pairs']}   raw rows {m['n_raw_rows']}   steps {m['n_steps']}"]
    for k, v in m["per_split"].items():
        L.append(f"   {k:5s} units {v['units']}   segments {v['n_segments']}   steps {v['n_steps']}")
    c = m["checks"]
    L.append(f"theta largest deviation from its cycle mean: {c['max_abs_theta_deviation_from_cycle_mean']:.3g}")
    L.append("units: " + "; ".join(f"{u}: {i['n_cycles']} cycles Fc {i['fc_values']} hs {i['hs_values']}" for u, i in m["units"].items()))
    L.append(f"model file {m['files']['model']['bytes'] / 1e6:.1f} MB, analysis file {m['files']['analysis']['bytes'] / 1e6:.1f} MB")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default=None)
    ap.add_argument("--cache-dir", default=str(nc.CACHE_DIR))
    ap.add_argument("--force", action="store_true", help="replace an existing statistics file that differs")
    ap.add_argument("--no-sha", action="store_true", help="do not hash the H5 file (the checksum is then taken from the splits file)")
    ap.add_argument("--allow-inside-repo", action="store_true")
    a = ap.parse_args()
    try:
        m = build(h5_path=a.h5, cache_dir=a.cache_dir, force_stats=a.force, check_h5_sha=not a.no_sha, require_outside_repo=not a.allow_inside_repo)
    except (Stop, ValueError, KeyError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("STOP: stopped by you. Finished units are saved. Run the same command to resume.", file=sys.stderr)
        sys.exit(2)
    say("\n".join(summary_lines(m)))


if __name__ == "__main__":
    main()
