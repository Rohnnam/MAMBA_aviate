#!/usr/bin/env python
"""P2.6. Cache each NGAFID benchmark flight to data/cache/ngafid/<master_index>.npz. Write the manifest with checksums.

Reads    data/raw/ngafid/all_flights/one_parq/*.parquet     (the sensor rows)
         data/splits/ngafid_splits.json                       (which flights: DEV and HOLDOUT)
         data/raw/ngafid/2days/flight_header.csv              (length check)
Writes   data/cache/ngafid/<master_index>.npz                 (one file per flight, arrays x and timestep)
         data/cache/ngafid/_progress.jsonl                    (one line per finished flight)
         data/cache/ngafid.manifest.json                      (at the end: checksums and counts)

The script resumes where it stopped.
  * A flight is done when its line is in _progress.jsonl and its file has the recorded size.
  * Each file is written to <name>.tmp, flushed to disk, then renamed. A stop never leaves half a file under its real name.
  * A part is skipped when all its benchmark flights are done. Run the same command again after any stop.
  * The files hold only parquet values. Nothing is changed (P2.1: float32, NaN where missing, rows in timestep order).

Disk: the script stops, with the progress saved, when less than --stop-free-gb is free on the cache disk.
The cache directory must be outside the repository (a symlink into /opt/fleetstate-data). The script checks this.

R14: for HOLDOUT flights the script records rows, bytes, checksum, and the structure of `timestep` only.
It computes no sensor statistics for them. The statistics in the manifest cover DEV flights only.

Run from the repository root:

    python scripts/build_ngafid_cache.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ngafid as ng  # noqa: E402
from data.stats import write_json_atomic  # noqa: E402

PROGRESS = "_progress.jsonl"
GB = 1 << 30


class Stop(Exception):
    """A condition under which the script must not go on. The message says what to do."""


def say(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ guards
def check_cache_dir(cache_dir, root, require_outside_repo=True):
    """Return the real directory behind `cache_dir`. Stop when it is missing, or inside the repository."""
    cache_dir = Path(cache_dir)
    if not (cache_dir.exists() or cache_dir.is_symlink()):
        base = Path(os.path.realpath(Path(root) / "data" / "raw" / "ngafid")).parent
        target = base / "cache" / "ngafid"
        raise Stop(
            f"{cache_dir} does not exist. The cache is big and belongs outside the repository.\n"
            f"Make it with these two commands (change the first path if you want another place), then run this script again:\n"
            f"  mkdir -p {target}\n"
            f"  ln -s {target} {cache_dir}"
        )
    real = Path(os.path.realpath(cache_dir))
    if not real.exists():
        try:
            real.mkdir(parents=True)
        except OSError as e:
            raise Stop(f"{cache_dir} points to {real}, which does not exist and cannot be made: {e}")
    if not real.is_dir():
        raise Stop(f"{real} is not a directory")
    if require_outside_repo:
        try:
            real.relative_to(Path(os.path.realpath(root)))
        except ValueError:
            pass
        else:
            raise Stop(
                f"{cache_dir} resolves to {real}, inside the repository. The cache holds several GB.\n"
                f"Make it a symlink to a directory outside the repository, or pass --allow-inside-repo."
            )
    return real


def free_bytes(path):
    return shutil.disk_usage(path).free


# ------------------------------------------------------------------------------------------------ progress file
def read_progress(cache_dir):
    """{master_index: record}. A partial last line (a stop during the append) is dropped. Any other bad line stops the script."""
    p = Path(cache_dir) / PROGRESS
    recs = {}
    if not p.exists():
        return recs
    text = p.read_text(encoding="utf-8")
    lines = text.split("\n")
    good, bad_tail = [], False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            int(rec["id"])
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            if all(not later.strip() for later in lines[i + 1 :]):
                bad_tail = True
                break
            raise Stop(f"{p}: line {i + 1} is not a valid record and it is not the last line. Not changed. Look at the file.")
        good.append(line)
        recs[int(rec["id"])] = rec
    if bad_tail or (text and not text.endswith("\n")):
        ng.write_bytes_atomic(p, ("\n".join(good) + ("\n" if good else "")).encode("utf-8"))
    return recs


def append_progress(cache_dir, records):
    if not records:
        return
    p = Path(cache_dir) / PROGRESS
    with open(p, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def validated_done(cache_dir, recs):
    """Keep the records whose file exists with the recorded size. The others are done again."""
    ok, redo = {}, []
    for mi, r in recs.items():
        f = ng.cache_path(mi, cache_dir)
        try:
            size = f.stat().st_size
        except OSError:
            redo.append(mi)
            continue
        if size != r["bytes"]:
            redo.append(mi)
        else:
            ok[mi] = r
    return ok, redo


# ------------------------------------------------------------------------------------------------ one flight
def flight_record(mi, x, ts, info, data, part_name, is_dev):
    rec = {
        "id": int(mi),
        "part": part_name,
        "rows": int(x.shape[0]),
        "bytes": len(data),
        "sha256": ng.sha256_bytes(data),
        "ts_first": info["ts_first"],
        "ts_contig": info["ts_contiguous"],
        "ts_dup": info["ts_duplicate"],
        "dev": bool(is_dev),
    }
    if is_dev:  # R14: sensor statistics for DEV flights only
        rec["nan"] = np.isnan(x).sum(axis=0).astype(int).tolist()
        rec["inf"] = int(np.isinf(x).sum())
    return rec


# ------------------------------------------------------------------------------------------------ the build
def build(
    *,
    parquet_dir=None,
    cache_dir=None,
    manifest_path=None,
    header_path=None,
    splits_path=None,
    channels_path=None,
    root=None,
    min_free_start_gb=8.0,
    stop_free_gb=2.0,
    require_outside_repo=True,
    log=say,
):
    """Build or resume the cache. Return the manifest dict when the cache is complete."""
    root = Path(root or ROOT)
    cache_dir = Path(cache_dir or ng.CACHE_DIR)
    manifest_path = Path(manifest_path or ng.MANIFEST_JSON)
    splits_path = Path(splits_path or ng.SPLITS_JSON)
    channels_path = Path(channels_path or ng.CHANNELS_YAML)
    parquet_dir = Path(parquet_dir or ng.PARQUET_DIR)
    header_path = Path(header_path or ng.HEADER_CSV)

    real = check_cache_dir(cache_dir, root, require_outside_repo)
    free = free_bytes(real)
    if free < min_free_start_gb * GB:
        raise Stop(f"only {free / GB:.1f} GB free on the cache disk ({real}). The cache needs about 5 GB. Free {min_free_start_gb:.0f} GB first.")

    names, _ = ng.load_channels(channels_path)
    splits = ng.load_splits(splits_path)
    headers = ng.load_header(header_path, splits)  # checks the header checksum
    bench = ng.benchmark_ids(splits)
    wanted, dev = set(bench), set(int(i) for i in splits["dev"])
    parts = ng.list_parts(parquet_dir)

    recs = read_progress(cache_dir)
    done, redo = validated_done(cache_dir, recs)
    stale = [m for m in done if m not in wanted]
    if stale:
        raise Stop(f"{PROGRESS} lists {len(stale)} flights that are not benchmark flights (first: {stale[:5]}). Wrong cache directory?")
    log(f"{len(bench)} benchmark flights ({len(dev)} DEV, {len(bench) - len(dev)} HOLDOUT). {len(parts)} parquet parts.")
    log(f"already done: {len(done)}" + (f"   to redo (file missing or wrong size): {len(redo)}" if redo else ""))
    for m in redo:
        recs.pop(m, None)

    t0 = time.time()
    n_start = len(done)
    try:
        for pi, part in enumerate(parts):
            ids = [int(i) for i in ng.part_flight_ids(part)]
            mine = [i for i in ids if i in wanted]
            if not mine:
                continue
            for i in mine:
                if i in done and done[i]["part"] != part.name:
                    raise Stop(f"flight {i} is in {done[i]['part']} and in {part.name}. A flight must be in one part. Stop.")
            todo = [i for i in mine if i not in done]
            if not todo:
                continue
            if free_bytes(real) < stop_free_gb * GB:
                raise Stop(
                    f"less than {stop_free_gb:.0f} GB free on the cache disk. Progress is saved ({len(done)} flights). "
                    f"Free space, then run this script again."
                )
            flights = ng.read_part_flights(part, names, wanted=set(todo))
            if set(flights) != set(todo):
                raise Stop(f"{part.name}: read {len(flights)} flights, expected {len(todo)}")
            batch = []
            for mi in sorted(flights):
                x, ts, info = flights[mi]
                data = ng.npz_bytes(x, ts)
                ng.write_bytes_atomic(ng.cache_path(mi, cache_dir), data)
                batch.append(flight_record(mi, x, ts, info, data, part.name, mi in dev))
            append_progress(cache_dir, batch)
            for r in batch:
                done[r["id"]] = r
            el = time.time() - t0
            rate = (len(done) - n_start) / max(el, 1e-9)
            eta = (len(bench) - len(done)) / rate if rate > 0 else float("nan")
            log(f"part {pi + 1}/{len(parts)} {part.name}: +{len(batch)} flights. done {len(done)}/{len(bench)}. {rate:.1f} flights/s. ETA {eta / 60:.1f} min")
    except KeyboardInterrupt:
        raise Stop(f"stopped by you. Progress is saved ({len(done)} of {len(bench)} flights). Run the same command to resume.")

    missing = sorted(wanted - set(done))
    if missing:
        raise Stop(f"{len(missing)} benchmark flights are in no parquet part (first: {missing[:10]}). No manifest written.")

    return finalize(
        done=done, headers=headers, names=names, splits=splits, parts=parts, cache_dir=cache_dir, manifest_path=manifest_path,
        header_path=header_path, splits_path=splits_path, channels_path=channels_path, parquet_dir=parquet_dir, root=root, log=log,
    )


# ------------------------------------------------------------------------------------------------ the manifest
def _rel(path, root):
    try:
        return str(Path(path).absolute().relative_to(Path(root).absolute()))
    except ValueError:
        return str(path)


def finalize(*, done, headers, names, splits, parts, cache_dir, manifest_path, header_path, splits_path, channels_path, parquet_dir, root, log=say):
    log("checking every file against its checksum ...")
    ids = sorted(done)

    def rehash(mi):
        return mi, ng.sha256_file(ng.cache_path(mi, cache_dir))

    bad = []
    with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 2))) as ex:
        for mi, h in ex.map(rehash, ids):
            if h != done[mi]["sha256"]:
                bad.append(mi)
    if bad:
        # The records of these flights are removed. The next run writes the files again (it overwrites them).
        keep = [json.dumps(done[i], separators=(",", ":")) for i in ids if i not in set(bad)]
        ng.write_bytes_atomic(Path(cache_dir) / PROGRESS, ("\n".join(keep) + ("\n" if keep else "")).encode("utf-8"))
        raise Stop(
            f"{len(bad)} files differ from their recorded checksum (first: {bad[:5]}). Their records are removed from {PROGRESS}. "
            f"Run this script again: it writes those flights again. No manifest written."
        )

    part_names = sorted({done[i]["part"] for i in ids}, key=ng.natural_key)
    part_idx = {n: k for k, n in enumerate(part_names)}
    dev_recs = [done[i] for i in ids if done[i]["dev"]]
    n_ch = len(names)
    nan_tot = np.zeros(n_ch, dtype=np.int64)
    rows_dev = 0
    for r in dev_recs:
        nan_tot += np.asarray(r["nan"], dtype=np.int64)
        rows_dev += r["rows"]
    ts_first = {}
    for i in ids:
        v = done[i]["ts_first"]
        ts_first[str(v)] = ts_first.get(str(v), 0) + 1
    mismatch = [i for i in ids if done[i]["rows"] != headers[i].length]

    manifest = {
        "schema": ng.MANIFEST_SCHEMA,
        "cache_format": ng.CACHE_FORMAT,
        "cache_dir": _rel(cache_dir, root),
        "parquet_dir": _rel(parquet_dir, root),
        "channels": list(names),
        "channels_yaml_sha256": ng.sha256_file(channels_path),
        "header": {"path": _rel(header_path, root), "sha256": ng.sha256_file(header_path)},
        "splits": {"path": _rel(splits_path, root), "sha256": ng.sha256_file(splits_path)},
        "n_flights": len(ids),
        "n_dev": len(dev_recs),
        "n_holdout": len(ids) - len(dev_recs),
        "n_rows": int(sum(done[i]["rows"] for i in ids)),
        "bytes": int(sum(done[i]["bytes"] for i in ids)),
        "structure": {
            "ts_first_value_counts": ts_first,
            "n_ts_not_contiguous": int(sum(not done[i]["ts_contig"] for i in ids)),
            "n_ts_duplicate": int(sum(bool(done[i]["ts_dup"]) for i in ids)),
            "n_rows_differ_from_header_length": len(mismatch),
            "rows_differ_from_header_length_first_ids": mismatch[:20],
        },
        "dev_sensor_stats": {
            "note": "DEV flights only (R14). A cell is missing when it is NaN or null in the parquet file.",
            "n_rows": int(rows_dev),
            "n_missing_per_channel": nan_tot.tolist(),
            "missing_rate_per_channel": [float(v) / max(rows_dev, 1) for v in nan_tot],
            "n_inf": int(sum(r["inf"] for r in dev_recs)),
        },
        "parts": part_names,
        "flights": {str(i): [done[i]["rows"], done[i]["bytes"], done[i]["sha256"], part_idx[done[i]["part"]]] for i in ids},
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def summary_lines(m):
    s, d = m["structure"], m["dev_sensor_stats"]
    L = [
        f"flights {m['n_flights']} (DEV {m['n_dev']}, HOLDOUT {m['n_holdout']})   rows {m['n_rows']}   cache {m['bytes'] / GB:.2f} GB",
        f"timestep: not contiguous in {s['n_ts_not_contiguous']} flights, a repeated value in {s['n_ts_duplicate']}, first value counts {s['ts_first_value_counts']}",
        f"rows differ from header flight_length in {s['n_rows_differ_from_header_length']} flights" + (f" (first {s['rows_differ_from_header_length_first_ids']})" if s["n_rows_differ_from_header_length"] else ""),
        f"DEV: {d['n_inf']} inf values. Missing rate per channel:",
    ]
    for n, r in zip(m["channels"], d["missing_rate_per_channel"]):
        L.append(f"   {n:10s} {100 * r:6.2f} %")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", default=str(ng.PARQUET_DIR))
    ap.add_argument("--cache-dir", default=str(ng.CACHE_DIR))
    ap.add_argument("--manifest", default=str(ng.MANIFEST_JSON))
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="free space needed at the start")
    ap.add_argument("--stop-free-gb", type=float, default=2.0, help="stop (progress saved) below this free space")
    ap.add_argument("--allow-inside-repo", action="store_true")
    a = ap.parse_args()
    try:
        m = build(
            parquet_dir=a.parquet_dir,
            cache_dir=a.cache_dir,
            manifest_path=a.manifest,
            min_free_start_gb=a.min_free_gb,
            stop_free_gb=a.stop_free_gb,
            require_outside_repo=not a.allow_inside_repo,
        )
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)
    say("\n".join(summary_lines(m)))
    say(f"manifest: {a.manifest}")


if __name__ == "__main__":
    main()
