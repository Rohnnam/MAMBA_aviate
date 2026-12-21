#!/usr/bin/env python
"""P10.1, the end. The weights of the two final models in a tracked folder, and the weights manifest (DEC-74 (i), DEC-75).

    python scripts/p10_weights.py            print what the two final runs say. Writes nothing.
    python scripts/p10_weights.py --write    copy runs/P10_<key>_alldev_s0/final.pt to weights/ and write weights/MANIFEST.json. Written once (R7).
    python scripts/p10_weights.py --check    weights/ equals its manifest, and the manifest equals the statistics file and the epochs file. Needs no run folder.

--write stops unless each runs/P10_<key>_alldev_s0/final.json says: not a smoke run, the key and run id, seed 0, epochs equal to docs/results/P10_epochs.json,
epochs_run equal to epochs, no early stop, no validation record, the statistics hash of data/stats/ngafid_alldev.json as it is now, the hash and size of final.pt as they
are now, a save-and-load error of at most 1.0e-6. The two runs must agree on the number of flights. A file of more than 20 MiB is not copied.
A weights file or a manifest that exists must equal what this script would make, else it stops. A cut-off run is finished by running it again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("Fstar", "A0")
RUN_ID = "P10_{key}_alldev_s0"
WEIGHTS = {"Fstar": "weights/fstar_alldev_s0.pt", "A0": "weights/a0_alldev_s0.pt"}
MANIFEST = "weights/MANIFEST.json"
EPOCHS_FILE = "docs/results/P10_epochs.json"
STATS_FILE = "data/stats/ngafid_alldev.json"
SCHEMA = "p10_weights_manifest/1"
FINAL_SCHEMA = "p10_final/1"
RELOAD_TOL = 1.0e-6  # the limit of train/train_p10.py (a check of the save and load; not a PLAN gate)
MAX_BYTES = 20 * 1024 * 1024  # a guard against copying something that is not a weights file
NO_VALIDATION = "No validation set (DEC-74 (d)): there is no metric of these models. The HOLDOUT is sealed until P11.1."
FROM_FINAL = ("model", "n_params", "lr", "batch_size", "steps", "train_loss_first_epoch", "train_loss_last_epoch", "train_gpu_hours", "peak_gpu_mb", "reload_check_rel_err")
FACTS = ("state_tensors", "state_values", "state_dtypes")


class Stop(Exception):
    """A condition that stops the script. main() prints it as STOP and returns 1."""


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_json(path, what):
    path = Path(path)
    if not path.is_file():
        raise Stop(f"{path} is missing ({what}).")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Stop(f"{path} is not valid JSON ({e}).")


def tensor_facts(path):
    """Load a weights file the safe way and describe it. Stops unless it is a non-empty dict of tensors with finite floating values."""
    import torch

    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # a damaged or foreign file
        raise Stop(f"{path} cannot be loaded as a state dict ({type(e).__name__}: {str(e)[:120]}).")
    if not isinstance(sd, dict) or not sd or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        raise Stop(f"{path} is not a state dict of tensors.")
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        raise Stop(f"{path} has values that are not finite in: {', '.join(bad[:3])}.")
    return {"state_tensors": len(sd), "state_values": int(sum(v.numel() for v in sd.values())), "state_dtypes": sorted({str(v.dtype) for v in sd.values()})}


# ---------------------------------------------------------------------------------------------- the runs
def read_final(root, key, epochs, stats_sha):
    rid = RUN_ID.format(key=key)
    d = Path(root) / "runs" / rid
    f = d / "final.json"
    if not f.is_file():
        raise Stop(f"{f} is missing. The final fit of {key} is not complete (the P10 run script, scripts/run_p10.sh at tag v1.0.1).")
    r = load_json(f, "final.json")

    def need(cond, what):
        if not cond:
            raise Stop(f"{f}: {what}")

    need(r.get("schema") == FINAL_SCHEMA, f"schema is {r.get('schema')!r}, expected {FINAL_SCHEMA!r}.")
    need(r.get("smoke") is False, "is the record of a smoke run, not of a model.")
    need(r.get("key") == key and r.get("run_id") == rid, f"key {r.get('key')!r} / run id {r.get('run_id')!r}, expected {key!r} / {rid!r}.")
    need(_int(r.get("seed")) and r["seed"] == 0, f"seed is {r.get('seed')!r}, expected 0 (AMD-3).")
    need(_int(r.get("epochs")) and r["epochs"] == epochs, f"epochs is {r.get('epochs')!r}, {EPOCHS_FILE} says {epochs}.")
    need(_int(r.get("epochs_run")) and r["epochs_run"] == epochs, f"epochs_run is {r.get('epochs_run')!r}, expected {epochs}.")
    need(r.get("early_stop") is False and r.get("val") is None, "early_stop or val is set; the final fits have no validation set (DEC-74 (d)).")
    need(r.get("weights_file") == "final.pt", f"weights_file is {r.get('weights_file')!r}, expected 'final.pt'.")
    need(r.get("stats_sha256") == stats_sha, f"its statistics hash is not that of {STATS_FILE} as it is now.")
    need(isinstance(r.get("model"), str) and r["model"], "model is missing.")
    for k in ("n_params", "n_flights", "steps", "batch_size"):
        need(_int(r.get(k)) and r[k] >= 1, f"{k} is {r.get(k)!r}, expected a whole number of 1 or more.")
    for k in ("lr", "train_loss_first_epoch", "train_loss_last_epoch", "train_gpu_hours", "peak_gpu_mb", "reload_check_rel_err"):
        need(_num(r.get(k)), f"{k} is {r.get(k)!r}, expected a finite number.")
    need(0 <= r["reload_check_rel_err"] <= RELOAD_TOL, f"the save-and-load error is {r['reload_check_rel_err']!r}, the limit is {RELOAD_TOL:.0e}.")
    pt = d / "final.pt"
    need(pt.is_file(), "final.pt is missing next to it.")
    need(pt.stat().st_size == r.get("weights_bytes"), f"final.pt has {pt.stat().st_size} bytes; final.json says {r.get('weights_bytes')!r}.")
    need(pt.stat().st_size <= MAX_BYTES, f"final.pt has {pt.stat().st_size} bytes; the limit is {MAX_BYTES}.")
    need(sha256_file(pt) == r.get("weights_sha256"), "the sha256 of final.pt is not the one in final.json (the file changed after the fit).")
    return r, pt


def build(root):
    """(manifest, {key: path of final.pt}). Stops on any deviation. Nothing is written."""
    root = Path(root)
    ep = load_json(root / EPOCHS_FILE, "the epoch count, P10.2")
    epochs = ep.get("epochs")
    if not _int(epochs) or epochs < 1:
        raise Stop(f"{EPOCHS_FILE}: epochs is {epochs!r}.")
    stats = root / STATS_FILE
    if not stats.is_file():
        raise Stop(f"{stats} is missing.")
    stats_sha = sha256_file(stats)
    models, srcs, flights = {}, {}, set()
    for key in KEYS:
        r, pt = read_final(root, key, epochs, stats_sha)
        facts = tensor_facts(pt)
        if facts["state_values"] < r["n_params"]:
            raise Stop(f"{pt}: the file has {facts['state_values']} values, fewer than the {r['n_params']} parameters of the model.")
        flights.add(r["n_flights"])
        models[key] = {"run_id": r["run_id"], "file": WEIGHTS[key], "sha256": r["weights_sha256"], "bytes": r["weights_bytes"],
                       **{k: r[k] for k in FROM_FINAL}, **facts}
        srcs[key] = pt
    if len(flights) != 1:
        raise Stop(f"the two runs trained on different numbers of flights: {sorted(flights)}.")
    manifest = {
        "schema": SCHEMA, "decision": "DEC-74 (i), DEC-75", "seed": 0, "epochs": epochs,
        "epochs_file": EPOCHS_FILE, "epochs_file_sha256": sha256_file(root / EPOCHS_FILE),
        "stats_file": STATS_FILE, "stats_sha256": stats_sha, "n_flights": flights.pop(),
        "validation": NO_VALIDATION, "models": models,
    }
    return manifest, srcs


# ---------------------------------------------------------------------------------------------- write and check
def _copy_atomic(src, dst):
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as a, open(tmp, "wb") as b:
        shutil.copyfileobj(a, b)
        b.flush()
        os.fsync(b.fileno())
    os.replace(tmp, dst)


def _write_json_atomic(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write(root, log=print):
    root = Path(root)
    manifest, srcs = build(root)
    for key in KEYS:
        dst = root / WEIGHTS[key]
        want = manifest["models"][key]["sha256"]
        if dst.exists():
            if sha256_file(dst) != want:
                raise Stop(f"{dst} exists and differs from {srcs[key]}. Not touched.")
            log(f"{WEIGHTS[key]}: there already, equal to final.pt.")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        _copy_atomic(srcs[key], dst)
        if sha256_file(dst) != want:
            dst.unlink()
            raise Stop(f"{dst}: the copy differs from final.pt. The copy was removed.")
        log(f"{WEIGHTS[key]}: copied ({dst.stat().st_size} bytes).")
    m = root / MANIFEST
    if m.exists():
        if load_json(m, "the manifest") != manifest:
            raise Stop(f"{m} exists and differs from what the two runs give. It is written once (R7). Not touched.")
        log(f"{MANIFEST}: there already, equal.")
    else:
        _write_json_atomic(m, manifest)
        log(f"{MANIFEST}: written.")
    check(root, log=log)
    return manifest


def check(root, log=print):
    root = Path(root)
    m = root / MANIFEST
    man = load_json(m, "the weights manifest; run scripts/p10_weights.py --write")
    if man.get("schema") != SCHEMA or sorted((man.get("models") or {}).keys()) != sorted(KEYS):
        raise Stop(f"{m}: not a {SCHEMA} manifest of the models {list(KEYS)}.")
    ep = root / EPOCHS_FILE
    if not ep.is_file() or sha256_file(ep) != man.get("epochs_file_sha256"):
        raise Stop(f"{EPOCHS_FILE} is not the file that the manifest names (missing or changed).")
    if load_json(ep, "the epoch count").get("epochs") != man.get("epochs"):
        raise Stop(f"{EPOCHS_FILE}: epochs differs from the manifest.")
    st = root / STATS_FILE
    if not st.is_file() or sha256_file(st) != man.get("stats_sha256"):
        raise Stop(f"{STATS_FILE} is not the file that the manifest names (missing or changed).")
    for key in KEYS:
        e = man["models"][key]
        f = root / WEIGHTS[key]
        if e.get("file") != WEIGHTS[key] or not f.is_file():
            raise Stop(f"{WEIGHTS[key]} is missing or is not the file that the manifest names for {key}.")
        if f.stat().st_size != e.get("bytes") or sha256_file(f) != e.get("sha256"):
            raise Stop(f"{WEIGHTS[key]}: size or sha256 differs from the manifest.")
        facts = tensor_facts(f)
        if any(facts[k] != e.get(k) for k in FACTS) or facts["state_values"] < e.get("n_params", 0):
            raise Stop(f"{WEIGHTS[key]}: the tensors differ from what the manifest says ({facts}).")
        fj = root / "runs" / RUN_ID.format(key=key) / "final.json"
        if fj.is_file() and load_json(fj, "final.json").get("weights_sha256") != e["sha256"]:
            raise Stop(f"{fj}: its weights hash is not the one in the manifest.")
        log(f"{key}: {WEIGHTS[key]} equals the manifest (sha256 {e['sha256'][:16]}, {e['bytes']} bytes, {e['state_tensors']} tensors, {e['state_values']} values).")
    log(f"{MANIFEST}: equals the statistics file and the epochs file ({man['epochs']} epochs, {man['n_flights']} flights).")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.write:
            write(ROOT)
        elif a.check:
            check(ROOT)
        else:
            man, _ = build(ROOT)
            for key, e in man["models"].items():
                print(f"{key:6s} {e['run_id']}  {e['model']}  {e['n_params']} parameters  {man['epochs']} epochs  {e['train_gpu_hours']:.2f} GPU h  "
                      f"loss {e['train_loss_first_epoch']:.4f} -> {e['train_loss_last_epoch']:.4f}  sha256 {e['sha256'][:16]}  {e['bytes']} bytes")
            print("Nothing written (use --write).")
    except Stop as e:
        print(f"STOP: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
