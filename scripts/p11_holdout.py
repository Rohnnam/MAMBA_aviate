#!/usr/bin/env python
"""P11.1. The one-time evaluation of the two final models on the HOLDOUT (DEC-88). The first and only time the HOLDOUT is opened (R14).

    python scripts/p11_holdout.py --check       read-only. Files, locks, hashes, the two models load with their parameter counts. No HOLDOUT flight is read.
    python scripts/p11_holdout.py --status      what is on disk (the attempt record, the caches, the results). Reads no flight.
    python scripts/p11_holdout.py --dry-run     the whole job on DEV_N evenly spaced DEV flights, writing only to runs/P11_dryrun/. The final models were trained on
                                                these flights, so the numbers are NOT a result. It checks that the job runs, and nothing else.
    python scripts/p11_holdout.py --run --open-holdout-once
                                                the real job. Writes runs/P11_holdout/attempt.json first, then opens the HOLDOUT flights (predefined fold 0).
                                                A cut-off run is finished by the same command. Once docs/results/P11_holdout.json exists it refuses to run
                                                again (R7, R8; a defect found afterwards is FB11.1, PLAN 5.3, and needs the unlock procedure).

What it measures (all with the models and settings that are locked; nothing is chosen here after a number exists):
  E1 for F* and for A0 (AUROC, balanced accuracy, F1 at 0.5 on all flights; macro-F1 and accuracy of the issue head on the true before-flights), from the fp32 pass.
  The conformal sets of grounding/calibration.json (frozen quantiles) for F*: coverage, mean size, share of empty and single sets (LAC for the flag, randomized APS for the issue class).
  The clean audit of DEC-65 for F*: the binary-task class audit and the issue-class audits with the locked thresholds, the status of every flight, the counts of the statuses.
One seed (AMD-3), no spread. The HOLDOUT has one group (the predefined fold), so the average over groups is the flight-level number.
Stage A (GPU, resumable): raw outputs of the models, the attribution of every flight, the flight table and the DTW table. It prints no metric.
Stage B (CPU, NumPy): every number, from the cache. It writes docs/results/P11_holdout.{json,md} and P11_holdout_flights.csv, and only then prints the numbers.
Exit codes: 0 ok, 1 a check or the run failed (nothing final written), 2 stopped by a guard or a usage problem.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "p11_holdout/1"
DEC = "DEC-88"
RUN_DIR = "runs/P11_holdout"
DRY_DIR = "runs/P11_dryrun"
ATTEMPT = "attempt.json"
OUT_JSON = "docs/results/P11_holdout.json"
OUT_MD = "docs/results/P11_holdout.md"
OUT_CSV = "docs/results/P11_holdout_flights.csv"
OUTPUTS = (OUT_JSON, OUT_MD, OUT_CSV)
THRESHOLDS = "configs/audit_thresholds.yaml"
MANIFEST = "weights/MANIFEST.json"
STATS = "data/stats/ngafid_alldev.json"
CALIBRATION = "grounding/calibration.json"
SPLITS = "data/splits/ngafid_splits.json"
CLEAN = "docs/results/P8_clean.json"
DEV_TABLE_DIR = "runs/P8_cache"
KEYS = ("Fstar", "A0")
SEED = 0
FWD_BATCH = 16
IG_CHUNK = 4
DRY_N = 300
WILSON_Z = 1.959963984540054
STATUS_ORDER = ("VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE")
FP_KEYS = ("script_sha256", "weights_fstar_sha256", "weights_a0_sha256", "manifest_sha256", "stats_sha256", "thresholds_sha256", "calibration_sha256", "splits_sha256", "holdout_ids_sha256")


class Stop(Exception):
    """A condition that stops the script. main() prints it as STOP and returns `code`."""

    def __init__(self, msg, code=2):
        super().__init__(msg)
        self.code = code


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_ids(ids):
    return hashlib.sha256(np.asarray(sorted(int(i) for i in ids), dtype=np.int64).tobytes()).hexdigest()


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def silent(*a, **k):
    return None


# ------------------------------------------------------------------------------------------------ small statistics
def wilson(k, n, z=WILSON_Z):
    """The Wilson interval of a proportion k/n. It treats the flights as independent, which they need not be (one aircraft can fly many of them)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _f(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# ------------------------------------------------------------------------------------------------ the guard and the files
def read_lock_entries(root):
    from audit import run_clean as rc

    return rc.read_lock_entries(root)


def lock_status(root, rel):
    """'locked' (a lock file lists the file with its hash now), 'unlisted', or raises Stop when it is listed with another hash."""
    p = Path(root) / rel
    if not p.is_file():
        raise Stop(f"{rel} is missing.")
    sha = sha256_file(p)
    mine = [e for e in read_lock_entries(root) if e[2] == rel]
    if not mine:
        return "unlisted"
    if not any(e[1] == sha for e in mine):
        raise Stop(f"{rel} is listed in {mine[0][0]} with another hash than the file has now (file {sha[:16]}, lock {mine[0][1][:16]}). It changed since the lock.")
    return "locked"


def load_json(path, what):
    path = Path(path)
    if not path.is_file():
        raise Stop(f"{path} is missing ({what}).")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Stop(f"{path} is not valid JSON ({e}).")


def read_calibration(root):
    """The frozen quantiles of grounding/calibration.json (P9). Stops unless the record is as DEC-69 says."""
    c = load_json(Path(root) / CALIBRATION, "the frozen conformal quantiles")
    try:
        ng_ = c["ngafid"]
        out = {"alpha": float(c["alpha"]), "lac_qhat": float(ng_["lac_binary"]["qhat"]), "aps_qhat": float(ng_["aps_issue"]["qhat"]), "u_seed": int(ng_["aps_issue"]["u_seed"]),
               "randomized": bool(ng_["aps_issue"]["randomized"]), "dev_coverage": {k: float(ng_["empirical_coverage_dev_leave_one_fold_out"][k]) for k in ("lac_binary", "aps_issue")}}  # the record also holds a "note" text: only the two numbers are taken
    except (KeyError, TypeError, ValueError) as e:
        raise Stop(f"{CALIBRATION}: cannot be read ({type(e).__name__}: {e}).")
    if out["u_seed"] != SEED or out["randomized"] is not True:
        raise Stop(f"{CALIBRATION}: the issue sets must be randomized with u_seed 0 (DEC-69).")
    for k in ("lac_qhat", "aps_qhat"):
        if not (math.isfinite(out[k]) and 0.0 <= out[k] <= 1.0):
            raise Stop(f"{CALIBRATION}: {k} is {out[k]!r}, a number in 0 to 1 is expected.")
    return out


def read_manifest(root):
    man = load_json(Path(root) / MANIFEST, "the weights manifest")
    try:
        files = {k: man["models"][k] for k in KEYS}
        for k in KEYS:
            files[k]["file"], files[k]["sha256"], files[k]["n_params"]
    except (KeyError, TypeError) as e:
        raise Stop(f"{MANIFEST}: has no entry for both models ({type(e).__name__}: {e}).")
    if man.get("stats_sha256") != sha256_file(Path(root) / STATS):
        raise Stop(f"{STATS}: its sha256 is not stats_sha256 of {MANIFEST}.")
    return man, files


def fingerprint(root, holdout_ids):
    root = Path(root)
    man, files = read_manifest(root)
    return {
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "weights_fstar_sha256": files["Fstar"]["sha256"], "weights_a0_sha256": files["A0"]["sha256"],
        "manifest_sha256": sha256_file(root / MANIFEST), "stats_sha256": sha256_file(root / STATS),
        "thresholds_sha256": sha256_file(root / THRESHOLDS), "calibration_sha256": sha256_file(root / CALIBRATION),
        "splits_sha256": sha256_file(root / SPLITS), "holdout_ids_sha256": sha256_ids(holdout_ids),
    }


def begin_attempt(root, fp, resume_after_fix=False, log=print):
    """The one-time guard. Written before any HOLDOUT flight is opened. Returns (record, resumed).

    docs/results/P11_holdout.json exists -> Stop (the evaluation was made). An attempt record exists -> the run is finished (resumed) if the fingerprint is the same;
    another script is accepted only with --resume-after-fix, only if no result exists, and only if nothing but the script changed. The change is written into the record.
    """
    root = Path(root)
    if (root / OUT_JSON).exists():
        raise Stop(f"{OUT_JSON} exists. The HOLDOUT was evaluated once and is not evaluated again (R7, R8, R14). If a defect was found after the result, that is FB11.1 "
                   f"(PLAN 5.3): the unlock procedure and a new DEC come first. Do not delete any file. Tell Claude.")
    path = root / RUN_DIR / ATTEMPT
    if not path.exists():
        rec = {"schema": "p11_attempt/1", "decision": DEC, "started_utc": now_utc(), "fingerprint": fp, "script_changes": [], "python": platform.python_version(),
               "platform": platform.platform()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8") as f:
            f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        log(f"attempt record written: {RUN_DIR}/{ATTEMPT}")
        return rec, False
    rec = load_json(path, "the attempt record")
    old = rec.get("fingerprint", {})
    diff = {k: [old.get(k), fp.get(k)] for k in FP_KEYS if old.get(k) != fp.get(k)}
    if not diff:
        log(f"attempt record found ({rec.get('started_utc')}): the run is finished from its caches.")
        return rec, True
    only_script = set(diff) == {"script_sha256"}
    if not (only_script and resume_after_fix):
        what = ", ".join(sorted(diff))
        extra = "" if not only_script else " Only the script changed; if no number has been seen, --resume-after-fix accepts that and writes it into the record."
        raise Stop(f"{RUN_DIR}/{ATTEMPT} exists and differs from the files now ({what}).{extra} Nothing is changed. Tell Claude.")
    rec["script_changes"].append({"utc": now_utc(), "script_sha256": [old.get("script_sha256"), fp["script_sha256"]]})
    rec["fingerprint"]["script_sha256"] = fp["script_sha256"]
    write_atomic(path, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    log("attempt record found; the script is another one than at the start and --resume-after-fix was given. The change is written into the record.")
    return rec, True


# ------------------------------------------------------------------------------------------------ the checks that read no flight
def precheck(root, log=print, load_models=True):
    """Everything that can be checked without reading a flight. Returns a dict of what was found. Raises Stop."""
    from audit import run_clean as rc

    root = Path(root)
    lock = rc.require_locked_thresholds(root)
    status = {rel: lock_status(root, rel) for rel in (CALIBRATION, MANIFEST, STATS, SPLITS)}
    cal = read_calibration(root)
    man, files = read_manifest(root)
    for k in KEYS:
        wp = root / files[k]["file"]
        if not wp.is_file():
            raise Stop(f"{files[k]['file']} is missing.")
        if sha256_file(wp) != files[k]["sha256"]:
            raise Stop(f"{files[k]['file']}: its sha256 differs from {MANIFEST}.")
    clean = load_json(root / CLEAN, "the DEV clean audit (the sigmas and the reference)")
    if not clean.get("ok"):
        raise Stop(f"{CLEAN} does not say ok.")
    if (root / OUT_JSON).exists():
        raise Stop(f"{OUT_JSON} exists. The HOLDOUT was evaluated already.")
    listed = {e[2] for e in read_lock_entries(root)}
    locked_out = [o for o in OUTPUTS if o in listed]
    if locked_out:
        raise Stop(f"{', '.join(locked_out)} is in a lock file. A locked result is not written again (R7).")
    from data import ngafid as ng

    store = ng.NgafidStore()
    hold = sorted(int(i) for i in store.holdout)
    dev = sorted(int(i) for i in store.dev)
    if not hold or set(hold) & set(dev):
        raise Stop("the splits file has no HOLDOUT flights, or HOLDOUT and DEV overlap.")
    missing = [mi for mi in hold if not ng.cache_path(mi, store.cache_dir).is_file()] if hasattr(ng, "cache_path") else []
    if missing:
        raise Stop(f"{len(missing)} cache files of HOLDOUT flights are missing (first: {missing[:3]}). Run scripts/build_ngafid_cache.py. (Only the existence of the files was looked at.)")
    out = {"thresholds_lock": lock, "lock_status": status, "calibration": {k: v for k, v in cal.items() if k != "dev_coverage"}, "n_holdout": len(hold), "n_dev": len(dev),
           "holdout_ids_sha256": sha256_ids(hold), "n_params": {k: int(files[k]["n_params"]) for k in KEYS}}
    if load_models:
        import torch

        built = build_models(root, store, torch.device("cpu"), files)
        out["n_params_loaded"] = {k: int(sum(p.numel() for p in m.parameters())) for k, m in built.items()}
    log(f"checks passed: thresholds locked ({lock['locked_in']}); weights equal the manifest; frozen quantiles LAC {cal['lac_qhat']:.4f}, APS {cal['aps_qhat']:.4f}; "
        f"{len(hold)} HOLDOUT flights listed (not opened), {len(dev)} DEV flights" + ("; both models load." if load_models else "."))
    return out


def build_models(root, store, device, files=None):
    """{key: model in eval mode on `device`}: the final models of weights/. Stops on a parameter count that differs from the manifest."""
    import torch

    from data.datasets import channel_groups
    from train import train_p10 as tp

    root = Path(root)
    if files is None:
        _, files = read_manifest(root)
    specs = tp.final_specs(root)
    groups = channel_groups(store)
    sizes = {g: len(ix) for g, ix in groups.items()}
    out = {}
    for k in KEYS:
        model = tp.default_build(specs[k]["model"], sizes, "auto")
        try:
            model.load_state_dict(torch.load(root / files[k]["file"], map_location="cpu", weights_only=True))
        except Exception as e:
            raise Stop(f"{files[k]['file']}: the weights do not fit the model {specs[k]['model']} ({type(e).__name__}: {str(e)[:200]})")
        n = int(sum(p.numel() for p in model.parameters()))
        if n != int(files[k]["n_params"]):
            raise Stop(f"{k}: the model has {n} parameters, the manifest says {files[k]['n_params']}.")
        for p in model.parameters():
            p.requires_grad_(False)
        out[k] = model.to(device).eval()
    return out


# ------------------------------------------------------------------------------------------------ the world: what stage A needs
class World:
    """Everything stage A reads, so that the tests can use made-up flights and toy models.

    ids: sorted master indices. ds: dataset (.ids, .item(mi), __getitem__). models: {key: model}. weights_sha: {key: sha256}. groups: {group: index tensor}. device.
    load_raw(mi): float array (T, C), NaN where missing. cols/mean/std: the four channels of the flight table. label_of(mi): 1 before, 0 after.
    sigma_oat, sigma_dur: the DEV values (DEC-59); n_points: DTW_POINTS.
    """

    def __init__(self, *, ids, ds, models, weights_sha, groups, device, load_raw, cols, mean, std, label_of, sigma_oat, sigma_dur, n_points):
        self.ids = [int(i) for i in ids]
        self.ds, self.models, self.weights_sha, self.groups, self.device = ds, models, weights_sha, groups, device
        self.load_raw, self.cols, self.mean, self.std, self.label_of = load_raw, cols, mean, std, label_of
        self.sigma_oat, self.sigma_dur, self.n_points = float(sigma_oat), float(sigma_dur), int(n_points)


def real_world(root, ids, holdout_ok, device, log=print):
    """The World of the repository for `ids` (all HOLDOUT, or all DEV for the dry run). holdout_ok is the explicit switch of data.datasets (R14)."""
    from audit import p8_constants as pc
    from audit import p8_flights as pf
    from audit import p8_prep as pp
    from data import ngafid as ng
    from data import stats as st
    from data.datasets import alldev_dataset, channel_groups
    from train.checks import assert_no_holdout

    root = Path(root)
    store = ng.NgafidStore()
    ids = sorted(int(i) for i in ids)
    if holdout_ok:
        bad = [i for i in ids if i not in store.holdout]
        if bad:
            raise Stop(f"{len(bad)} flights of the run are not HOLDOUT flights (first: {bad[0]}).", 1)
    else:
        assert_no_holdout(ids, store)
    man, files = read_manifest(root)
    groups = channel_groups(store)
    ds = alldev_dataset(store, ids, holdout_ok=holdout_ok)
    models = build_models(root, store, device, files)
    s = st.read_stats(ng.STATS_DIR / "ngafid_alldev.json")
    cols = {n: store.channels.index(n) for n in pf.NEEDED}
    mean = {n: float(s["mean"][cols[n]]) for n in pf.NEEDED}
    std = {n: float(s["std"][cols[n]]) for n in pf.NEEDED}
    dev_table = pp.load_table(root, DEV_TABLE_DIR)
    sig = pf.sigmas(dev_table["duration"], std["OAT"])
    clean = load_json(root / CLEAN, "the DEV clean audit")
    for k, v in (("sigma_oat", sig["sigma_oat"]), ("sigma_duration", sig["sigma_duration"])):
        w = clean["sigmas"][k]
        if not math.isclose(float(w), float(v), rel_tol=1e-9, abs_tol=1e-12):
            raise Stop(f"{k} from the DEV flight table is {v!r}; {CLEAN} says {w!r}.", 1)

    def load_raw(mi):
        fl = store.load(mi)
        return np.where(fl.nan_mask, np.nan, fl.x)

    return World(ids=ids, ds=ds, models=models, weights_sha={k: files[k]["sha256"] for k in KEYS}, groups=groups, device=device, load_raw=load_raw, cols=cols, mean=mean, std=std,
                 label_of=lambda mi: int(store.meta(mi).before_after), sigma_oat=sig["sigma_oat"], sigma_dur=sig["sigma_duration"], n_points=int(pc.constants()["DTW_POINTS"]))


# ------------------------------------------------------------------------------------------------ stage A: raw outputs (no metric is computed or printed)
def forward_arrays(model, ds, groups, device, precision, batch_size=FWD_BATCH, need_R=False):
    """Per flight, in the order of ds.ids: fp32 logit and probability, the 19 issue logits, labels and, if need_R, R. The pass of audit.p8_model.forward_all, with R optional."""
    import torch

    from data.datasets import make_loader
    from train import inputs as tin

    model.eval()
    loader = make_loader(ds, batch_size, shuffle=False, num_workers=0)
    cols = {k: [] for k in ("logit", "prob", "issue_logits", "y_binary", "y_class", "master_index")}
    if need_R:
        cols["R"] = []
    with torch.no_grad():
        for batch in loader:
            inp = tin.make_inputs(batch, groups, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(precision == "bf16")):
                out = model(inp)
            lg = out["binary_logit"].float()
            cols["logit"].append(lg.cpu().numpy())
            cols["prob"].append(torch.sigmoid(lg).cpu().numpy())
            cols["issue_logits"].append(out["issue_logits"].float().cpu().numpy())
            if need_R:
                cols["R"].append(out["R"].float().cpu().numpy())
            for k in ("y_binary", "y_class", "master_index"):
                cols[k].append(batch[k].numpy())
    res = {k: np.concatenate(v) for k, v in cols.items()}
    if res["master_index"].tolist() != [int(i) for i in ds.ids]:
        raise RuntimeError("the loader returned the flights in another order than ds.ids")
    return res


def cached_arrays(path, sha, ids, make, log):
    """audit.p8_instances.cached: the arrays in `path` if it belongs to these weights and these flights, else make() and save them."""
    from audit import p8_instances as pi

    return pi.cached(path, sha, ids, make, log=log)


def stage_a(world, run_dir, log=print, chunk=IG_CHUNK):
    """All raw outputs for world.ids, in run_dir (resumable). Returns the arrays of stage B: {'fstar': .., 'a0': .., 'm': .., 'rel': .., 'table': .., 'dtw': ..}."""
    import torch

    from audit import matched_pairs as mp
    from audit import p8_constants as pc
    from audit import p8_flights as pf
    from audit import p8_instances as pi
    from audit import p8_prep as pp

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = world.ids
    out = {}
    t0 = time.time()
    for key, need_R in (("Fstar", True), ("A0", False)):
        model = world.models[key]
        for prec in ("fp32", "bf16"):
            f = cached_arrays(run_dir / f"fwd_{key}_{prec}.npz", world.weights_sha[key], ids,
                              lambda model=model, prec=prec, need_R=need_R: forward_arrays(model, world.ds, world.groups, world.device, prec, need_R=need_R), log)
            out[f"{key}_{prec}"] = f
            log(f"  forward {key} {prec}: {len(ids)} flights ({time.time() - t0:.0f} s)")
    # the flight table (the five summaries and the 256-point profile) and the DTW table of the matched pairs: as P8.4 and P8.5, with the DEV statistics
    tpath = run_dir / "table.npz"
    if tpath.is_file():
        table = {k: v for k, v in np.load(tpath).items()}
        if table["ids"].tolist() != ids:
            raise RuntimeError(f"{tpath} holds other flights than this run. I do not delete it; remove it by hand.")
        log("  flight table: exists. Not built again.")
    else:
        table = pf.build_table(ids, world.load_raw, world.cols, world.n_points, world.mean, world.std, progress=lambda d, n: log(f"  table: {d}/{n}"))
        save_npz_atomic(tpath, **table)
        log(f"  flight table: {int(np.asarray(table['ok_profile']).sum())} of {len(ids)} flights with a profile")
    dpath = run_dir / "dtw.npz"
    rb, ra, ib, ia = pp.split_before_after(table, ids, world.label_of)
    if dpath.is_file():
        d = {k: v for k, v in np.load(dpath).items()}
        if d["before_ids"].tolist() != ib.tolist() or d["after_ids"].tolist() != ia.tolist():
            raise RuntimeError(f"{dpath} belongs to other flights than this run. I do not delete it; remove it by hand.")
        log("  DTW table: exists. Not computed again.")
    else:
        log(f"  DTW: {rb.size} before-flights x {ra.size} after-flights = {rb.size * ra.size} pairs")
        last, t1 = [0], time.time()

        def prog(done, n):
            if done - last[0] >= 100000 or done == n:
                last[0] = done
                log(f"    dtw {done}/{n} ({time.time() - t1:.0f} s)")

        dtw = mp.dtw_table(table["profile"][rb], table["profile"][ra], progress=prog)
        d = {"dtw": dtw, "before_ids": ib, "after_ids": ia, "n_points": np.int64(world.n_points)}
        save_npz_atomic(dpath, **d)
    # the attribution of every flight (F*, fp32): the share of the monitoring and mixed channels (P8.6, P8.7)
    rule, nodes = pc.ig_settings()
    mv, rel = pi.ig_shares(world.models["Fstar"], world.ds, ids, world.groups, world.device, nodes, rule, chunk, run_dir / "ig_m.npz", world.weights_sha["Fstar"], log)
    if world.device.type == "cuda":
        torch.cuda.empty_cache()
    out.update({"m": np.asarray(mv, dtype=np.float64), "rel": np.asarray(rel, dtype=np.float64), "table": table, "dtw": d, "ids": np.asarray(ids, dtype=np.int64),
                "ig": {"rule": rule, "nodes": int(nodes)}, "seconds_stage_a": time.time() - t0})
    return out


# ------------------------------------------------------------------------------------------------ stage B: every number (NumPy only)
def e1_block(f):
    from train import metrics as tm

    return tm.all_metrics(f["y_binary"], f["prob"], f["y_class"], f["issue_logits"])


def conformal_block(f, cal):
    """Coverage of the frozen sets on the flights of `f` (F*, fp32). LAC for the flag on every flight, randomized APS for the issue class on the before-flights."""
    from grounding import conformal as cf

    y = np.asarray(f["y_binary"]).astype(int)
    ids = np.asarray(f["master_index"]).astype(np.int64)
    sets = cf.lac_sets(cf.binary_probs(f["prob"]), cal["lac_qhat"])
    summ = cf.set_summary(sets, y)
    cov = cf.set_covered(sets, y)
    lo, hi = wilson(int(cov.sum()), int(cov.size))
    both = float((sets.sum(axis=1) == 2).mean())
    by_label = {}
    for name, val in (("before", 1), ("after", 0)):
        sel = y == val
        kk, nn = int(cov[sel].sum()), int(sel.sum())
        a, b = wilson(kk, nn)
        by_label[name] = {"n": nn, "coverage": _f(kk / nn if nn else float("nan")), "wilson95": [_f(a), _f(b)]}
    lac = {"qhat": cal["lac_qhat"], "n": int(summ["n"]), "coverage": _f(summ["coverage"]), "wilson95": [_f(lo), _f(hi)], "mean_size": _f(summ["mean_size"]), "empty_rate": _f(summ["empty_rate"]),
           "single_rate": _f(summ["single_rate"]), "both_classes_rate": _f(both), "by_label": by_label, "group_average_coverage": _f(summ["coverage"]),
           "group_note": "the HOLDOUT is one group (the predefined fold), so the average over groups is the flight-level coverage (DEC-69 (3), DEC-88)"}
    bef = y == 1
    p = cf.softmax(np.asarray(f["issue_logits"])[bef])
    yy = np.asarray(f["y_class"]).astype(int)[bef] - 1
    u = cf.u_from_keys(ids[bef], cal["u_seed"])
    s2 = cf.aps_sets(p, cal["aps_qhat"], u)
    sm2 = cf.set_summary(s2, yy)
    cov2 = cf.set_covered(s2, yy)
    lo2, hi2 = wilson(int(cov2.sum()), int(cov2.size))
    per_class = {}
    for cl in sorted(set(yy.tolist())):
        sel = yy == cl
        per_class[str(cl + 1)] = {"n": int(sel.sum()), "coverage": _f(cov2[sel].mean())}
    aps = {"qhat": cal["aps_qhat"], "n": int(sm2["n"]), "coverage": _f(sm2["coverage"]), "wilson95": [_f(lo2), _f(hi2)], "mean_size": _f(sm2["mean_size"]), "n_classes": int(p.shape[1]),
           "empty_rate": _f(sm2["empty_rate"]), "single_rate": _f(sm2["single_rate"]), "per_class": per_class, "group_average_coverage": _f(sm2["coverage"])}
    return {"alpha": cal["alpha"], "target_coverage": 1.0 - cal["alpha"], "lac_binary": lac, "aps_issue": aps,
            "dev_leave_one_fold_out_reference": {k: _f(v) for k, v in cal["dev_coverage"].items()}}


def audit_block(arr, c, th, sigma_oat, sigma_dur):
    """The clean audit of DEC-65 on one set of flights with one model (F*): the binary-task class audit, the issue-class audits, the status of every flight and the counts."""
    from audit import p8_instances as pi
    from audit import p8e_core as core

    f = arr["Fstar_fp32"]
    ids = np.asarray(f["master_index"]).astype(np.int64)
    fd = core.make_fold(0, ids, f["y_binary"], f["y_class"], f["prob"], f["R"], arr["m"], arr["rel"], arr["table"], arr["dtw"])
    problems = core.dtw_problems(fd)
    if problems:
        raise RuntimeError("the DTW table does not cover the flights: " + "; ".join(problems))
    rec, stt = core.audit_fold(fd, c, th, sigma_oat, sigma_dur, seed=SEED, log=silent)
    rows = {"fold": np.zeros(ids.size, dtype=np.int64), "y": fd["y"], "prob": fd["prob"], "status": stt}
    sc = core.status_counts(rows)
    tol = float(c["IG_COMPLETENESS_TOL"])
    bef = fd["y"] == 1
    out = {"binary_task": rec["binary_task"], "classes": rec["classes"], "n": rec["n"], "n_before": rec["n_before"], "n_after": rec["n_after"], "n_m_defined": rec["n_m_defined"],
           "status_counts": {"all": sc["all"], "by_label": sc["by_label"], "by_flag": sc["by_flag"]},
           "m_before": pi.summarize_m(fd["m"][bef], fd["rel"][bef], tol), "m_all": pi.summarize_m(fd["m"], fd["rel"], tol), "ig": arr.get("ig")}
    return out, ids, stt, fd


def dev_reference(root):
    """What the DEV runs say, for the table beside the HOLDOUT numbers. Missing or unreadable -> None (the HOLDOUT numbers do not depend on it)."""
    try:
        d = json.loads((Path(root) / CLEAN).read_text(encoding="utf-8"))
        return {"source": CLEAN, "note": "four fold models of F* on their own VAL flights (out-of-fold); not the final model", "folds": [{"fold": int(r["fold"]), "n": int(r["n"]), "auroc": _f(r["auroc"]), "ba": _f(r["ba"]),
                "binary_task_status": r["binary_task"]["status"], "binary_task_class_audit": r["binary_task"]["class_audit"]} for r in d["folds"]],
                "status_counts": {"all": d["status_counts"]["all"], "by_label": d["status_counts"]["by_label"], "by_flag": d["status_counts"]["by_flag"]}}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def compute(arr, c, th, cal, sigma_oat, sigma_dur, ref=None):
    """Every number of the record, from the arrays of stage A. Pure: no file is read or written."""
    ids = np.asarray(arr["ids"]).astype(np.int64)
    for key in KEYS:
        for prec in ("fp32", "bf16"):
            if np.asarray(arr[f"{key}_{prec}"]["master_index"]).astype(np.int64).tolist() != ids.tolist():
                raise RuntimeError(f"{key} {prec}: the flights are not those of the run")
    fs, a0 = arr["Fstar_fp32"], arr["A0_fp32"]
    if not (np.array_equal(fs["y_binary"], a0["y_binary"]) and np.array_equal(fs["y_class"], a0["y_class"])):
        raise RuntimeError("the two models see different labels")
    y = np.asarray(fs["y_binary"]).astype(int)
    e1 = {}
    for key, name in (("Fstar", "F*"), ("A0", "A0")):
        e1[key] = {"name": name, "fp32": e1_block(arr[f"{key}_fp32"]), "bf16": e1_block(arr[f"{key}_bf16"])}
    diff = {}
    for k in ("auroc", "balanced_accuracy", "f1", "macro_f1", "issue_accuracy"):
        a, b = e1["Fstar"]["fp32"].get(k), e1["A0"]["fp32"].get(k)
        diff[k] = _f(a - b) if a is not None and b is not None else None
    conf = conformal_block(arr["Fstar_fp32"], cal)
    aud, _, stt, fd = audit_block(arr, c, th, sigma_oat, sigma_dur)
    flips = int(((np.asarray(arr["Fstar_fp32"]["prob"]) >= 0.5) != (np.asarray(arr["Fstar_bf16"]["prob"]) >= 0.5)).sum())
    data = {"n_flights": int(ids.size), "n_before": int((y == 1).sum()), "n_after": int((y == 0).sum()), "n_issue_classes": int(len(set(np.asarray(fs["y_class"])[y == 1].tolist()))),
            "n_with_profile": int(np.asarray(arr["table"]["ok_profile"]).sum()), "ids_sha256": sha256_ids(ids)}
    rec = {"schema": SCHEMA, "decision": DEC, "task": "P11.1", "data": data, "e1": e1, "e1_difference_fstar_minus_a0_fp32": diff, "fstar_flag_changes_fp32_to_bf16": flips,
           "conformal": conf, "audit": aud, "reference_dev": ref,
           "settings": {"seed": SEED, "one_seed_no_spread": True, "primary_precision": "fp32", "threshold_flag": 0.5, "sigma_oat": float(sigma_oat), "sigma_duration": float(sigma_dur),
                        "constants": {k: c[k] for k in ("MIN_CLASS_FLIGHTS", "ATTR_BAND", "OVERLAP_K", "N_PERM_AUDIT", "MATCH_KEEP_QUANTILE", "IG_COMPLETENESS_TOL")},
                        "thresholds": {k: th[k] for k in ("Z_STAR", "REFF_STAR", "LOUD_STAR", "DELTA_STAR", "TAU_STAR")}, "ig": arr.get("ig")}}
    rows = {"master_index": ids, "fold": np.zeros(ids.size, dtype=np.int64), "y": fd["y"], "y_class": fd["y_class"], "prob": fd["prob"], "m": fd["m"], "status": stt}
    return rec, rows


# ------------------------------------------------------------------------------------------------ the records
def flight_csv(rows):
    from audit import run_clean as rc

    return rc.flight_csv(rows)


def _p(x, d=4):
    return "n/a" if x is None else f"{x:.{d}f}"


def _counts(v):
    return " / ".join(str(v[k]) for k in STATUS_ORDER) + f" of {v['n']}"


FIXED_TEXT = (
    "One seed (AMD-3) and no spread. The HOLDOUT is one group (the predefined fold), so there is no per-group coverage and the average over groups is the flight-level number. "
    "The Wilson interval treats the flights as independent; flights of one aircraft need not be, and the dataset has no aircraft ID. "
    "The conformal quantiles were calibrated on the out-of-fold probabilities of the four fold models, not on the final model; this table is the first measurement of how far they carry over. "
    "The DEV rows are other models (four fold models, out-of-fold) and are shown for orientation only. Nothing here was chosen after a number was seen (R7, R8).")


def to_markdown(rec, meta):
    d, e1, cf_, au = rec["data"], rec["e1"], rec["conformal"], rec["audit"]
    mode = meta["mode"]
    L = []
    if mode != "holdout":
        L += ["# DRY RUN. NOT A RESULT.", "", "The flights are DEV flights that the final models were trained on. This file checks that the job runs and says nothing about the models.", ""]
    L += [f"# P11.1: the HOLDOUT evaluation of the final models ({DEC})", "", f"Made by `python scripts/p11_holdout.py` on {meta['utc']} (device {meta['device']}). {FIXED_TEXT}", "",
          "## 1. Data", "", f"{d['n_flights']} flights ({d['n_before']} before-flights, {d['n_after']} after-flights; {d['n_issue_classes']} issue classes among the before-flights; "
          f"{d['n_with_profile']} flights with a profile for the matched pairs). Flight ids sha256 {d['ids_sha256']}.", ""]
    L += ["## 2. E1: F* and A0 on the flights (fp32 pass; bf16 pass below it)", "", "| Model | Pass | AUROC | Balanced accuracy | F1 at 0.5 | Issue macro-F1 | Issue accuracy |", "|---|---|---|---|---|---|---|"]
    for key in KEYS:
        for prec in ("fp32", "bf16"):
            m = e1[key][prec]
            L.append(f"| {e1[key]['name']} | {prec} | {_p(m['auroc'])} | {_p(m['balanced_accuracy'])} | {_p(m['f1'])} | {_p(m.get('macro_f1'))} | {_p(m.get('issue_accuracy'))} |")
    df = rec["e1_difference_fstar_minus_a0_fp32"]
    L += ["", f"F* minus A0 (fp32): AUROC {_p(df['auroc'])}, balanced accuracy {_p(df['balanced_accuracy'])}, F1 {_p(df['f1'])}, issue macro-F1 {_p(df['macro_f1'])}, issue accuracy {_p(df['issue_accuracy'])}. "
          f"The flag of F* changes for {rec['fstar_flag_changes_fp32_to_bf16']} flights between fp32 and bf16.", ""]
    ref = rec.get("reference_dev")
    if ref:
        aur = [r["auroc"] for r in ref["folds"]]
        bas = [r["ba"] for r in ref["folds"]]
        L += [f"Reference, DEV out-of-fold F* ({ref['source']}), four folds: AUROC {_p(min(aur))} to {_p(max(aur))}, balanced accuracy {_p(min(bas))} to {_p(max(bas))}.", ""]
    lb, ap = cf_["lac_binary"], cf_["aps_issue"]
    dv = cf_["dev_leave_one_fold_out_reference"]
    L += ["## 3. Conformal sets (frozen quantiles of grounding/calibration.json)", "", f"Target coverage {_p(cf_['target_coverage'], 2)}.", "",
          "| Set | n | Quantile | Coverage | Wilson 95% | Mean size | Empty | One class | DEV leave-one-fold-out coverage |", "|---|---|---|---|---|---|---|---|---|",
          f"| Flag (LAC, all flights) | {lb['n']} | {_p(lb['qhat'])} | {_p(lb['coverage'])} | {_p(lb['wilson95'][0])} to {_p(lb['wilson95'][1])} | {_p(lb['mean_size'], 3)} | {_p(lb['empty_rate'])} | {_p(lb['single_rate'])} | {_p(dv.get('lac_binary'))} |",
          f"| Issue class (APS, before-flights) | {ap['n']} | {_p(ap['qhat'])} | {_p(ap['coverage'])} | {_p(ap['wilson95'][0])} to {_p(ap['wilson95'][1])} | {_p(ap['mean_size'], 3)} of {ap['n_classes']} | {_p(ap['empty_rate'])} | {_p(ap['single_rate'])} | {_p(dv.get('aps_issue'))} |",
          "", f"Flag sets with both classes: {_p(lb['both_classes_rate'])}. Flag coverage on before-flights {_p(lb['by_label']['before']['coverage'])} (n {lb['by_label']['before']['n']}), on after-flights {_p(lb['by_label']['after']['coverage'])} (n {lb['by_label']['after']['n']}).", "",
          "Issue-class coverage by class (class: n, coverage): " + "; ".join(f"{k}: {v['n']}, {_p(v['coverage'], 3)}" for k, v in ap["per_class"].items()) + ".", ""]
    b = au["binary_task"]
    L += ["## 4. Clean audit of F* (DEC-65, the locked thresholds)", ""]
    if b.get("audited"):
        s, m = b["stats"], b["m"]
        L += ["| Audit rows | Before | z | R_eff | Loudness | Matched-pair drop | m median (q25 to q75) | Class audit | Status |", "|---|---|---|---|---|---|---|---|---|",
              f"| {s['n_rows']} | {s['n_before']} | {_p(s['z'], 2)} | {_p(s['r_eff'], 3)} | {_p(s['loudness'], 6)} | {_p(s['mp_drop'])} | {_p(m['median'])} ({_p(m['q25'])} to {_p(m['q75'])}) | {b['class_audit']} | {b['status']} |", ""]
    else:
        L += [f"The binary-task class audit was not run: {b['reason']}. Class audit {b['class_audit']}, status {b['status']}.", ""]
    L += ["Status counts of the flights (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE):", "", "| Group | HOLDOUT | DEV (four fold models) |", "|---|---|---|"]
    sc = au["status_counts"]
    dsc = ref["status_counts"] if ref else None
    for name, hv, dv_ in (("all flights", sc["all"], dsc["all"] if dsc else None), ("before-flights", sc["by_label"]["before"], dsc["by_label"]["before"] if dsc else None),
                          ("after-flights", sc["by_label"]["after"], dsc["by_label"]["after"] if dsc else None), ("flagged (p >= 0.5)", sc["by_flag"]["flagged"], dsc["by_flag"]["flagged"] if dsc else None),
                          ("not flagged", sc["by_flag"]["not_flagged"], dsc["by_flag"]["not_flagged"] if dsc else None)):
        L.append(f"| {name} | {_counts(hv)} | {_counts(dv_) if dv_ else 'n/a'} |")
    mb = au["m_before"]
    L += ["", f"Monitoring share m over the before-flights: median {_p(mb['median'])}, quartiles {_p(mb['q25'])} to {_p(mb['q75'])}; {mb['n_undefined']} of {mb['n']} undefined; "
          f"completeness within {mb['tolerance']} for {_p(mb['share_completeness_ok'], 3)} of the flights where it is defined.", "",
          "Issue-class audits (class, before-flights among the audit rows, class audit, status):", "", "| Class | Before (audit rows) | z | R_eff | Matched-pair drop | m median | Class audit | Status |", "|---|---|---|---|---|---|---|---|"]
    for e in au["classes"]:
        if e["audited"]:
            s, m = e["stats"], e["m"]
            L.append(f"| {e['class']} | {e['n_before']} | {_p(s['z'], 2)} | {_p(s['r_eff'], 3)} | {_p(s['mp_drop'])} | {_p(m['median'])} | {e['class_audit']} | {e['status']} |")
        else:
            L.append(f"| {e['class']} | {e['n_before']} | not run | | | | {e['class_audit']} | {e['status']} |")
    L += ["", f"Settings: seed {rec['settings']['seed']}, integrated gradients {rec['settings']['ig']['rule']} with {rec['settings']['ig']['nodes']} nodes, baseline 0. "
          "Files: " + ", ".join(f"{k} {v[:12]}" for k, v in meta["fingerprint"].items() if k != "holdout_ids_sha256") + ".", ""]
    return "\n".join(L)


def summary_text(rec, mode):
    e1, cf_, au = rec["e1"], rec["conformal"], rec["audit"]
    fs, a0 = e1["Fstar"]["fp32"], e1["A0"]["fp32"]
    b = au["binary_task"]
    head = "P11.1 DRY RUN on DEV flights. NOT A RESULT." if mode != "holdout" else "P11.1 HOLDOUT result (fp32)."
    lines = [head, f"  flights {rec['data']['n_flights']} (before {rec['data']['n_before']}, after {rec['data']['n_after']})",
             f"  F*: AUROC {_p(fs['auroc'])}, BA {_p(fs['balanced_accuracy'])}, F1 {_p(fs['f1'])}, issue macro-F1 {_p(fs.get('macro_f1'))}, issue accuracy {_p(fs.get('issue_accuracy'))}",
             f"  A0: AUROC {_p(a0['auroc'])}, BA {_p(a0['balanced_accuracy'])}, F1 {_p(a0['f1'])}, issue macro-F1 {_p(a0.get('macro_f1'))}, issue accuracy {_p(a0.get('issue_accuracy'))}",
             f"  flag sets (LAC): coverage {_p(cf_['lac_binary']['coverage'])} (target {_p(cf_['target_coverage'], 2)}), mean size {_p(cf_['lac_binary']['mean_size'], 3)}",
             f"  issue sets (APS): coverage {_p(cf_['aps_issue']['coverage'])}, mean size {_p(cf_['aps_issue']['mean_size'], 3)} of {cf_['aps_issue']['n_classes']}",
             f"  binary-task class audit: {b['class_audit']}, status {b['status']}" + ("" if b.get("audited") else f" (not run: {b['reason']})"),
             f"  flight statuses (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE): {_counts(au['status_counts']['all'])}"]
    return "\n".join(lines)


def write_results(root, rec, rows, meta, mode):
    """mode 'holdout': docs/results/P11_holdout.{json,md}, P11_holdout_flights.csv (the JSON last: it is what makes the run 'done'). Anything else: runs/P11_dryrun/dry_*."""
    root = Path(root)
    rec = dict(rec)
    rec["mode"] = mode
    rec["meta"] = meta
    if mode == "holdout":
        paths = (root / OUT_MD, root / OUT_CSV, root / OUT_JSON)
        if (root / OUT_JSON).exists():
            raise Stop(f"{OUT_JSON} exists. It is not written again (R7).", 1)
    else:
        d = root / DRY_DIR
        paths = (d / "dry_run.md", d / "dry_run_flights.csv", d / "dry_run.json")
    write_atomic(paths[0], to_markdown(rec, meta))
    write_atomic(paths[1], flight_csv(rows))
    write_atomic(paths[2], json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return paths


def git_commit(root):
    try:
        r = subprocess.run(["git", "--no-pager", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------------------------------------ the commands
def dry_ids(root, n=DRY_N):
    """n evenly spaced DEV flights (sorted master indices). Deterministic."""
    from data import ngafid as ng

    dev = sorted(int(i) for i in ng.NgafidStore().dev)
    pos = np.unique(np.linspace(0, len(dev) - 1, int(n)).round().astype(int))
    return [dev[i] for i in pos]


def pick_device(name):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_pipeline(root, world, run_dir, mode, fp, log, chunk=IG_CHUNK):
    from audit import p8_constants as pc

    root = Path(root)
    c = pc.constants()
    th = pc.load_thresholds(root / THRESHOLDS)
    cal = read_calibration(root)
    arr = stage_a(world, run_dir, log, chunk=chunk)
    log(f"stage A done ({arr['seconds_stage_a'] / 60:.1f} min). Stage B: the numbers.")
    t0 = time.time()
    rec, rows = compute(arr, c, th, cal, world.sigma_oat, world.sigma_dur, dev_reference(root))
    meta = {"mode": mode, "utc": now_utc(), "device": str(world.device), "fingerprint": fp, "git_commit": git_commit(root), "seconds_stage_a": arr["seconds_stage_a"],
            "seconds_stage_b": time.time() - t0, "python": platform.python_version()}
    try:
        import torch

        meta["torch"] = torch.__version__
    except ImportError:
        pass
    paths = write_results(root, rec, rows, meta, mode)
    log("written: " + ", ".join(str(Path(p).relative_to(root)) for p in paths))
    log(summary_text(rec, mode))
    return rec


def cmd_check(root, log):
    precheck(root, log, load_models=True)
    return 0


def cmd_status(root, log):
    root = Path(root)
    rd = root / RUN_DIR
    log(f"attempt record: {'yes' if (rd / ATTEMPT).is_file() else 'no'}")
    for n in ("fwd_Fstar_fp32.npz", "fwd_Fstar_bf16.npz", "fwd_A0_fp32.npz", "fwd_A0_bf16.npz", "table.npz", "dtw.npz", "ig_m.npz"):
        log(f"  {n}: {'yes' if (rd / n).is_file() else 'no'}")
    for o in OUTPUTS:
        log(f"  {o}: {'yes' if (root / o).is_file() else 'no'}")
    log(f"dry run result: {'yes' if (root / DRY_DIR / 'dry_run.json').is_file() else 'no'}")
    return 0


def cmd_dry_run(root, args, log):
    root = Path(root)
    info = precheck(root, log, load_models=False)
    ids = dry_ids(root, args.dry_n)
    device = pick_device(args.device)
    log(f"DRY RUN: {len(ids)} DEV flights, device {device}. NOT A RESULT: the final models were trained on these flights.")
    world = real_world(root, ids, False, device, log)
    fp = fingerprint(root, [i for i in ids])
    fp["holdout_ids_sha256"] = "dry run: DEV flights " + sha256_ids(ids)[:16]
    run_pipeline(root, world, root / DRY_DIR / f"n{len(ids)}", "dry_run", fp, log, args.chunk)
    return 0


def cmd_run(root, args, log):
    root = Path(root)
    if not args.open_holdout_once:
        raise Stop("--run opens the HOLDOUT, once. Add --open-holdout-once to say that you mean it (and run --dry-run first).")
    info = precheck(root, log, load_models=True)
    from data import ngafid as ng

    hold = sorted(int(i) for i in ng.NgafidStore().holdout)
    fp = fingerprint(root, hold)
    if info["holdout_ids_sha256"] != fp["holdout_ids_sha256"]:
        raise Stop("the HOLDOUT list changed while the checks ran.", 1)
    if not (root / DRY_DIR / "dry_run.json").is_file() and not args.skip_dry_run_check:
        raise Stop(f"{DRY_DIR}/dry_run.json is missing. Run --dry-run first (it checks the job on DEV flights).")
    begin_attempt(root, fp, args.resume_after_fix, log)  # from here on the HOLDOUT may be opened
    device = pick_device(args.device)
    log(f"HOLDOUT run: {len(hold)} flights, device {device}.")
    world = real_world(root, hold, True, device, log)
    run_pipeline(root, world, root / RUN_DIR, "holdout", fp, log, args.chunk)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--open-holdout-once", action="store_true", help="needed with --run")
    ap.add_argument("--resume-after-fix", action="store_true", help="finish a cut-off run with another script (only the script may differ; no result may exist)")
    ap.add_argument("--skip-dry-run-check", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk", type=int, default=IG_CHUNK)
    ap.add_argument("--dry-n", type=int, default=DRY_N)
    args = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)  # noqa: E731
    try:
        if args.check:
            return cmd_check(args.root, log)
        if args.status:
            return cmd_status(args.root, log)
        if args.dry_run:
            return cmd_dry_run(args.root, args, log)
        return cmd_run(args.root, args, log)
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr, flush=True)
        return e.code
    except Exception as e:  # a failure in a stage: nothing final was written (the JSON is written last)
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
