"""P8.15 to P8.18: the clean audit of the F* out-of-fold data and Table AU1 (R8.3). DEC-65.

    python -m audit.run_clean                 # the whole job; needs the DTW tables of DEV folds 0 to 3 (audit.p8_prep dtw --fold k) and the GPU. Resumable.
    python -m audit.run_clean --check-lock    # only the guard: is configs/audit_thresholds.yaml in a lock file? (exit 0 or 2)
    python -m audit.run_clean --estimate      # the time per flight that the suite job measured, and the product for the 9156 DEV flights (an estimate)
    python -m audit.run_clean --m-only        # only the integrated gradients of every flight (the long part; the caches make a rerun fast)
    python -m audit.run_clean --check-inputs  # read-only: every check made before the attribution (hashes, ids, DTW coverage, sigmas), on the real files (DEC-66)

P8.15  The guard comes first. The program stops with exit code 2 and a line "STOP: ..." before it reads any data or imports a model unless
       configs/audit_thresholds.yaml is listed in a locks/*.sha256 file with the hash it has now (DEC-65 b). It also stops if one of its three outputs is
       in a lock file already (a locked result is not written again).
P8.16  Per fold k = 0 to 3: the F* seed-0 model of the fold, the VAL flights of the fold (runs/P8_oof/F_dev<k>.npz, fp32 R and probability), the
       per-flight m of every flight (integrated gradients, Gauss-Legendre 64 nodes, cached in runs/P8_cache/clean_m_dev<k>.npz), the binary-task class audit, the
       class audits of the issue classes, the status of each flight, and a pooled summary. All statistics and rules are those of P8a (audit.p8e_core).
P8.17  The identity probe is "not available" (the group key is "predefined").
P8.18  docs/results/AU1.md (Table AU1 = R8.3), docs/results/P8_clean.json (the record), docs/results/P8_flight_status.csv (one row per DEV flight).
Exit codes: 0 ok, 1 an input check or the run failed (nothing written), 2 stopped by the guard or a usage problem.
No threshold, rule or statistic is chosen here. HOLDOUT flights are never read: the flights are the VAL parts of the DEV folds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

THRESHOLDS = "configs/audit_thresholds.yaml"
OUT_AU1 = "docs/results/AU1.md"
OUT_JSON = "docs/results/P8_clean.json"
OUT_CSV = "docs/results/P8_flight_status.csv"
OUTPUTS = (OUT_AU1, OUT_JSON, OUT_CSV)
INPUTS_LIST = "docs/results/P8a_inputs.sha256"
WEIGHTS_LIST = "docs/results/P8a_weights.sha256"  # DEC-66: the F* weights are P5 runs; this P8a manifest holds their hashes (DEC-65 (j) named the list of the 11 P8 runs by mistake)
OOF_JSON = "docs/results/P8_oof.json"
CONTROLS_JSON = "docs/results/P8B_controls.json"
SUITE_JSON = "docs/results/P8C_suite.json"
B1_MD = "docs/results/B1.md"
OOF_DIR = "runs/P8_oof"
CACHE = "runs/P8_cache"
FOLDS = (0, 1, 2, 3)
N_DEV_FLIGHTS = 9156
IG_CHUNK = 4
LOCK_LINE = re.compile(r"^([0-9a-fA-F]{64})[ \t]+\*?(.+)$")


class Stop(Exception):
    def __init__(self, msg, code=2):
        super().__init__(msg)
        self.code = code


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ P8.15 and G8.7: the guard
def read_lock_entries(root):
    """[(lock file as 'locks/NAME', sha256, path)] of every line of every locks/*.sha256. A lock file that cannot be read stops the program."""
    entries = []
    d = Path(root) / "locks"
    if not d.is_dir():
        return entries
    for f in sorted(d.glob("*.sha256")):
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise Stop(f"the lock file {f.name} cannot be read ({e.__class__.__name__}). The thresholds file cannot be shown to be locked.") from None
        for line in text.splitlines():
            m = LOCK_LINE.match(line.strip())
            if m:
                entries.append((f"locks/{f.name}", m.group(1).lower(), m.group(2).strip()))
    return entries


def require_locked_thresholds(root):
    """Returns {'sha256', 'locked_in'} if configs/audit_thresholds.yaml is in a lock file with its current hash; raises Stop (exit code 2) otherwise (G8.7)."""
    p = Path(root) / THRESHOLDS
    if not p.is_file():
        raise Stop(f"{THRESHOLDS} does not exist. The clean audit needs the locked thresholds.")
    sha = sha256_file(p)
    mine = [e for e in read_lock_entries(root) if e[2] == THRESHOLDS]
    if not mine:
        raise Stop(f"{THRESHOLDS} is in no lock file (locks/*.sha256). The clean audit runs only with locked thresholds (P8.15). Lock P8a first.")
    good = [e for e in mine if e[1] == sha]
    if not good:
        raise Stop(f"{THRESHOLDS} is listed in {mine[0][0]} with another hash than the file has now (file {sha[:16]}, lock {mine[0][1][:16]}). It has changed since the lock.")
    return {"sha256": sha, "locked_in": good[0][0]}


def require_outputs_unlocked(root):
    listed = {e[2] for e in read_lock_entries(root)}
    for o in OUTPUTS:
        if o in listed:
            raise Stop(f"{o} is in a lock file. A locked result is not written again (R7).")


# ------------------------------------------------------------------------------------------------ small readers
def read_hash_list(path):
    """{path: sha256} of a sha256sum list. Lines that are not '<64 hex>  <path>' are ignored."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = LOCK_LINE.match(line.strip())
        if m:
            out[m.group(2).strip()] = m.group(1).lower()
    return out


def b1_check(root, spellings):
    p = Path(root) / B1_MD
    if not p.is_file():
        return None
    text = p.read_text(encoding="utf-8", errors="replace")
    found = [s for s in spellings if s in text]
    return {"found": found, "missing": [s for s in spellings if s not in text]}


def read_controls(root):
    p = Path(root) / CONTROLS_JSON
    if not p.is_file():
        return None, [f"{CONTROLS_JSON} is missing"]
    d = json.loads(p.read_text(encoding="utf-8"))
    return d, ([] if d.get("ok") else [f"{CONTROLS_JSON} does not say ok"])


def estimate_text(root, n_flights=N_DEV_FLIGHTS):
    """The time per flight of the integrated gradients in the suite job (docs/results/P8C_suite.json) and the product for n_flights. An estimate."""
    p = Path(root) / SUITE_JSON
    if not p.is_file():
        return f"no estimate: {SUITE_JSON} is missing."
    d = json.loads(p.read_text(encoding="utf-8"))
    secs = n = 0
    for v in (d.get("detail") or {}).values():
        m = v.get("m") or {}
        if m.get("seconds") and m.get("n"):
            secs += float(m["seconds"])
            n += int(m["n"])
    if not n:
        return f"no estimate: {SUITE_JSON} has no timed integrated-gradient runs."
    rate = secs / n
    return (f"the suite job spent {rate:.2f} s per flight on the integrated gradients ({n} flights). For {n_flights} flights that is about {rate * n_flights / 3600:.1f} hours. "
            "An estimate from another job: this one also includes after-flights and the audits (a few minutes to some tens of minutes) and the DTW tables of folds 1 to 3 (7 to 14 minutes each).")


# ------------------------------------------------------------------------------------------------ writing
def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _num(v):
    if v is None:
        return ""
    v = float(v)
    return "nan" if math.isnan(v) else f"{v:.8g}"


def flight_csv(rows):
    """The text of docs/results/P8_flight_status.csv."""
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["master_index", "fold", "y_binary", "y_class", "prob", "m", "status"])
    order = sorted(range(len(rows["master_index"])), key=lambda i: int(rows["master_index"][i]))
    for i in order:
        w.writerow([int(rows["master_index"][i]), int(rows["fold"][i]), int(rows["y"][i]), int(rows["y_class"][i]), _num(rows["prob"][i]), _num(rows["m"][i]), rows["status"][i]])
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ the job
def _fold_inputs(root, k, store, groups, spec, lists, problems, log):
    """The arrays of fold k that do not need the GPU, and the model-side facts. Appends to `problems`; returns None if the fold cannot be used."""
    import numpy as np

    from audit import p8_model as m
    from audit import p8_prep as pp
    from audit import p8_suite as su

    root = Path(root)
    rel_oof = f"{OOF_DIR}/F_dev{k}.npz"
    p_oof = root / rel_oof
    if not p_oof.is_file():
        problems.append(f"{rel_oof} is missing")
        return None
    sha_oof = sha256_file(p_oof)
    if lists["inputs"].get(rel_oof) != sha_oof:
        problems.append(f"{rel_oof}: sha256 {sha_oof[:16]} is not the one in {INPUTS_LIST} ({str(lists['inputs'].get(rel_oof))[:16]})")
    run_dir = m.run_dir_of(root, spec, k)
    rel_best = f"runs/{run_dir.name}/best.pt"
    try:
        m.check_run_dir(run_dir)
    except FileNotFoundError as e:
        problems.append(str(e))
        return None
    sha_best = sha256_file(run_dir / "best.pt")
    if lists["weights"].get(rel_best) != sha_best:
        problems.append(f"{rel_best}: sha256 {sha_best[:16]} is not the one in {WEIGHTS_LIST} ({str(lists['weights'].get(rel_best))[:16]})")
    f = dict(np.load(p_oof))
    ctx = su.load_context(store, root, fold=k)
    if [int(i) for i in f["master_index"]] != [int(i) for i in ctx["val"].ids]:
        problems.append(f"{rel_oof}: the flights are not the VAL flights of DEV fold {k}")
    p_dtw = root / CACHE / f"dtw_dev{k}.npz"
    if not p_dtw.is_file():
        problems.append(f"{p_dtw.relative_to(root)} is missing. Make it with: python -m audit.p8_prep dtw --fold {k}")
        return None
    dtw = dict(np.load(p_dtw))
    return {"fold": k, "oof": f, "ctx": ctx, "dtw": dtw, "run_dir": run_dir, "sha_oof": sha_oof, "sha_best": sha_best, "sha_dtw": sha256_file(p_dtw), "rel_oof": rel_oof, "rel_best": rel_best}


def _run(args, root, lock, log):
    import numpy as np
    import torch

    from audit import p8_constants as pc
    from audit import p8_instances as pi
    from audit import p8_model as m
    from audit import p8_prep as pp
    from audit import p8e_au1 as au1
    from audit import p8e_core as core
    from data import ngafid as ng
    from data.datasets import channel_groups

    t_all = time.time()
    c = pc.constants()
    rule, nodes = pc.ig_settings()
    tol = float(c["IG_COMPLETENESS_TOL"])
    th = pc.load_thresholds(root / THRESHOLDS)
    problems = []
    for need in (INPUTS_LIST, WEIGHTS_LIST, OOF_JSON):
        if not (root / need).is_file():
            problems.append(f"{need} is missing")
    if problems:
        raise Stop("; ".join(problems), 1)
    oof_rec = json.loads((root / OOF_JSON).read_text(encoding="utf-8"))
    if not oof_rec.get("ok"):
        problems.append(f"{OOF_JSON} does not say ok")
    controls, cprob = read_controls(root)
    problems += cprob
    lists = {"inputs": read_hash_list(root / INPUTS_LIST), "weights": read_hash_list(root / WEIGHTS_LIST)}
    spec = m.fstar_spec(root)
    store = ng.NgafidStore()
    groups = channel_groups(store)
    table = pp.load_table(root, CACHE)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    log(f"device {device}; IG rule {rule}, {nodes} nodes; thresholds {THRESHOLDS} sha256 {lock['sha256'][:16]} (in {lock['locked_in']})")
    fin = {}
    for k in FOLDS:
        fi = _fold_inputs(root, k, store, groups, spec, lists, problems, log)
        if fi is not None:
            fin[k] = fi
    if problems:
        raise Stop("input checks failed:\n  " + "\n  ".join(problems), 1)
    dprob = []
    for k in FOLDS:  # before any attribution is computed: every flight with a profile must be in the DTW table of its fold
        o = fin[k]["oof"]
        dprob += [f"fold {k}: {x}" for x in core.dtw_problems({"table": table, "dtw": fin[k]["dtw"], "ids": o["master_index"], "y": o["y_binary"]})]
    if dprob:
        raise Stop("the DTW tables do not cover the flights:\n  " + "\n  ".join(dprob), 1)
    sig = {(fi["ctx"]["sigma_oat"], fi["ctx"]["sigma_duration"]) for fi in fin.values()}
    if len(sig) != 1:
        raise Stop("the folds give different sigma_OAT or sigma_duration", 1)
    sigma_oat, sigma_dur = next(iter(sig))
    if args.check_inputs:  # DEC-66: everything the job checks before the attribution, on the real files; no model is loaded and nothing is written
        n_fl = sum(len(fin[k]["oof"]["master_index"]) for k in FOLDS)
        log(f"input checks passed: 4 folds, {n_fl} flights; hashes of the out-of-fold files and of the F* weights; flight ids; the DTW tables cover every flight with a profile; sigma_OAT {sigma_oat:.6g}, sigma_duration {sigma_dur:.6g}.")
        return 0
    # ---- per-flight m of every flight, per fold (resumable)
    for k in FOLDS:
        fi = fin[k]
        ids = [int(i) for i in fi["oof"]["master_index"]]
        t0 = time.time()
        model, _ = m.load_model(fi["run_dir"], device)
        for p_ in model.parameters():
            p_.requires_grad_(False)
        log(f"fold {k}: integrated gradients of {len(ids)} flights")
        mv, rel = pi.ig_shares(model, fi["ctx"]["val"], ids, groups, device, nodes, rule, args.chunk, root / CACHE / f"clean_m_dev{k}.npz", fi["sha_best"], log)
        fi["m"], fi["rel"] = mv, rel
        fi["sha_m"] = sha256_file(root / CACHE / f"clean_m_dev{k}.npz")
        fi["m_seconds"] = time.time() - t0
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.m_only:
        log("--m-only: the integrated gradients are cached. Run python -m audit.run_clean for the audits.")
        return 0
    # ---- the audits (CPU)
    folds = []
    for k in FOLDS:
        fi = fin[k]
        o = fi["oof"]
        folds.append(core.make_fold(k, o["master_index"], o["y_binary"], o["y_class"], o["prob"], o["R"], fi["m"], fi["rel"], table, fi["dtw"]))
    rec, rows = core.run_clean_audit(folds, c, th, sigma_oat, sigma_dur, seed=0, log=log)
    ctx = {
        "thresholds": {**{k: th[k] for k in pc.THRESHOLD_KEYS}, "sha256": lock["sha256"], "locked_in": lock["locked_in"]},
        "constants": {k: c[k] for k in ("MIN_CLASS_FLIGHTS", "ATTR_BAND", "OVERLAP_K", "N_PERM_AUDIT", "MATCH_KEEP_QUANTILE", "IG_COMPLETENESS_TOL")},
        "ig": {"rule": rule, "nodes": nodes, "completeness_tol": tol},
        "controls": controls,
        "b1_check": b1_check(root, [v[k] for v in au1.P3_LEAKAGE.values() for k in ("dev", "random")]),
    }
    rec.update({
        "ok": True, "problems": [], "task": "P8.15 P8.16 P8.17 P8.18", "context": ctx,
        "inputs": {str(k): {"run": fin[k]["run_dir"].name, "best_pt_sha256": fin[k]["sha_best"], "oof_file": fin[k]["rel_oof"], "oof_sha256": fin[k]["sha_oof"], "dtw_sha256": fin[k]["sha_dtw"],
                            "m_cache_sha256": fin[k]["sha_m"], "m_seconds": fin[k]["m_seconds"], "m_all_flights": pi.summarize_m(fin[k]["m"], fin[k]["rel"], tol)} for k in FOLDS},
        "sigmas": {"sigma_oat": sigma_oat, "sigma_duration": sigma_dur}, "seconds": time.time() - t_all, "device": str(device),
    })
    write_atomic(root / OUT_JSON, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    write_atomic(root / OUT_CSV, flight_csv(rows))
    write_atomic(root / OUT_AU1, au1.to_markdown(rec, ctx))
    log(f"records: {OUT_AU1}, {OUT_JSON}, {OUT_CSV}   ({(time.time() - t_all) / 60:.1f} min)")
    log(summary_text(rec))
    return 0


def summary_text(rec):
    from audit import status as st

    lines = ["fold  flights  z          R_eff   loudness  mp_drop   m(median)  class audit      status"]
    for r in rec["folds"]:
        e = r["binary_task"]
        s = e["stats"]
        if s is None:
            lines.append(f"{r['fold']:<5} {r['n']:<8} not run      {e['class_audit']:<16} {e['status']}")
            continue
        lines.append(f"{r['fold']:<5} {r['n']:<8} {s['z']:<10.2f} {s['r_eff']:<7.2f} {s['loudness']:<9.4f} {s['mp_drop']:<+9.4f} {e['m']['median']:<10.4f} {e['class_audit']:<16} {e['status']}")
    p = rec["pooled"]
    lines.append(f"pooled over four fold models: class audit {p['class_audit']}, status {p['status']} (summary only)")
    c = rec["status_counts"]["all"]
    lines.append("flight status, all " + str(c["n"]) + ": " + ", ".join(f"{k} {c[k]}" for k in (st.VALIDATED, st.CONTEXT_DRIVEN, st.INCONCLUSIVE)))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk", type=int, default=IG_CHUNK)
    ap.add_argument("--check-lock", action="store_true", help="only the guard of P8.15 / G8.7")
    ap.add_argument("--estimate", action="store_true", help="print the time estimate and stop")
    ap.add_argument("--m-only", action="store_true", help="only the integrated gradients of every flight")
    ap.add_argument("--check-inputs", action="store_true", help="read-only: every check the job makes before the attribution (hashes, ids, DTW coverage, sigmas), then stop")
    args = ap.parse_args(argv)
    root = Path(args.root)
    log = lambda s: print(s, flush=True)  # noqa: E731
    try:
        lock = require_locked_thresholds(root)  # first: before any data is read and before torch is imported
        if args.check_lock:
            log(f"G8.7 guard: {THRESHOLDS} is locked (sha256 {lock['sha256'][:16]}..., in {lock['locked_in']}).")
            return 0
        if args.estimate:
            log(estimate_text(root))
            return 0
        if not (args.m_only or args.check_inputs):
            require_outputs_unlocked(root)  # the job writes the three outputs; a locked result is not written again
        return _run(args, root, lock, log)
    except Stop as e:
        log(f"STOP: {e}")
        return e.code


if __name__ == "__main__":
    sys.exit(main())
