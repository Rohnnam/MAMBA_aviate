"""Made-up files for the P7C tests (audit/er1.py): the synthetic world of the P6 tests (units, W summaries, theta), representation files for F*-N seeds 0 to 2 (P6) and for
the seven P7 runs, the hash lists, PB1.json made with the locked pb1.run_cell, the records of G7.1 / G7.2 and of G7.3. No real data, no model.
"""
from __future__ import annotations

import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import p6d_synth as sy
from audit import controls, erasure, pb1
from audit.synthetic import eval_groups

D = 64
RUNS = ["GRL_l0.01_ds02_s0", "GRL_l0.1_ds02_s0", "GRL_l0.3_ds02_s0", "GRL_l1_ds02_s0", "GRL_l3_ds02_s0", "F4_ds02_s0", "REGN_ds02_s0"]
KEEP_W = {"GRL_l0.01_ds02_s0": 1.0, "GRL_l0.1_ds02_s0": 0.8, "GRL_l0.3_ds02_s0": 0.5, "GRL_l1_ds02_s0": 0.2, "GRL_l3_ds02_s0": 0.0, "F4_ds02_s0": 0.0, "REGN_ds02_s0": 1.0}
KEEP_T = {"F4_ds02_s0": 0.0}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def z_cols(values, dev):
    values = np.asarray(values, dtype=np.float64)
    return (values - values[dev].mean(axis=0)) / values[dev].std(axis=0)


def make_r(world, data, rng, amp_t=3.0, amp_w=3.0, keep_w=1.0, keep_t=1.0):
    """R = noise + amp_t * z(theta_tilde) in dimensions 0 to 2 + amp_w * keep_w * z(W summaries) in dimensions 3 to 8."""
    n = len(world["unit"])
    x = rng.standard_normal((n, D)) * 2.0 + 0.5
    x[:, :3] += amp_t * keep_t * z_cols(data.theta_tilde, data.dev)
    x[:, 3:9] += amp_w * keep_w * z_cols(data.wsum, data.dev)
    return x.astype(np.float32)


def write_rep(path, world, y, r, meta, seed):
    rng = np.random.default_rng(seed)
    rul = (y + rng.standard_normal(len(y)) * 3.0).astype(np.float32)
    np.savez(path, unit=world["unit"], cycle=world["cycle"], fc=world["fc"], split=world["split"].astype(np.int8), y=y, rul=rul, R=r, meta=np.array(json.dumps(meta)))
    return rul


def setup(root, planted=True, seed=0):
    """world + targets + 3 P6 files + 7 P7 files + hash lists + PB1.json + P7_checks.json + P7_runs.json under `root`. Returns a dict."""
    root = Path(root)
    e = sy.setup(root, planted={})  # world, data, PB_checks.json, P6_inputs.sha256 (the 9 P6 files of the P6 tests are overwritten below for the three F*-N seeds)
    world, data = e["world"], e["data"]
    y = sy.rul_of(world)
    amp = (3.0, 3.0) if planted else (0.0, 0.0)
    rng = np.random.default_rng(100 + seed)
    p6 = root / "runs" / "P6_reps"
    p6.mkdir(parents=True, exist_ok=True)
    lines6, sha6, base_r = [], {}, None
    for s in range(3):
        mid = f"FstarN_ds02_s{s}"
        r = make_r(world, data, rng, *amp)
        if s == 0:
            base_r = r
        write_rep(p6 / f"{mid}.npz", world, y, r, {"model_id": mid, "kind": "fstar"}, 10 + s)
        sha6[mid] = _sha(p6 / f"{mid}.npz")
        lines6.append(f"{sha6[mid]}  runs/P6_reps/{mid}.npz\n")
    (root / "docs" / "results" / "P6_representations.sha256").write_text("".join(lines6), encoding="utf-8")

    p7 = root / "runs" / "P7_reps"
    p7.mkdir(parents=True, exist_ok=True)
    lines7, extraction = [], []
    for i, rid in enumerate(RUNS):
        r = make_r(world, data, rng, *amp, keep_w=KEEP_W[rid], keep_t=KEEP_T.get(rid, 1.0))
        best = f"{i + 1:064x}"
        meta = {"model_id": rid, "kind": "fstar", "best_pt_sha256": best}
        rul = write_rep(p7 / f"{rid}.npz", world, y, r, meta, 20 + i)
        eval_rmse = float(np.sqrt(np.mean((rul.astype(np.float64) - y)[world["split"] == 2] ** 2)))
        meta["rmse"] = {"eval": eval_rmse}
        write_rep(p7 / f"{rid}.npz", world, y, r, meta, 20 + i)  # same seed: the same rul, now with the RMSE in the meta
        lines7.append(f"{_sha(p7 / f'{rid}.npz')}  runs/P7_reps/{rid}.npz\n")
        extraction.append({"model_id": rid, "best_pt_sha256": best})
    res = root / "docs" / "results"
    (res / "P7_representations.sha256").write_text("".join(lines7), encoding="utf-8")
    (res / "P7_runs.json").write_text(json.dumps({"g73": {"pass": True}, "extraction": extraction}), encoding="utf-8")

    # PB1.json with the locked run_cell, for the three F*-N seeds
    groups, _ = eval_groups(data)
    _, y_cols = data.columns()
    perms = controls.make_permutations(data.unit[data.dev], 200)
    models = {}
    for s in range(3):
        mid = f"FstarN_ds02_s{s}"
        rep = np.load(p6 / f"{mid}.npz")["R"].astype(np.float64)
        models[mid] = {"kind": "fstar", "taps": {"R": pb1.run_cell(rep, data, y_cols, perms, groups)}}
    pb1.write_json(res / "PB1.json", {"n_perm": 200, "rep_sha256": sha6, "models": models, "wsum_sha256": e["wsum_sha"]}, compact=True)

    # P7_checks.json: the G7.2 record of the baseline file
    z_dev = erasure.z_concept(data.wsum[data.dev], data.unit[data.dev], data.dev_units)
    g72 = erasure.check_g72(base_r.astype(np.float64)[data.dev], z_dev, data.unit[data.dev], data.dev_units)
    rec = {"g71": {"pass": True}, "g72": g72, "reps_sha256": sha6["FstarN_ds02_s0"], "wsum_sha256": e["wsum_sha"], "concept_erasure": metadata.version("concept-erasure")}
    (res / "P7_checks.json").write_text(json.dumps(rec), encoding="utf-8")
    e.update(res=res, sha6=sha6, base_r=base_r, y=y, p7=p7, p6=p6)
    return e


def argv_of(e, out_dir=None):
    root, res, w = Path(e["root"]), Path(e["root"]) / "docs" / "results", e["world"]
    return [
        "--cache-dir", str(w["cache"]), "--splits", str(w["splits"]), "--manifest", str(res / "P6_inputs.sha256"),
        "--p6-reps-dir", str(e["p6"]), "--p6-reps-manifest", str(res / "P6_representations.sha256"),
        "--p7-reps-dir", str(e["p7"]), "--p7-reps-manifest", str(res / "P7_representations.sha256"),
        "--checks", str(res / "PB_checks.json"), "--p7-checks", str(res / "P7_checks.json"), "--p7-runs", str(res / "P7_runs.json"),
        "--pb1", str(res / "PB1.json"), "--out-dir", str(out_dir or root / "out"),
    ]  # fmt: skip


def rewrite_manifest6(e):
    lines = [f"{_sha(e['p6'] / f'FstarN_ds02_s{s}.npz')}  runs/P6_reps/FstarN_ds02_s{s}.npz\n" for s in range(3)]
    (e["res"] / "P6_representations.sha256").write_text("".join(lines), encoding="utf-8")


def rewrite_manifest7(e):
    lines = [f"{_sha(e['p7'] / f'{rid}.npz')}  runs/P7_reps/{rid}.npz\n" for rid in RUNS]
    (e["res"] / "P7_representations.sha256").write_text("".join(lines), encoding="utf-8")
