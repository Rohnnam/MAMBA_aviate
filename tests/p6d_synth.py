"""Made-up representation files for the P6D tests: the layout that audit/extract.py writes (unit, cycle, fc, split, y, taps, rul, meta), the manifest,
and the record of G6.1 / G6.2. Built on the synthetic world of the P6C tests (tests/p6c_synth.py). No real data, no torch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import p6c_synth as ps
from audit import pb1

D = 64


def z_dev(values, dev):
    values = np.asarray(values, dtype=np.float64)
    return (values - values[dev].mean()) / values[dev].std()


def rul_of(world):
    """RUL of every cycle: the number of cycles of the unit minus the cycle number."""
    n_cyc = {u: int(world["cycle"][world["unit"] == u].max()) for u in np.unique(world["unit"])}
    return np.array([n_cyc[int(u)] - int(c) for u, c in zip(world["unit"], world["cycle"])], dtype=np.float64)


def make_reps(root, world, data, planted=None, seed=0, write_manifest=True):
    """Write runs/P6_reps/<id>.npz for the 9 models. planted: {(model id, tap): amplitude}: theta_tilde_j (z-scored with the dev cycles) times the amplitude
    is added to dimension j of that tap. Returns (reps_dir, manifest path, digests)."""
    planted = planted or {}
    root = Path(root)
    reps_dir = root / "runs" / "P6_reps"
    reps_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(world["unit"])
    y = rul_of(world)
    digests = {}
    for mid, kind in pb1.MODELS:
        arrays = {}
        for tap in pb1.TAPS_OF_KIND[kind]:
            x = rng.standard_normal((n, D)) * 2.0 + 0.5  # a mean and a scale that are not 0 and 1: the probe has to standardize
            amp = planted.get((mid, tap))
            if amp:
                for j in range(3):
                    x[:, j] += amp * z_dev(data.theta_tilde[:, j], data.dev)
            arrays[tap] = x.astype(np.float32)
        meta = {"model_id": mid, "kind": kind, "taps": list(arrays)}
        path = reps_dir / f"{mid}.npz"
        np.savez(
            path, unit=world["unit"], cycle=world["cycle"], fc=world["fc"], split=world["split"].astype(np.int8), y=y, rul=(y + rng.standard_normal(n)),
            meta=np.array(json.dumps(meta)), **arrays,
        )  # fmt: skip
        digests[mid] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = root / "docs" / "results" / "P6_representations.sha256"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if write_manifest:
        manifest.write_text("".join(f"{digests[m]}  runs/P6_reps/{m}.npz\n" for m, _ in pb1.MODELS), encoding="utf-8")
    return reps_dir, manifest, digests


def write_checks(root, wsum_sha256, g61=True, g62=True):
    path = Path(root) / "docs" / "results" / "PB_checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"g61": {"pass": g61}, "g62": {"pass": g62}, "wsum_sha256": wsum_sha256}), encoding="utf-8")
    return path


def write_inputs_manifest(world, root):
    """docs/results/P6_inputs.sha256 for the W-summary file of the world."""
    wfile = world["cache"] / "ds02_p6_wsummaries.npz"
    sha = hashlib.sha256(wfile.read_bytes()).hexdigest()
    path = Path(root) / "docs" / "results" / "P6_inputs.sha256"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{sha}  data/cache/ncmapss/{wfile.name}\n", encoding="utf-8")
    return path, sha


def argv_of(world, root, reps_dir=None, out_dir=None):
    root = Path(root)
    return [
        "--cache-dir", str(world["cache"]), "--splits", str(world["splits"]), "--manifest", str(root / "docs" / "results" / "P6_inputs.sha256"),
        "--reps-dir", str(reps_dir or root / "runs" / "P6_reps"), "--reps-manifest", str(root / "docs" / "results" / "P6_representations.sha256"),
        "--checks", str(root / "docs" / "results" / "PB_checks.json"), "--out-dir", str(out_dir or root / "out"),
    ]  # fmt: skip


def setup(root, planted=None, g61=True, g62=True):
    """world + targets + reps + manifests + checks record, all under root. Returns a dict."""
    root = Path(root)
    world = ps.make_world(root, raw=False, wsum=True)
    _, sha = write_inputs_manifest(world, root)
    from audit import targets as tg

    data = tg.build_targets(tg.load_inputs(world["cache"], world["splits"]), reference={})
    reps_dir, manifest, digests = make_reps(root, world, data, planted)
    write_checks(root, sha, g61, g62)
    return {"world": world, "data": data, "root": root, "reps_dir": reps_dir, "rep_manifest": manifest, "digests": digests, "wsum_sha": sha}
