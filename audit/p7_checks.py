"""G7.1 and G7.2 (DEC-55 f). Run before any P7 model is trained or probed.

    python -m audit.p7_checks

G7.1  GRL unit check (made-up numbers): for each lambda, the gradient through the gradient reversal layer is -lambda times the gradient without it (float64, relative error <= 1e-9).
G7.2  LEACE check on the real representation of F*-N seed 0 (tap R, DEV rows only): the LEACE eraser is fit on dev R and Z = the 6 W summaries z-scored with the dev rows; a ridge
      probe for Z on the erased dev R has an in-sample R2 <= 0.01 for each of the 6 summaries (the maximum is judged). The EVAL rows of the representation file are not used.
Nothing here is a result of P7: no CR, no CE, no R2 on EVAL.

Inputs (all checked): runs/P6_reps/FstarN_ds02_s0.npz against docs/results/P6_representations.sha256; the W-summary file against docs/results/P6_inputs.sha256; the model file.
Writes docs/results/P7_checks.json and P7_checks.md. P7B reads the JSON through `require_gates` and stops unless both gates are on record as passed with the same two files.
Exit code 0: both gates pass. 1: a gate fails (the record is written). 2: STOP (a file is missing or disagrees with another).
"""
from __future__ import annotations

import argparse
import json
from importlib import metadata
from pathlib import Path

import numpy as np

from audit import erasure, targets
from audit.probes import constants as probe_constants
from data import ncmapss as nc

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "FstarN_ds02_s0"
REPS_DIR = "runs/P6_reps"
REPS_MANIFEST = "docs/results/P6_representations.sha256"
WSUM_MANIFEST = "docs/results/P6_inputs.sha256"
CHECKS_JSON = "P7_checks.json"
EVAL_CODE = nc.SPLIT_CODE["eval"]


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def round_floats(obj, nd=8):
    if isinstance(obj, dict):
        return {k: round_floats(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def load_baseline_reps(model_id, reps_dir, manifest):
    """The R of one model and the cycle keys of the file. The SHA-256 of the file must be the one in the manifest."""
    path = Path(reps_dir) / f"{model_id}.npz"
    if not path.is_file():
        raise targets.InputMismatch(f"{path} is missing. P6B makes it.")
    want = targets.read_manifest(manifest).get(path.name)
    if want is None:
        raise targets.InputMismatch(f"{path.name} is not in {manifest}")
    got = targets.sha256_file(path)
    if got != want:
        raise targets.InputMismatch(f"{path} differs from {manifest} (SHA-256 {got[:12]}..., manifest {want[:12]}...)")
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in ("unit", "cycle", "fc", "split", "R")}
    out["sha256"] = got
    return out


def run_checks(store, reps, wsum):
    """G7.1 and G7.2 from loaded inputs. Returns the record (a dict)."""
    for k in ("unit", "cycle", "fc", "split"):
        if not np.array_equal(reps[k], store.arrays[k]):
            raise targets.InputMismatch(f"the representation file and the model file differ in '{k}'")
    dev = reps["split"] != EVAL_CODE
    dev_units = sorted(int(u) for u in store.splits["dev_units"])
    if sorted({int(u) for u in reps["unit"][dev]}) != dev_units:
        raise targets.InputMismatch(f"the dev units of the file are not {dev_units}")
    r_dev = np.asarray(reps["R"], dtype=np.float64)[dev]  # the EVAL rows are dropped here and not used again
    if not np.isfinite(r_dev).all():
        raise targets.InputMismatch("dev R has values that are not finite")
    unit_dev = reps["unit"][dev]
    z_dev = erasure.z_concept(wsum["wsum"][dev], unit_dev, dev_units)
    g71 = erasure.check_g71()
    g72 = erasure.check_g72(r_dev, z_dev, unit_dev, dev_units)
    try:
        ce_version = metadata.version("concept-erasure")
    except metadata.PackageNotFoundError:
        ce_version = "not installed"
    import torch

    return {
        "g71": g71, "g72": g72, "baseline": BASELINE, "tap": "R", "dev_units": dev_units, "n_dev": int(dev.sum()),
        "reps_sha256": reps["sha256"], "wsum_sha256": wsum["sha256"], "wsum_file": wsum["file"],
        "concept_erasure": ce_version, "torch": torch.__version__,
        "note": "Gates only. No EVAL row was used. No CR, no CE and no R2 on EVAL is computed here.",
    }


def markdown(rec):
    g1, g2 = rec["g71"], rec["g72"]
    lines = [
        "# P7 checks: G7.1 and G7.2", "",
        "Written by `audit/p7_checks.py` (DEC-55 f). Gates, not results. No EVAL row was used; no CR, CE or R2 on EVAL is computed here.", "",
        f"G7.1 (GRL unit check): **{'PASS' if g1['pass'] else 'FAIL'}**. For each lambda the gradient through the layer is -lambda times the gradient without it (relative error limit {g1['rtol']:g}).", "",
        "| lambda | relative error of the input gradient | forward difference | parameter-gradient difference |", "|---|---|---|---|",
    ]
    lines += [f"| {r['lambda']:g} | {r['rel_err_input_grad']:.3g} | {r['abs_err_forward']:.3g} | {r['abs_err_param_grad']:.3g} |" for r in g1["rows"]]
    lines += [
        "", f"G7.2 (LEACE check): **{'PASS' if g2['pass'] else 'FAIL'}**. LEACE (package concept-erasure {rec['concept_erasure']}, defaults, float64) fit on the {g2['n_dev']} dev rows of R of {rec['baseline']} "
        f"and Z = the 6 W summaries (z-scored with the dev rows). Ridge probe for Z on the erased dev R, in-sample R2, maximum over the 6 summaries: **{g2['max_in_sample_r2_after']:.3g}** (limit {g2['threshold']:g}).", "",
        "| W summary | in-sample R2 before | in-sample R2 after | leave-one-unit-out R2 before | leave-one-unit-out R2 after |", "|---|---|---|---|---|",
    ]
    for j, name in enumerate(g2["z_names"]):
        lines.append(f"| {name} | {g2['before']['r2_in_sample'][j]:.4f} | {g2['after']['r2_in_sample'][j]:.3g} | {g2['before']['r2_louo'][j]:.4f} | {g2['after']['r2_louo'][j]:.4f} |")
    lines += ["", f"Mean absolute change of R by the eraser: {g2['mean_abs_change_of_r']:.4g}.", "",
              f"SHA-256 of the representation file: `{rec['reps_sha256']}`. SHA-256 of the W-summary file ({rec['wsum_file']}): `{rec['wsum_sha256']}`.", ""]
    return "\n".join(lines)


def require_gates(path, reps_sha256, wsum_sha256):
    """For P7B: both gates are on record as passed, made with the representation file and the W-summary file that are in use now."""
    p = Path(path)
    if not p.is_file():
        raise targets.InputMismatch(f"{p} is missing. G7.1 and G7.2 must be run first (the P7a run, scripts/run_p7a.sh at tag v1.0.1).")
    d = json.loads(p.read_text(encoding="utf-8"))
    if not (d.get("g71", {}).get("pass") is True and d.get("g72", {}).get("pass") is True):
        raise targets.InputMismatch(f"{p} does not say that G7.1 and G7.2 passed. P7 stops; no variant is probed.")
    if d.get("reps_sha256") != reps_sha256 or d.get("wsum_sha256") != wsum_sha256:
        raise targets.InputMismatch(f"{p} was made with other representation or W-summary files than the ones in use")
    return d


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps-dir", default=REPS_DIR)
    ap.add_argument("--reps-manifest", default=REPS_MANIFEST)
    ap.add_argument("--wsum-manifest", default=WSUM_MANIFEST)
    ap.add_argument("--docs-dir", default="docs/results")
    return ap


def main(argv=None, store=None):
    args = build_parser().parse_args(argv)
    try:
        probe_constants()
        erasure.constants()
        store = store or nc.NcmapssStore()
        reps = load_baseline_reps(BASELINE, _abs(args.reps_dir), _abs(args.reps_manifest))
        wsum = erasure.load_wsummaries(store, manifest=_abs(args.wsum_manifest))
        rec = run_checks(store, reps, wsum)
    except (targets.InputMismatch, FileNotFoundError, ValueError, AssertionError, ModuleNotFoundError) as e:
        print(f"STOP: {e}")
        return 2
    out = _abs(args.docs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / CHECKS_JSON).write_text(json.dumps(round_floats(rec), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "P7_checks.md").write_text(markdown(rec), encoding="utf-8")
    ok1, ok2 = rec["g71"]["pass"], rec["g72"]["pass"]
    print(f"G7.1 {'PASS' if ok1 else 'FAIL'}: largest relative error of the reversed gradient {max(r['rel_err_input_grad'] for r in rec['g71']['rows']):.2e}")
    print(f"G7.2 {'PASS' if ok2 else 'FAIL'}: largest in-sample R2 of a ridge probe for Z on the erased dev R {rec['g72']['max_in_sample_r2_after']:.3g} (limit {rec['g72']['threshold']:g}); "
          f"before the erasure {max(rec['g72']['before']['r2_in_sample']):.3f}")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
